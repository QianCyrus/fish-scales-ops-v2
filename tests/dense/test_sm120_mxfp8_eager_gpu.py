"""Public SM120 MXFP8 physical layouts, stream submission, ownership and capture."""
import pytest
import torch

import fish_scales_ops as fso

pytestmark = pytest.mark.sm120


def _inputs(m=48, n=12416, k=2560):
    q = fso.compat.quantize_1x32_fp8
    x, sx = q(torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.1)
    w, sw = q(torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * k**-0.5)
    # The API requires prequantized immutable weights before a PDL launch.
    torch.cuda.current_stream().synchronize()
    return x, w, sx, sw


def _offset(t, byte_offset):
    off = byte_offset // t.element_size()
    buf = torch.empty(t.numel() + off, dtype=t.dtype, device=t.device)
    return buf.as_strided(t.shape, t.stride(), off).copy_(t)


@pytest.mark.parametrize("shape", [(1, 2048, 4096), (16, 2048, 2048), (33, 12416, 128),
                                   (48, 12416, 2560), (256, 12288, 4096), (1024, 2560, 9216)])
def test_public_layout_ownership_and_capture(shape):
    op = fso.compat.linear_mxfp8
    x, w, sx, sw = _inputs(*shape)
    ref = op(x, w, sx, sw)
    saved = ref.clone()
    if shape[0] == 1:
        for pitch in (0, 1, shape[2] + 1):
            single = x.as_strided(x.shape, (pitch, 1))
            assert torch.equal(op(single, w, sx, sw), saved)
    alt = tuple(_offset(t, 16) for t in (x, w, sx, sw))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        stream.synchronize()
        y = op(*alt)
        assert torch.equal(y, saved)
        assert torch.equal(op(x, w, sx.t(), sw.t()), saved)
        for rows in (1, 2):
            left, right = sx.t().view(rows, -1), sw.t().view(rows, -1)
            assert torch.equal(op(x, w, left, right), saved)
            assert torch.equal(op(x, w, left.t(), right.t()), saved)
        assert torch.equal(op(x, w, sx.t().view(-1), sw.t().view(-1)), saved)
        assert torch.equal(op(x, w, sx.t().view(1, -1, 1), sw.t().view(1, -1, 1)), saved)
        assert len({y.data_ptr(), saved.data_ptr(), ref.data_ptr()}) == 3
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = op(*alt)
        graph.replay()
        assert torch.equal(saved, result)
        alt[0].view(torch.uint8).bitwise_xor_(128)
        graph.replay()
        assert torch.equal(result, op(*alt)) and not torch.equal(result, saved)
        assert torch.equal(y, ref) and torch.equal(ref, saved)
    torch.cuda.current_stream().wait_stream(stream)


def test_public_rejects_bad_layout_dtype_and_capacity():
    op = fso.compat.linear_mxfp8
    raw = torch.ops.fish_scales_ops.linear_mxfp8_raw
    inputs = _inputs(48, 1024, 1024)
    for i, t in enumerate(inputs):
        def replace(bad):
            return (*inputs[:i], bad, *inputs[i + 1:])

        for fn in (op, raw):
            with pytest.raises((RuntimeError, ValueError), match="aligned|boundary"):
                fn(*replace(_offset(t, t.element_size())))
            with pytest.raises(RuntimeError):
                fn(*replace(t.float()))
            if i >= 2:
                with pytest.raises(ValueError, match="minimum"):
                    fn(*replace(t.t().view(-1)[:-1]))
                with pytest.raises(ValueError, match="block-scale"):
                    fn(*replace(t.new_empty((t.size(1), 2 * t.size(0)))[:, ::2].t()))
                with pytest.raises(ValueError, match="block-scale"):
                    fn(*replace(t[:1].expand_as(t)))
    x, w, sx, sw = inputs
    # Read-only input aliases are legal. Outputs are always fresh.
    y = op(w, w, sw, sw)
    assert torch.isfinite(y).all() and y.data_ptr() != w.data_ptr()
    with pytest.raises(RuntimeError):
        op(x, w[:, :-128], sx, sw)


def test_dynamic_raw_operator():
    raw = torch.ops.fish_scales_ops.linear_mxfp8_raw

    # The frozen raw operator has no Meta kernel. Preserve its graph break
    # and verify dynamic surrounding code can submit successive shapes.
    @torch.compile(backend="eager", dynamic=True)
    def dynamic(x, w, sx, sw):
        return raw(x, w, sx, sw).float() + 1

    for m in (48, 49, 16):
        args = _inputs(m, 2048, 2048)
        assert torch.equal(dynamic(*args), raw(*args).float() + 1)
