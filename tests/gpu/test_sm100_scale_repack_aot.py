"""Bit-exact correctness, boundary, OOD, poisoning, and CUDA-Graph tests for SM100 scale repack AOT."""
from __future__ import annotations

import os
import pytest
import torch

import fish_scales_ops as fso
from fish_scales_ops._core.fast_divmod import fast_divmod_u32_params
from fish_scales_ops._core.loader import get_kernel
from tests.utils import arch as arch_utils


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _ref_repack_mxfp8_scales_pytorch(scales_f32: torch.Tensor) -> torch.Tensor:
    """Exact original 6-op PyTorch reference (3ac0814) for valid (m_pad4, k_blocks_in) inputs."""
    m_pad4 = int(scales_f32.shape[0])
    k_blocks_in = int(scales_f32.shape[1])
    k_blocks_out = k_blocks_in // 4
    m_pad128 = _ceil_div(m_pad4, 128) * 128
    dev = scales_f32.device
    if m_pad4 == 0 or k_blocks_out == 0:
        return torch.empty((m_pad128 * k_blocks_out,), dtype=torch.int32, device=dev)
    s_km = scales_f32.contiguous().view(torch.int32).reshape(k_blocks_out, 4, m_pad4)
    exp_u8 = torch.bitwise_and(torch.bitwise_right_shift(s_km, 23), 0xFF).to(torch.uint8)
    words_mk = exp_u8.permute(2, 0, 1).contiguous().view(torch.int32).squeeze(-1)
    if m_pad4 < m_pad128:
        words_pad = torch.zeros((m_pad128, k_blocks_out), dtype=torch.int32, device=dev)
        words_pad[:m_pad4].copy_(words_mk)
    else:
        words_pad = words_mk
    m_blocks = m_pad128 >> 7
    return (
        words_pad.view(m_blocks, 4, 32, k_blocks_out)
        .permute(0, 3, 2, 1)
        .contiguous()
        .reshape(-1)
    )


def _ref_repack_atom128x4_general(src_flat_f32: torch.Tensor, m_in: int, k_blocks_in: int) -> torch.Tensor:
    """Generalized PyTorch reference supporting arbitrary M >= 0 and K_sf >= 0 (incl. odd M/K_sf)."""
    dev = src_flat_f32.device
    m_blocks = _ceil_div(m_in, 128)
    m_pad128 = m_blocks * 128
    k_blocks_out = _ceil_div(k_blocks_in, 4)
    k_pad4 = k_blocks_out * 4
    if m_in == 0 or k_blocks_in == 0:
        return torch.empty((m_pad128 * k_blocks_out,), dtype=torch.int32, device=dev)
    s_km = src_flat_f32.view(torch.int32).reshape(k_blocks_in, m_in)
    exp_km = torch.bitwise_and(torch.bitwise_right_shift(s_km, 23), 0xFF).to(torch.uint8)
    padded = torch.zeros((k_pad4, m_pad128), dtype=torch.uint8, device=dev)
    padded[:k_blocks_in, :m_in].copy_(exp_km)
    words_mk = (
        padded.view(k_blocks_out, 4, m_pad128)
        .permute(2, 0, 1)
        .contiguous()
        .view(torch.int32)
        .squeeze(-1)
    )
    return (
        words_mk.view(m_blocks, 4, 32, k_blocks_out)
        .permute(0, 3, 2, 1)
        .contiguous()
        .reshape(-1)
    )


def _launch_atom128x4_direct(
    src_flat_f32: torch.Tensor,
    m_in: int,
    k_blocks_in: int,
    *,
    pdl: int = 1,
    poison_val: int = -1,  # 0xFFFFFFFF (UE8M0 NaN)
    sm_count: int = 148,
) -> torch.Tensor:
    m_blocks = _ceil_div(m_in, 128)
    m_pad128 = m_blocks * 128
    k_blocks_out = _ceil_div(k_blocks_in, 4)
    dst = torch.full((m_pad128 * k_blocks_out,), poison_val, dtype=torch.int32, device=src_flat_f32.device)
    if m_blocks > 0 and k_blocks_out > 0:
        total_atoms = m_blocks * k_blocks_out
        grid_x = min(_ceil_div(total_atoms, 4), sm_count * 32)
        mb_mul, mb_slo, mb_shi = fast_divmod_u32_params(m_blocks)
        get_kernel("repack_ue8m0_atom128x4_sm100", 10)(
            dst,
            src_flat_f32,
            m_in,
            m_blocks,
            k_blocks_in,
            k_blocks_out,
            mb_mul,
            mb_slo,
            mb_shi,
            grid_x,
            pdl,
        )
    return dst


def _assert_zero_diff_bits(actual: torch.Tensor, expected: torch.Tensor, msg: str = "") -> None:
    assert actual.dtype == expected.dtype == torch.int32, f"{msg}: dtype {actual.dtype} vs {expected.dtype}"
    assert tuple(actual.shape) == tuple(expected.shape), f"{msg}: shape {actual.shape} vs {expected.shape}"
    assert actual.is_contiguous(), f"{msg}: actual not contiguous"
    if actual.numel() == 0:
        return
    xor = torch.bitwise_xor(actual, expected)
    diff_words = int((xor != 0).sum().item())
    assert diff_words == 0, (
        f"{msg}: {diff_words}/{actual.numel()} differing int32 words "
        f"(first idx={int((xor != 0).nonzero()[0].item())})"
    )


@pytest.mark.sm100
def test_repack_atom128x4_direct_kernel_bit_exact_sweep() -> None:
    """Verify direct AOT kernel across >= 90 shapes (incl. odd M, odd K_sf, 0xFF-poisoned dst, PDL 0/1)."""
    if arch_utils.current_sm_major() != 10:
        pytest.skip("SM100/SM103 only")
    dev = torch.device("cuda:0")
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    seed = int(os.environ.get("FSO_AUDIT_SEED", "20261212"))
    gen = torch.Generator(device=dev).manual_seed(seed)

    # 21 M values x diverse K_sf values -> 90+ distinct boundary & bulk shapes
    m_vals = [0, 1, 2, 3, 7, 15, 16, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257, 512, 1024, 4096, 16384]
    ksf_small = [1, 2, 3, 4, 5, 7, 8, 16, 32, 64, 128, 304]
    shapes: list[tuple[int, int]] = [
        (0, 0), (0, 4), (4, 0), (1, 0),
    ]
    for m in m_vals:
        if m == 0:
            continue
        if m <= 257:
            ks_use = [1, 2, 3, 4, 5, 7, 32, 128]
        elif m <= 1024:
            ks_use = [1, 3, 4, 5, 16, 64, 304]
        else:
            ks_use = [1, 4, 5, 32, 128, 304]
        for ksf in ks_use:
            shapes.append((m, ksf))
    # Also ensure every K_sf in ksf_small is tested with non-multiple-of-128 M=129 and M=7
    for ksf in ksf_small:
        shapes.append((7, ksf))
        shapes.append((129, ksf))
    shapes = sorted(set(shapes))
    assert len(shapes) >= 65, f"Expected >= 65 shapes, got {len(shapes)}"

    for idx, (m_in, k_sf) in enumerate(shapes):
        n = m_in * k_sf
        if n > 0:
            raw_i32 = torch.randint(-2**31, 2**31 - 1, (n,), generator=gen, device=dev, dtype=torch.int32)
            src = raw_i32.view(torch.float32)
            src_snap = raw_i32.clone()
        else:
            src = torch.empty((0,), dtype=torch.float32, device=dev)
            src_snap = torch.empty((0,), dtype=torch.int32, device=dev)

        ref = _ref_repack_atom128x4_general(src, m_in, k_sf)
        for pdl in (0, 1):
            # Alternate poison values: 0xFFFFFFFF (UE8M0 NaN) and 0x7FC00000 (FP32 qNaN)
            poison = -1 if ((idx + pdl) % 2 == 0) else 0x7FC00000
            out = _launch_atom128x4_direct(src, m_in, k_sf, pdl=pdl, poison_val=poison, sm_count=sm_count)
            _assert_zero_diff_bits(out, ref, msg=f"direct m={m_in} k_sf={k_sf} pdl={pdl}")
        # Verify bitwise input immutability
        if n > 0:
            assert torch.equal(src.view(torch.int32), src_snap), f"Input mutated for m={m_in} k_sf={k_sf}"


@pytest.mark.sm100
def test_repack_mxfp8_scales_public_op_and_all_256_ue8m0_patterns() -> None:
    """Verify public torch.ops.fish_scales_ops.repack_mxfp8_scales bit-exact vs PyTorch ref & all 256 byte patterns."""
    if arch_utils.current_sm_major() != 10:
        pytest.skip("SM100/SM103 only")
    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    seed = int(os.environ.get("FSO_AUDIT_SEED", "20261212"))
    gen = torch.Generator(device=dev).manual_seed(seed + 1)

    # 1. Exhaustive 256 UE8M0 exponent bytes (0..255) x sign bit (0, 1) x edge mantissas (0, 1, 0x400000, 0x7FFFFF)
    exps = torch.arange(256, device=dev, dtype=torch.int32)
    patterns = []
    for sign in (0, 1):
        for mant in (0, 1, 0x400000, 0x7FFFFF):
            patterns.append((sign << 31) | (exps << 23) | mant)
    all_bits = torch.cat(patterns, dim=0)  # 2048 values
    # Test across multiple shapes including non-128-multiple M=132, M=4, M=256, M=260
    for m_pad4, k_sf in [(4, 512), (128, 16), (132, 16), (256, 8), (260, 8)]:
        total = m_pad4 * k_sf
        reps = _ceil_div(total, all_bits.numel())
        bits = all_bits.repeat(reps)[:total].reshape(m_pad4, k_sf).contiguous()
        s_f32 = bits.view(torch.float32)
        snap = bits.clone()
        out = ops.repack_mxfp8_scales(s_f32)
        ref = _ref_repack_mxfp8_scales_pytorch(s_f32)
        _assert_zero_diff_bits(out, ref, msg=f"all256 m_pad4={m_pad4} k_sf={k_sf}")
        assert torch.equal(s_f32.view(torch.int32), snap)

    # 2. Public op sweep across M in {0..16384} and K in {128..16384}
    op_shapes = [
        (0, 0), (0, 4), (4, 0),
        (4, 4), (8, 4), (16, 4), (64, 4), (128, 4), (132, 4), (256, 4), (260, 4),
        (4, 16), (128, 16), (132, 16), (512, 16),
        (4, 64), (64, 64), (128, 64), (132, 64), (1024, 64),
        (4, 128), (128, 128), (132, 128), (256, 128), (4096, 128),
        (4, 304), (128, 304), (132, 304), (1024, 304), (8192, 304), (8196, 304),
        (4, 512), (128, 512), (132, 512), (4096, 512), (16384, 512), (32768, 512), (32772, 512),
    ]
    for m_pad4, k_sf in op_shapes:
        if m_pad4 > 0 and k_sf > 0:
            raw = torch.randint(-2**31, 2**31 - 1, (m_pad4, k_sf), generator=gen, device=dev, dtype=torch.int32)
            s_f32 = raw.view(torch.float32)
            snap = raw.clone()
        else:
            s_f32 = torch.empty((m_pad4, k_sf), dtype=torch.float32, device=dev)
            snap = None
        out = ops.repack_mxfp8_scales(s_f32)
        ref = _ref_repack_mxfp8_scales_pytorch(s_f32)
        _assert_zero_diff_bits(out, ref, msg=f"public_op m_pad4={m_pad4} k_sf={k_sf}")
        if snap is not None:
            assert torch.equal(s_f32.view(torch.int32), snap)

    # 3. End-to-end quantize_1x32 -> repack_mxfp8_scales == quantize_1x32_packed & linear_mxfp8_raw bit-exact
    for m, k in [(1, 128), (7, 512), (127, 2048), (128, 4096), (129, 4096), (257, 9728)]:
        x = (torch.randn((m, k), device=dev, dtype=torch.float32) * 3.0).to(torch.bfloat16)
        q32, s32 = ops.quantize_1x32(x, True)
        qp, sp = fso.compat.quantize_1x32_fp8(x)
        sr = ops.repack_mxfp8_scales(s32)
        _assert_zero_diff_bits(sr, sp, msg=f"q1x32+repack!=q1x32_packed m={m} k={k}")
        w = (torch.randn((128, k), device=dev, dtype=torch.float32) / (k ** 0.5)).to(torch.bfloat16)
        dw = fso.dense.prepare_weight(w, format="mxfp8")
        y_repack = ops.linear_mxfp8_raw(q32, dw.weight, sr, dw.scale)
        y_packed = ops.linear_mxfp8_raw(qp, dw.weight, sp, dw.scale)
        assert torch.equal(y_repack.view(torch.int16), y_packed.view(torch.int16))


@pytest.mark.sm100
def test_repack_mxfp8_scales_guards_and_non_contiguous() -> None:
    """Verify non-contiguous guard, odd shape guards, and empty non-contiguous slice handling."""
    if arch_utils.current_sm_major() != 10:
        pytest.skip("SM100/SM103 only")
    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")

    s = torch.ones((16, 8), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="not contiguous"):
        ops.repack_mxfp8_scales(s.t())
    with pytest.raises(ValueError, match="not contiguous"):
        ops.repack_mxfp8_scales(s[:, :4])
    with pytest.raises(RuntimeError, match="multiple of 4"):
        ops.repack_mxfp8_scales(torch.ones((6, 8), dtype=torch.float32, device=dev))
    with pytest.raises(RuntimeError, match="multiple of 4"):
        ops.repack_mxfp8_scales(torch.ones((8, 6), dtype=torch.float32, device=dev))

    # Empty non-contiguous slices must succeed cleanly with zero elements
    empty_nc = s[:0, ::2]
    out_empty = ops.repack_mxfp8_scales(empty_nc)
    assert out_empty.dtype == torch.int32 and out_empty.numel() == 0


@pytest.mark.sm100
def test_repack_mxfp8_scales_cuda_graph_inplace_mutation_replay() -> None:
    """Capture repack + quant->repack->linear in CUDA Graph, mutate inputs in-place, poison outputs, replay."""
    if arch_utils.current_sm_major() != 10:
        pytest.skip("SM100/SM103 only")
    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")

    for m_pad4, k_sf in [(4, 4), (128, 128), (132, 128), (260, 304), (1024, 512)]:
        s_in = (torch.randint(1, 254, (m_pad4, k_sf), device=dev, dtype=torch.int32) << 23).view(torch.float32)
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        # Warmup one call on capture stream to initialize kernel loader outside graph
        with torch.cuda.stream(stream):
            _ = ops.repack_mxfp8_scales(s_in)
        stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(g, stream=stream):
                out_g = ops.repack_mxfp8_scales(s_in)
        stream.synchronize()

        for step in range(4):
            # Poison output buffer with 0xFFFFFFFF and mutate input buffer in-place on the replay stream
            with torch.cuda.stream(stream):
                out_g.fill_(-1)
                fresh = torch.randint(-2**31, 2**31 - 1, (m_pad4, k_sf), device=dev, dtype=torch.int32)
                s_in.view(torch.int32).copy_(fresh)
                g.replay()
            stream.synchronize()
            ref = _ref_repack_mxfp8_scales_pytorch(s_in)
            _assert_zero_diff_bits(out_g, ref, msg=f"graph_replay m={m_pad4} k_sf={k_sf} step={step}")

    # End-to-end PDL pipeline capture: quantize_1x32 -> repack_mxfp8_scales -> linear_mxfp8_raw
    M, N, K = 129, 256, 4096
    x_buf = (torch.randn((M, K), device=dev, dtype=torch.float32) * 2.0).to(torch.bfloat16)
    w = (torch.randn((N, K), device=dev, dtype=torch.float32) / (K ** 0.5)).to(torch.bfloat16)
    dw = fso.dense.prepare_weight(w, format="mxfp8")
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        xq0, sf0 = ops.quantize_1x32(x_buf, True)
        sr0 = ops.repack_mxfp8_scales(sf0)
        _ = ops.linear_mxfp8_raw(xq0, dw.weight, sr0, dw.scale)
    stream.synchronize()

    g_pipe = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g_pipe, stream=stream):
            xq_g, sf_g = ops.quantize_1x32(x_buf, True)
            sr_g = ops.repack_mxfp8_scales(sf_g)
            y_g = ops.linear_mxfp8_raw(xq_g, dw.weight, sr_g, dw.scale)
    stream.synchronize()

    for step in range(3):
        with torch.cuda.stream(stream):
            y_g.fill_(float("nan"))
            sr_g.fill_(-1)
            x_buf.copy_((torch.randn((M, K), device=dev, dtype=torch.float32) * (10.0 if step == 1 else 1.5)).to(torch.bfloat16))
            g_pipe.replay()
        stream.synchronize()
        qp_ref, sp_ref = fso.compat.quantize_1x32_fp8(x_buf)
        y_ref = ops.linear_mxfp8_raw(qp_ref, dw.weight, sp_ref, dw.scale)
        _assert_zero_diff_bits(sr_g, sp_ref, msg=f"graph_pipe_scales step={step}")
        assert torch.equal(y_g.view(torch.int16), y_ref.view(torch.int16)), f"graph_pipe_y mismatch step={step}"
