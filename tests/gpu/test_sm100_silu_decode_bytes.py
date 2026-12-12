"""Compare every SM100 decode row count against the wide MXFP8 kernel, including padding."""
import pytest
import torch

from fish_scales_ops._core.fast_divmod import fast_divmod_u32_params
from fish_scales_ops._core.loader import get_kernel
from fish_scales_ops._ops.quant import silu_chunk_mul_quantize_1x32, sm100

pytestmark = pytest.mark.sm100


@pytest.mark.parametrize("pdl", [0, 1])
def test_silu_decode_packed_bytes(pdl):
    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(9771)
    wide = get_kernel("silu_chunk_mul_quantize_1x32_wide_sm100", 10)
    decode = get_kernel("silu_chunk_mul_quantize_1x32_decode_sm100", 10)
    for m in range(1, 33):
        for k in (128, 384, 2560, 9216, 9728):
            blocks = k // 128
            x = torch.randn((m, 2 * k), device=dev, dtype=torch.bfloat16, generator=rng)
            x[:, :32] = 0
            params = (m, k, 128, 1, *fast_divmod_u32_params(blocks))

            def run(fn, grid, sentinel):
                q = torch.full((m * k // 4 + 8,), sentinel, dtype=torch.int32, device=dev)
                s = torch.full((128 * blocks + 8,), sentinel, dtype=torch.int32, device=dev)
                if grid:
                    fn(x.view(-1).view(torch.uint32), q[4:-4].view(torch.uint32), s[4:-4], *params, grid, pdl)
                else:
                    fn(x, q[4:-4].view(torch.float8_e4m3fn).view(m, k), s[4:-4], m, k, pdl)
                for t in (q, s):
                    assert bool((t[:4] == sentinel).all()) and bool((t[-4:] == sentinel).all())
                return q[4:-4], s[4:-4]

            expect = run(wide, 4 * blocks, 0x55555555)
            result = run(decode, None, -1)
            assert torch.equal(result[0], expect[0]), (m, k, "FP8")
            assert torch.equal(result[1], expect[1]), (m, k, "scale atom")
            sf = result[1].view(blocks, 32, 4)
            assert not bool(sf[:, :, 1:].any() | sf[:, m:, :].any())


def test_silu_decode_all_positive_bf16_amax():
    """Sweep every nonnegative finite BF16 magnitude, one distinct maximum per group."""
    m, k = 32, 0x7F80
    blocks = k // 128
    dev = torch.device("cuda")
    maxima = torch.arange(k, device=dev, dtype=torch.int16).view(torch.bfloat16)
    up = (maxima / 16).repeat_interleave(32).view(m, k)
    # SiLU(16) rounds to 16 in BF16. Values below the 1e-10 floor use the floor.
    x = torch.cat((torch.full_like(up, 16), up), dim=1).view(-1).view(torch.uint32)
    expected_q = torch.empty(m * k // 4, dtype=torch.uint32, device=dev)
    actual_q = torch.empty_like(expected_q)
    expected_sf = torch.empty(128 * blocks, dtype=torch.int32, device=dev)
    actual_sf = torch.empty_like(expected_sf)
    get_kernel("silu_chunk_mul_quantize_1x32_wide_sm100", 10)(
        x, expected_q, expected_sf, m, k, 128, 1, *fast_divmod_u32_params(blocks), 4 * blocks, 0
    )
    get_kernel("silu_chunk_mul_quantize_1x32_decode_sm100", 10)(
        x.view(torch.bfloat16).view(m, 2 * k), actual_q.view(torch.float8_e4m3fn).view(m, k), actual_sf, m, k, 0
    )
    assert torch.equal(actual_q.view(torch.int32), expected_q.view(torch.int32))
    assert torch.equal(actual_sf, expected_sf)


@pytest.mark.parametrize("m", [1, 8, 16, 23, 24, 25, 32, 33, 128, 129])
def test_silu_decode_public_selection(monkeypatch, m):
    selected = []

    def record(name, arch):
        selected.append(name)
        return get_kernel(name, arch)

    monkeypatch.setattr(sm100, "get_kernel", record)
    k = 384
    storage = torch.randn(m * 2 * k + 4, device="cuda", dtype=torch.bfloat16)
    narrow = storage[4:].view(m, 2 * k)
    aligned = narrow.clone()
    assert narrow.data_ptr() % 16 == 8 and aligned.data_ptr() % 16 == 0
    for ue8m0 in (False, True):
        selected.clear()
        q, sf = silu_chunk_mul_quantize_1x32(aligned, ue8m0)
        q_ref, sf_ref = silu_chunk_mul_quantize_1x32(narrow, ue8m0)
        name = "decode" if ue8m0 and m <= 24 else "wide"
        assert selected == [
            f"silu_chunk_mul_quantize_1x32_{name}_sm100",
            "silu_chunk_mul_quantize_1x32_narrow_sm100",
        ]
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(sf, sf_ref)


@pytest.mark.parametrize("shape", [(2, 3, 256), (2, 2, 4, 512)])
def test_silu_decode_leading_dimensions(shape):
    gu = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    q, sf = silu_chunk_mul_quantize_1x32(gu, True)
    expected, scales = silu_chunk_mul_quantize_1x32(gu.view(-1, shape[-1]), True)
    assert q.shape == (*shape[:-1], shape[-1] // 2)
    assert torch.equal(q.view_as(expected).view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(sf, scales)
