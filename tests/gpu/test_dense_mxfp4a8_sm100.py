"""Independent FP64, layout, epilogue, and graph checks for SM100 MXFP4A8 dense kernels."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

import fish_scales_ops as fso
from fish_scales_ops._core.device_ctx import current_device_ctx
from fish_scales_ops._ops.dense.sm100 import _sm100_clc_clusters, plan_sm100_dense
from fish_scales_ops.gemm.mxfp8 import _quantize_mxfp4_1x32, _ue8m0_scale_handle
from tests.utils.arch import current_sm_major

E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

_SEED_SALT = int(os.environ.get("FSO_TEST_SEED", "0"))


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed + _SEED_SALT)


def _is_sm100() -> bool:
    return current_sm_major() == 10


pytestmark = [
    pytest.mark.sm100,
    pytest.mark.skipif(not _is_sm100(), reason="Native MXFP4A8 Dense requires sm_100/sm_103 (B200/B300)"),
]


def _dequant_mxfp4_2d_f64(packed_u8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    """Zero-FSO pure-PyTorch FP64 decode of [N, K//2] uint8 E2M1 + [N, K//32] uint8 UE8M0."""
    dev = packed_u8.device
    lut = torch.tensor(E2M1_LUT, dtype=torch.float64, device=dev)
    N, K2 = packed_u8.shape
    K = K2 * 2
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).view(N, K // 32, 32)
    scales = torch.pow(2.0, (sf_u8.to(torch.int32) - 127).to(torch.float64)).unsqueeze(-1)
    return (vals * scales).view(N, K)


def _quant_mxfp8_rceil_f64(x_bf16: torch.Tensor, *, amax_floor: float = 1e-10) -> torch.Tensor:
    """Zero-FSO pure-PyTorch FP64 simulation of Activation Contract v1 (1x32 UE8M0 RCEIL, floor 1e-10)."""
    orig_shape = x_bf16.shape
    K = orig_shape[-1]
    xf = x_bf16.float().reshape(-1, K // 32, 32)
    amax = xf.abs().amax(dim=-1)
    if amax_floor > 0.0:
        amax = amax.clamp(min=amax_floor)
    q_raw = 448.0 / amax
    d_raw = 1.0 / q_raw
    bits = d_raw.view(torch.int32)
    exp_field = (bits >> 23) & 0xFF
    has_mant = ((bits & 0x7FFFFF) != 0).to(torch.int32)
    b = (exp_field + has_mant).clamp(max=254)
    scale = torch.pow(2.0, (b - 127).to(torch.float32)).unsqueeze(-1)
    inv_scale = torch.where(b.unsqueeze(-1) != 0, 1.0 / scale, torch.ones_like(scale))
    q_fp8 = (xf * inv_scale).to(torch.float8_e4m3fn)
    dq = q_fp8.to(torch.float64) * scale.to(torch.float64)
    return dq.view(orig_shape)


def _unpack_sm100_act_scales_u8(sy_i32: torch.Tensor, M: int, N: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-FSO unpack of SM100 1-D int32 128x4 atom scales -> (valid_u8 [M, N//32], pad_words)."""
    dev = sy_i32.device
    m_pad = ((M + 127) // 128) * 128
    num_kp = N // 128
    assert sy_i32.dtype == torch.int32 and sy_i32.dim() == 1 and sy_i32.numel() == m_pad * num_kp
    rows_all = torch.arange(m_pad, dtype=torch.long, device=dev)
    r = rows_all % 128
    base = (rows_all // 128) * (num_kp * 128) + (r % 32) * 4 + (r // 32)
    kp = torch.arange(num_kp, dtype=torch.long, device=dev)
    idx = base[:, None] + kp[None, :] * 128
    words = sy_i32[idx]  # [m_pad, num_kp] int32
    valid_words = words[:M].contiguous()
    pad_words = words[M:].contiguous()
    valid_u8 = valid_words.view(torch.uint8).reshape(M, N // 32)
    return valid_u8, pad_words


def _pack_sm100_act_scales_u8(sx_u8: torch.Tensor) -> torch.Tensor:
    """Zero-FSO pack of [M, K//32] uint8 UE8M0 scales into SM100 1-D int32 128x4 atom layout."""
    M, kb4 = sx_u8.shape
    num_kp = kb4 // 4
    m_pad = ((M + 127) // 128) * 128
    dev = sx_u8.device
    words = sx_u8.contiguous().view(torch.int32).reshape(M, num_kp)
    out = torch.zeros((m_pad * num_kp,), dtype=torch.int32, device=dev)
    rows = torch.arange(M, dtype=torch.long, device=dev)
    r = rows % 128
    base = (rows // 128) * (num_kp * 128) + (r % 32) * 4 + (r // 32)
    kp = torch.arange(num_kp, dtype=torch.long, device=dev)
    dst = (base[:, None] + kp[None, :] * 128).reshape(-1)
    out[dst] = words.reshape(-1)
    return out


def _dequant_qout_f64(yq: torch.Tensor, sy_i32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-FSO pure-FP64 decode of SM100 linear_quantized output (yq, sy)."""
    M, N = int(yq.shape[0]), int(yq.shape[1])
    sy_u8, pad_words = _unpack_sm100_act_scales_u8(sy_i32, M, N)
    scales = torch.pow(2.0, (sy_u8.to(torch.int32) - 127).to(torch.float64)).unsqueeze(-1)
    dq = (yq.to(torch.float64).view(M, N // 32, 32) * scales).view(M, N)
    return dq, sy_u8, pad_words


def _dense_fp64_reference(
    x_bf16: torch.Tensor,
    w_u8: torch.Tensor,
    sw_u8: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Zero-FSO pure-FP64 reference matching fso.dense MXFP4A8 contract."""
    w_f64 = _dequant_mxfp4_2d_f64(w_u8, sw_u8)
    x_f64 = _quant_mxfp8_rceil_f64(x_bf16, amax_floor=1e-10)
    lead = x_bf16.shape[:-1]
    acc = x_f64.reshape(-1, x_bf16.shape[-1]) @ w_f64.T
    if bias is not None:
        acc = acc + bias.to(torch.float64)
    if activation == "gelu_erf":
        acc = F.gelu(acc, approximate="none")
    if residual is not None:
        acc = acc + residual.reshape(-1, w_u8.shape[0]).to(torch.float64)
    return acc.reshape(*lead, w_u8.shape[0])


def _bf16_ulp_dist(a_bf16: torch.Tensor, ref_f64: torch.Tensor) -> torch.Tensor:
    ref_bf16 = ref_f64.to(torch.bfloat16)
    a_u = a_bf16.view(torch.uint16).to(torch.int32)
    r_u = ref_bf16.view(torch.uint16).to(torch.int32)

    def _ord(u: torch.Tensor) -> torch.Tensor:
        return torch.where((u & 0x8000) != 0, 0x8000 - (u & 0x7FFF), u + 0x8000)

    d = (_ord(a_u) - _ord(r_u)).abs()
    return torch.where((a_bf16 == 0) & (ref_bf16 == 0), torch.zeros_like(d), d)


def _assert_strict_fp64_parity(
    y: torch.Tensor,
    ref: torch.Tensor,
    *,
    ctx: str,
    max_rel_l2: float = 3e-3,
    max_elem_rel: float = 0.025,
    max_elem_rms_frac: float = 0.015,
    min_ulp1_frac: float = 0.999,
) -> None:
    """Strict 100% elementwise + per-row + >=99.9% <=1-ULP FP64 parity gate."""
    assert y.dtype == torch.bfloat16, f"{ctx}: expected bf16, got {y.dtype}"
    assert tuple(y.shape) == tuple(ref.shape), f"{ctx}: shape {tuple(y.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(y).all(), f"{ctx}: non-finite values in output"
    if y.numel() == 0:
        return

    yf = y.to(torch.float64)
    err = (yf - ref).abs()
    ref_norm = ref.norm().clamp(min=1e-12)
    rel_l2 = (err.norm() / ref_norm).item()
    assert rel_l2 < max_rel_l2, f"{ctx}: rel_l2={rel_l2:.3e} >= {max_rel_l2:.3e}"

    rms = ref.pow(2).mean().sqrt().clamp(min=1e-12)
    elem_tol = torch.maximum(max_elem_rel * ref.abs(), max_elem_rms_frac * rms) + 1e-6
    worst_ratio = (err / elem_tol).max().item()
    assert worst_ratio <= 1.0, (
        f"{ctx}: 100% elementwise worst_ratio={worst_ratio:.3f} > 1.0 "
        f"(max_abs={err.max().item():.3e})"
    )

    ulp = _bf16_ulp_dist(y, ref)
    # Exclude deep negative GELU tail (|ref| < 1e-5 * rms and |y| < 1e-5 * rms) where
    # IEEE FP32 erff flushes (1 + erff(x)) to 0.0 while FP64 keeps ~1e-7 (~13k BF16 ULPs
    # despite <1e-6 absolute error, already verified by 100% elementwise elem_tol above).
    ulp_mask = (ref.abs() >= 1e-5 * rms) | (yf.abs() >= 1e-5 * rms)
    if ulp_mask.any():
        ulp_sel = ulp[ulp_mask]
        frac_le1 = (ulp_sel <= 1).float().mean().item()
        assert frac_le1 >= min_ulp1_frac, (
            f"{ctx}: frac(ulp<=1)={frac_le1:.5f} < {min_ulp1_frac:.5f} (max_ulp={int(ulp_sel.max().item())})"
        )


def _assert_qout_fp64_parity(
    yq: torch.Tensor,
    sy: torch.Tensor,
    ref_bf16_f64: torch.Tensor,
    *,
    ctx: str,
    max_rel_l2: float = 3e-3,
    max_elem_rel: float = 0.15,  # 1 FP8 E4M3 ULP (12.5% step) + exponent-boundary margin
    max_elem_rms_frac: float = 0.03,
    min_exact_frac: float = 0.998,
) -> None:
    """Verify linear_quantized (yq, sy) against independent zero-FSO FP64 + SM100 scale unpack."""
    M, N = int(yq.shape[0]), int(yq.shape[1])
    assert yq.dtype == torch.float8_e4m3fn, f"{ctx}: expected float8_e4m3fn, got {yq.dtype}"
    assert tuple(yq.shape) == tuple(ref_bf16_f64.shape)
    assert torch.isfinite(yq.float()).all(), f"{ctx}: non-finite values in qout yq"
    if M == 0:
        assert sy.numel() == 0
        return

    dq, sy_u8, pad_words = _dequant_qout_f64(yq, sy)
    assert bool((sy_u8 <= 254).all().item()), f"{ctx}: qout emitted illegal UE8M0 scale byte 255!"
    assert bool((pad_words == 0).all().item()), f"{ctx}: qout padded scale rows M..ceil_128(M)-1 not zero!"

    # Match qout's RN_bf16 -> 1x32 MXFP8 quantization in zero-FSO FP64.
    ref_q = _quant_mxfp8_rceil_f64(ref_bf16_f64.to(torch.bfloat16), amax_floor=1e-10)
    err = (dq - ref_q).abs()
    rel_l2 = (err.norm() / ref_q.norm().clamp(min=1e-12)).item()
    assert rel_l2 < max_rel_l2, f"{ctx}: qout independent FP64 rel_l2={rel_l2:.3e} >= {max_rel_l2:.3e}"
    rms = ref_q.pow(2).mean().sqrt().clamp(min=1e-12)
    elem_tol = torch.maximum(max_elem_rel * ref_q.abs(), max_elem_rms_frac * rms) + 1e-6
    worst_ratio = (err / elem_tol).max().item()
    assert worst_ratio <= 1.0, (
        f"{ctx}: qout 100% elementwise worst_ratio={worst_ratio:.3f} > 1.0 "
        f"(max_abs={err.max().item():.3e})"
    )
    mask = ref_q.abs() >= 1e-3 * rms
    if mask.any():
        exact_frac = (err[mask] <= 0.01 * ref_q[mask].abs()).float().mean().item()
        assert exact_frac >= min_exact_frac, (
            f"{ctx}: qout exact FP8 match frac={exact_frac:.5f} < {min_exact_frac:.5f}"
        )


def _make_mxfp4_weight(
    N: int,
    K: int,
    *,
    seed: int = 0,
    scale_lo: int = 121,  # 2^-6
    scale_hi: int = 132,  # up to 2^+4 (exclusive 132)
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = _gen(seed)
    w_u8 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
    sw_u8 = torch.randint(scale_lo, scale_hi, (N, K // 32), dtype=torch.uint8, device="cuda", generator=gen)
    return w_u8, sw_u8


def _make_heavy_tail_x(M: int, K: int, *, seed: int = 0) -> torch.Tensor:
    gen = _gen(seed)
    x = torch.randn((M, K), dtype=torch.float32, device="cuda", generator=gen)
    if M > 0 and K >= 128:
        x[0, :32] = 448.0 * 0.25  # exact 448 * 2^-2 boundary
        x[-1, 32:64] = -448.0 * 0.125
        # 40x channel outlier
        x[:, 64:96] *= 40.0
    return x.to(torch.bfloat16)


# Canonical route shapes shared between programmatic 41/41 coverage check and live GPU parity tests.
_EPILOGUE_ROUTE_SHAPES: list[tuple[int, int, int]] = [
    # All 16 Swap-AB sk (s2/s4 x {8,16,32,64} x {id,epi}) & 8 sp ({8,16,32,64} x {id,epi}) cubins
    (8, 2048, 4096),     # sk_128x8_s4_{id,epi}_fp4
    (8, 5120, 2048),     # sk_128x8_s2_{id,epi}_fp4
    (8, 12352, 2048),    # sp_128x8_{id,epi}_fp4 (N % 128 != 0)
    (16, 2048, 4096),    # sk_128x16_s4_{id,epi}_fp4
    (16, 5120, 2048),    # sk_128x16_s2_{id,epi}_fp4
    (16, 12288, 2048),   # sp_128x16_{id,epi}_fp4
    (32, 2048, 4096),    # sk_128x32_s4_{id,epi}_fp4
    (32, 5120, 2048),    # sk_128x32_s2_{id,epi}_fp4
    (32, 12288, 2048),   # sp_128x32_{id,epi}_fp4
    (64, 2048, 4096),    # sk_128x64_s4_{id,epi}_fp4
    (64, 5120, 2048),    # sk_128x64_s2_{id,epi}_fp4
    (64, 12352, 2048),   # sp_128x64_{id,epi}_fp4 (N % 128 != 0)
    # All 14 Peak 1-SM / 2-SM / CLC / st_sw8 cubins (id & epi)
    (512, 2048, 2048),   # peak_128x64_c1x1_{id,epi}_fp4
    (256, 5120, 4096),   # peak_256x128_c2x1_st_{id,epi}_fp4
    (256, 5120, 2048),   # peak_256x128_c2x1_st_id_fp4 / peak_128x128_c1x1_epi_fp4
    (384, 4864, 4096),   # peak_128x128_c1x1_{id,epi}_fp4
    (256, 12352, 2048),  # peak_256x192_c2x1_{id,epi}_fp4 (N % 128 != 0)
    (384, 7680, 2048),   # peak_128x192_c1x1_{id,epi}_fp4
    (4096, 2048, 2048),  # peak_128x256_c1x1_id_fp4 / peak_256x192_c2x1_epi_fp4
    (2048, 12352, 2048), # peak_256x192_c2x1_id_fp4 / peak_256x256_c2x1_clc_sw4_epi_fp4
    (2048, 12352, 4096), # peak_256x256_c2x1_clc_sw4_{id,epi}_fp4
    (512, 9216, 2048),   # peak_256x256_c2x1_st_sw8_id_fp4
    # Arbitrary odd N % 16 != 0 and small N % 128 != 0
    (7, 64, 256),
    (17, 192, 512),
    (33, 17, 256),
    (130, 1, 128),
]

_QOUT_SHAPES: list[tuple[int, int, int]] = [
    (0, 256, 256),
    (17, 256, 256),     # sm100_qout_128x64_c1x1_fp4
    (256, 5120, 512),   # sm100_qout_128x128_c1x1_fp4
    (768, 4096, 512),   # sm100_qout_256x128_c2x1_fp4
]


def test_fresh_process_zero_warmup_first_call_cudagraph():
    """True fresh-process zero-warmup first-call CUDA Graph captures (with/without epilogue + qout).

    Placed first with `cudagraph` in its name so tests/conftest.py executes it before any
    in-process CUDA context is initialized on Exclusive_Process GPUs (e.g. B300).
    """
    script = r"""
import torch, fish_scales_ops as fso

dev = torch.device("cuda")
gen = torch.Generator(device="cuda").manual_seed(12345)

# 1) No-epilogue (dummy_bf16) zero-warmup first-call capture -> replay -> destroy -> eager
#    Proves _core/buffers.py never caches graph-private pointers!
w0 = torch.randint(0, 256, (12352, 1024), dtype=torch.uint8, device=dev, generator=gen)
sw0 = torch.randint(122, 130, (12352, 64), dtype=torch.uint8, device=dev, generator=gen)
dw0 = fso.dense.prepare_weight(w0, format="mxfp4", scale=sw0)
x0 = torch.randn((8, 2048), dtype=torch.bfloat16, device=dev, generator=gen)
s0 = torch.cuda.Stream()
s0.wait_stream(torch.cuda.current_stream())
g0 = torch.cuda.CUDAGraph()
with torch.cuda.stream(s0):
    with torch.cuda.graph(g0, stream=s0):
        y0 = fso.dense.linear(x0, dw0)
    g0.replay()
s0.synchronize()
y0_saved = y0.clone()
del g0, y0
torch.cuda.synchronize()
y0_eager = fso.dense.linear(x0, dw0)
assert torch.equal(y0_saved, y0_eager), "No-epilogue fresh-process capture diverged from post-destroy eager!"

# 2) With-epilogue zero-warmup first-call capture on sk_s4 and prefill CLC (N=12352)
for M, N, K in [(8, 2048, 4096), (2048, 12352, 2048)]:
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev, generator=gen)
    sw = torch.randint(122, 130, (N, K // 32), dtype=torch.uint8, device=dev, generator=gen)
    dw = fso.dense.prepare_weight(w, format="mxfp4", scale=sw)
    x = torch.randn((M, K), dtype=torch.bfloat16, device=dev, generator=gen)
    b = torch.randn((N,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    r = torch.randn((M, N), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        with torch.cuda.graph(gr, stream=st):
            yc = fso.dense.linear(x, dw, bias=b, residual=r, activation="gelu_erf")
        gr.replay()
    st.synchronize()
    ye = fso.dense.linear(x, dw, bias=b, residual=r, activation="gelu_erf")
    assert torch.equal(yc, ye), f"Epi fresh-process capture ({M},{N},{K}) diverged!"

# 3) Zero-warmup first-call linear_quantized (qout) capture
wq = torch.randint(0, 256, (5120, 256), dtype=torch.uint8, device=dev, generator=gen)
swq = torch.randint(122, 130, (5120, 16), dtype=torch.uint8, device=dev, generator=gen)
dwq = fso.dense.prepare_weight(wq, format="mxfp4", scale=swq)
xq = torch.randn((256, 512), dtype=torch.bfloat16, device=dev, generator=gen)
sq_st = torch.cuda.Stream()
sq_st.wait_stream(torch.cuda.current_stream())
gq = torch.cuda.CUDAGraph()
with torch.cuda.stream(sq_st):
    with torch.cuda.graph(gq, stream=sq_st):
        yqc, syc = fso.dense.linear_quantized(xq, dwq)
    gq.replay()
sq_st.synchronize()
yqe, sye = fso.dense.linear_quantized(xq, dwq)
assert torch.equal(yqc, yqe) and torch.equal(syc, sye), "qout fresh-process capture diverged!"
print("FRESH_PROCESS_CUDAGRAPH_OK")
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=120)
    assert res.returncode == 0 and "FRESH_PROCESS_CUDAGRAPH_OK" in res.stdout, (
        f"Fresh-process CUDA Graph capture failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )


def test_all_41_fp4_dense_cubins_covered_and_clc_guard():
    """Programmatically verify our test shapes cover all 41/41 SM100 `_fp4` dense cubins & guard CLC gridDim.z."""
    ctx = current_device_ctx()
    hit_dense: set[str] = set()
    for M, N, K in _EPILOGUE_ROUTE_SHAPES:
        for has_epi in (False, True):
            kname = plan_sm100_dense(
                M, N if N % 16 == 0 else ((N + 127) // 128) * 128, K,
                ctx=ctx, dtype="mxfp4", has_bias=has_epi,
            ).kernel_id
            hit_dense.add(kname)

    hit_qout = {
        plan_sm100_dense(M, N, K, ctx=ctx, dtype="mxfp4", quantized=True).kernel_id
        for M, N, K in _QOUT_SHAPES if M
    }

    hit_all = hit_dense | hit_qout

    expected_41 = {
        *(
            f"sm100_sk_128x{tn}_s{sk}_{suf}_fp4"
            for tn in (8, 16, 32, 64)
            for sk in (2, 4)
            for suf in ("id", "epi")
        ),
        *(f"sm100_sp_128x{tn}_{suf}_fp4" for tn in (8, 16, 32, 64) for suf in ("id", "epi")),
        "sm100_peak_128x64_c1x1_id_fp4",
        "sm100_peak_128x64_c1x1_epi_fp4",
        "sm100_peak_128x128_c1x1_id_fp4",
        "sm100_peak_128x128_c1x1_epi_fp4",
        "sm100_peak_128x192_c1x1_id_fp4",
        "sm100_peak_128x192_c1x1_epi_fp4",
        "sm100_peak_128x256_c1x1_id_fp4",
        "sm100_peak_256x128_c2x1_st_id_fp4",
        "sm100_peak_256x128_c2x1_st_epi_fp4",
        "sm100_peak_256x192_c2x1_id_fp4",
        "sm100_peak_256x192_c2x1_epi_fp4",
        "sm100_peak_256x256_c2x1_clc_sw4_id_fp4",
        "sm100_peak_256x256_c2x1_clc_sw4_epi_fp4",
        "sm100_peak_256x256_c2x1_st_sw8_id_fp4",
        "sm100_qout_128x64_c1x1_fp4",
        "sm100_qout_128x128_c1x1_fp4",
        "sm100_qout_256x128_c2x1_fp4",
    }
    assert len(expected_41) == 41

    # Cross-check against live build manifest when available on sys.path (repo root).
    try:
        from build.manifest_sm100 import SM100_DENSE_SPECS

        manifest_fp4 = {spec.name for spec in SM100_DENSE_SPECS if spec.name.endswith("_fp4")}
        assert manifest_fp4 == expected_41, f"Manifest drift: {manifest_fp4 ^ expected_41}"
    except ImportError:
        pass

    missing = expected_41 - hit_all
    assert not missing, f"Untested shipped SM100 _fp4 dense cubins ({len(missing)}): {sorted(missing)}"
    assert hit_all == expected_41

    # Regression: CLC gridDim.z <= 65535 guard must hold for BOTH has_epi=False and has_epi=True
    # across BOTH mxfp4 and mxfp8!
    for M, N, K in [(524288, 8192, 2048), (262144, 16384, 2048), (131072, 32768, 2048)]:
        assert _sm100_clc_clusters(M, N, 128, 256, 2, 1, 4) > 65535
        for has_epi in (False, True):
            for fp4 in (False, True):
                kname = plan_sm100_dense(
                    M, N, K, ctx=ctx, dtype="mxfp4" if fp4 else "mxfp8", has_bias=has_epi
                ).kernel_id
                assert "_clc_" not in kname, (
                    f"CLC regression: ({M},{N},{K}) epi={has_epi} fp4={fp4} selected CLC {kname} "
                    f"with clusters={_sm100_clc_clusters(M, N, 128, 256, 2, 1, 4)} > 65535!"
                )

    # Live GPU CLC regression on (524288, 8192, 2048) with bias (both mxfp4 & mxfp8) when VRAM allows.
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes >= 24 * (1 << 30):
        M_big, N_big, K_big = 524288, 8192, 2048
        x_big = torch.zeros((M_big, K_big), dtype=torch.bfloat16, device="cuda")
        bias_big = torch.ones((N_big,), dtype=torch.bfloat16, device="cuda")
        dw_fp4 = fso.dense.prepare_weight(
            torch.zeros((N_big, K_big // 2), dtype=torch.uint8, device="cuda"),
            format="mxfp4",
            scale=torch.full((N_big, K_big // 32), 127, dtype=torch.uint8, device="cuda"),
        )
        y_fp4 = fso.dense.linear(x_big, dw_fp4, bias=bias_big)
        assert y_fp4.shape == (M_big, N_big) and bool((y_fp4 == 1.0).all().item())
        del y_fp4, dw_fp4

        dw_fp8 = fso.dense.prepare_weight(
            torch.zeros((N_big, K_big), dtype=torch.bfloat16, device="cuda"),
            format="mxfp8",
        )
        y_fp8 = fso.dense.linear(x_big, dw_fp8, bias=bias_big)
        assert y_fp8.shape == (M_big, N_big) and bool((y_fp8 == 1.0).all().item())
        del y_fp8, dw_fp8, x_big, bias_big
        torch.cuda.empty_cache()


def test_supported_describe_and_rejections():
    assert "mxfp4" in fso.dense.FORMATS
    assert fso.dense.supported("mxfp4", "sm_100") is True
    assert fso.dense.supported("mxfp4", "sm_103") is True
    assert fso.dense.supported("mxfp4", "sm_90") is False
    assert fso.dense.supported("mxfp4", "sm_120") is True
    assert "mxfp4" in fso.dense.describe()

    w_u8, sw_u8 = _make_mxfp4_weight(256, 256, seed=1)

    with pytest.raises(ValueError, match="mxfp4"):
        fso.dense.prepare_weight(w_u8, format="invalid_fmt_xyz")

    # Reject scale == 255 (UE8M0 NaN) at first, middle, last, and on non-contiguous scale views
    bad_sw = sw_u8.clone()
    bad_sw[0, 0] = 255
    with pytest.raises(ValueError, match="255"):
        fso.dense.prepare_weight(w_u8, format="mxfp4", scale=bad_sw)
    bad_sw2 = sw_u8.clone()
    bad_sw2[-1, -1] = 255
    with pytest.raises(ValueError, match="255"):
        fso.dense.prepare_weight(w_u8, format="mxfp4", scale=bad_sw2)
    bad_sw_nc = torch.full((256, 16), 127, dtype=torch.uint8, device="cuda")[:, ::2]
    assert not bad_sw_nc.is_contiguous()
    bad_sw_nc[128, 3] = 255
    with pytest.raises(ValueError, match="255"):
        fso.dense.prepare_weight(w_u8, format="mxfp4", scale=bad_sw_nc)

    # Missing scale, extra scale with bf16, wrong dtype/shape, misaligned K (uint8 & bf16), CPU tensor
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(w_u8, format="mxfp4")
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(
            torch.randn((128, 256), dtype=torch.bfloat16, device="cuda", generator=_gen(10)),
            format="mxfp4",
            scale=sw_u8[:128],
        )
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(w_u8.to(torch.float8_e4m3fn), format="mxfp4", scale=sw_u8)
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8[:, :-1].contiguous())
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(
            torch.zeros(128, 32, dtype=torch.uint8, device="cuda"),
            format="mxfp4",
            scale=torch.full((128, 2), 127, dtype=torch.uint8, device="cuda"),
        )
    with pytest.raises(ValueError, match="128"):
        fso.dense.prepare_weight(
            torch.zeros((128, 192), dtype=torch.bfloat16, device="cuda"),
            format="mxfp4",
        )
    with pytest.raises(ValueError):
        fso.dense.prepare_weight(w_u8.cpu(), format="mxfp4", scale=sw_u8.cpu())

    # Interface v1 epilogue consistency: 'silu' raises NotImplementedError (matching format='mxfp8')
    dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
    assert dw.kind == "mxfp4" and dw.format == "mxfp4"
    x = torch.randn((4, 256), dtype=torch.bfloat16, device="cuda", generator=_gen(11))
    with pytest.raises(NotImplementedError):
        fso.dense.linear(x, dw, activation="silu")

    # Misaligned manual weight/scale views must be rejected (no silent copy per call)
    w_pad = torch.zeros((256 * 128 + 16,), dtype=torch.uint8, device="cuda")
    w_mis = w_pad[1 : 1 + 256 * 128].view(256, 128)
    bad_dw = fso.dense.DenseWeight(dw.kind, dw.format, dw.arch, dw.in_features, dw.out_features, w_mis, dw.scale)
    with pytest.raises(ValueError, match="16-byte"):
        fso.dense.linear(x, bad_dw)

    # linear_quantized requires N % 128 == 0
    w_n12352, sw_n12352 = _make_mxfp4_weight(12352, 256, seed=2)
    dw_n12352 = fso.dense.prepare_weight(w_n12352, format="mxfp4", scale=sw_n12352)
    with pytest.raises(ValueError, match="128"):
        fso.dense.linear_quantized(x, dw_n12352)


def test_all_16_e2m1_codes_nibble_order_and_caller_snapshot():
    """Verify all 16 E2M1 codes (0x0..0xF) in lo+hi nibbles at 0 ULP, zero requant, & pre-call snapshot."""
    N, K = 128, 256
    w_nib = torch.zeros((N, K), dtype=torch.uint8, device="cuda")
    # Put all 16 E2M1 codes into low (even k) nibbles on rows 0..15 and high (odd k) on rows 16..31.
    for code in range(16):
        w_nib[code, 2 * code] = code
        w_nib[16 + code, 2 * code + 1] = code
    w_nib[63, 128] = 4    # +2.0 at col 128
    w_nib[127, 255] = 11  # -1.5 at last row, last odd col
    w_u8 = (w_nib[:, 0::2] | (w_nib[:, 1::2] << 4)).contiguous()
    sw_u8 = torch.full((N, K // 32), 127, dtype=torch.uint8, device="cuda")
    sw_u8[0, 0] = 129    # 2^2 = 4.0
    sw_u8[16 + 7, 0] = 125  # 2^-2 = 0.25
    sw_u8[127, 7] = 131  # 2^4 = 16.0

    # Snapshot caller tensors BEFORE prepare_weight to prove zero caller mutation.
    w_snap = w_u8.clone()
    sw_snap = sw_u8.clone()
    dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
    assert torch.equal(w_u8, w_snap), "prepare_weight mutated caller w_u8!"
    assert torch.equal(sw_u8, sw_snap), "prepare_weight mutated caller sw_u8!"
    assert torch.equal(dw.weight, w_snap), "Pre-quantized checkpoint nibbles were modified!"
    assert dw.weight.data_ptr() == w_u8.data_ptr(), "Expected zero-copy storage for 16B-aligned N%16==0 weight!"

    # Test across decode (M=4), mid-M (M=128), and prefill (M=256)
    for M in (4, 128, 256):
        x = torch.ones((M, K), dtype=torch.bfloat16, device="cuda")
        x[0, 0::2] = 2.0
        x[1, 1::2] = 0.5
        y = fso.dense.linear(x, dw)
        ref = _dense_fp64_reference(x, w_snap, sw_snap)
        ulp = _bf16_ulp_dist(y, ref)
        assert int(ulp.max().item()) == 0, f"M={M}: 16-code nibble/scale mismatch max_ulp={int(ulp.max().item())}"


def test_quantize_mxfp4_rtn_midpoints_exponents_nan_and_inf():
    """Exact OCP E2M1 ties-to-even midpoints, full exponent sweep, D-1 NaN rejection, and ±Inf saturation."""
    dev = torch.device("cuda")

    # 1. Exact OCP E2M1 ties-to-even midpoints & neighbors at scale = 1.0 (amax = 6.0 -> b = 127)
    #    E2M1 magnitudes: {0:0.0, 1:0.5, 2:1.0, 3:1.5, 4:2.0, 5:3.0, 6:4.0, 7:6.0}
    #    Exact midpoints: {0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6}
    probe_vals_and_codes = [
        (6.0, 7), (-6.0, 15),
        (0.0, 0), (-0.0, 8),
        (0.25, 0), (0.26, 1), (-0.25, 8), (-0.26, 9),
        (0.74, 1), (0.75, 2), (-0.74, 9), (-0.75, 10),
        (1.25, 2), (1.26, 3), (-1.25, 10), (-1.26, 11),
        (1.74, 3), (1.75, 4), (-1.74, 11), (-1.75, 12),
        (2.50, 4), (2.51, 5), (-2.50, 12), (-2.51, 13),
        (3.49, 5), (3.50, 6), (-3.49, 13), (-3.50, 14),
        (5.00, 6), (5.01, 7), (-5.00, 14), (-5.01, 15),
    ]
    assert len(probe_vals_and_codes) == 32
    row_f32 = torch.tensor([[v for v, _ in probe_vals_and_codes]], dtype=torch.float32, device=dev)
    w_q, s_q = _quantize_mxfp4_1x32(row_f32)
    assert int(s_q[0, 0].item()) == 127
    got_lo = (w_q[0] & 0x0F).tolist()
    got_hi = ((w_q[0] >> 4) & 0x0F).tolist()
    got_codes = [c for pair in zip(got_lo, got_hi) for c in pair]
    want_codes = [c for _, c in probe_vals_and_codes]
    assert got_codes == want_codes, f"E2M1 ties-to-even mismatch:\n got={got_codes}\nwant={want_codes}"

    # 2. Exponent sweep e in [-126..125] (6.0 * 2^e in float32 -> exact b = e + 127 in [1..252])
    exps = list(range(-126, 126))
    w_exp = torch.zeros((len(exps), 32), dtype=torch.float32, device=dev)
    for idx, e in enumerate(exps):
        w_exp[idx, 0] = 6.0 * (2.0 ** e)
    w_eq, s_eq = _quantize_mxfp4_1x32(w_exp)
    want_b = torch.tensor([[e + 127] for e in exps], dtype=torch.uint8, device=dev)
    assert torch.equal(s_eq, want_b), "Exponent sweep scale mismatch!"
    assert bool((s_eq <= 254).all().item())
    assert bool(((w_eq[:, 0] & 0x0F) == 7).all().item())

    # 3. D-1 regression: NaN in BF16 weights MUST raise ValueError (never silently zero a block!)
    for r_nan, c_nan in [(0, 0), (63, 77), (127, 127)]:
        w_nan = torch.full((128, 128), 3.0, dtype=torch.bfloat16, device=dev)
        w_nan[r_nan, c_nan] = float("nan")
        with pytest.raises(ValueError, match="NaN"):
            _quantize_mxfp4_1x32(w_nan)
        with pytest.raises(ValueError, match="NaN"):
            fso.dense.prepare_weight(w_nan, format="mxfp4")

    # 4. ±Inf saturates cleanly to ±6.0 * 2^127 (b = 254, nibbles 0x7 / 0xF, satfinite semantics)
    w_inf = torch.zeros((128, 128), dtype=torch.bfloat16, device=dev)
    w_inf[0, 0] = float("inf")
    w_inf[0, 1] = float("-inf")
    w_inf_q, s_inf_q = _quantize_mxfp4_1x32(w_inf)
    assert int(s_inf_q[0, 0].item()) == 254
    assert int((w_inf_q[0, 0] & 0x0F).item()) == 7   # +6.0
    assert int(((w_inf_q[0, 0] >> 4) & 0x0F).item()) == 15  # -6.0
    assert bool((s_inf_q <= 254).all().item())

    # 5. End-to-end BF16 prepare_weight parity against zero-FSO FP64 decode of the quantized handle
    gen = _gen(42)
    for N_bf in (256, 12352, 17):
        w_bf = (torch.randn((N_bf, 256), dtype=torch.float32, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
        w_ref_u8, s_ref_u8 = _quantize_mxfp4_1x32(w_bf)
        dw_bf = fso.dense.prepare_weight(w_bf, format="mxfp4")
        assert dw_bf.out_features == N_bf and dw_bf.in_features == 256 and dw_bf.kind == "mxfp4"
        x_bf = _make_heavy_tail_x(8, 256, seed=43 + N_bf)
        y_bf = fso.dense.linear(x_bf, dw_bf)
        ref_fp64 = _dense_fp64_reference(x_bf, w_ref_u8, s_ref_u8)
        _assert_strict_fp64_parity(y_bf, ref_fp64, ctx=f"BF16 prepare_weight N={N_bf}")


def test_tma_oob_canary_poison_and_n_mod32_16():
    """Canary-poison buffers past [:N] (0x77/255/NaN) across N%32==16, sk/sp/peak, and st_sw8 fallback."""
    dev = torch.device("cuda")
    cases = [
        ("sp_n16",       8,     16,   256, True),
        ("sp_n48",       8,     48,   256, True),
        ("sp_n80",       8,     80,   256, True),
        ("sk_s4_n144",   8,    144,  4096, True),
        ("sk_s2_n208",   8,    208,  2048, True),
        ("sp_n12352",    8,  12352,   256, True),
        ("peak_n144",  256,    144,  2048, True),
        ("peak_n12352",256,  12352,  2048, True),
        ("st_sw8_n144",32768,  144,   256, False),  # hits sm100_peak_256x256_c2x1_st_sw8_id_fp4 fallback
    ]
    ctx = current_device_ctx()
    k_fb = plan_sm100_dense(32768, 144, 256, ctx=ctx, dtype="mxfp4").kernel_id
    assert k_fb == "sm100_peak_256x256_c2x1_st_sw8_id_fp4", f"Expected st_sw8 fallback, got {k_fb}"

    for tag, M, N, K, test_epi in cases:
        gen = _gen(3000 + M + N + K)
        # Oversized weight buffer poisoned with 0x77 immediately past row N
        w_big = torch.full((N + 128, K // 2), 0x77, dtype=torch.uint8, device=dev)
        w_clean = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev, generator=gen)
        w_big[:N].copy_(w_clean)
        w_view = w_big[:N]

        # Oversized scale buffer poisoned with 255 (UE8M0 NaN) immediately past row N
        sw_big = torch.full((N + 128, K // 32), 255, dtype=torch.uint8, device=dev)
        sw_clean = torch.randint(122, 131, (N, K // 32), dtype=torch.uint8, device=dev, generator=gen)
        sw_big[:N].copy_(sw_clean)
        sw_view = sw_big[:N]

        dw = fso.dense.prepare_weight(w_view, format="mxfp4", scale=sw_view)
        assert bool((w_big[N:] == 0x77).all().item()), f"{tag}: prepare_weight clobbered w canary!"
        assert bool((sw_big[N:] == 255).all().item()), f"{tag}: prepare_weight clobbered sw canary!"

        x = _make_heavy_tail_x(M, K, seed=3100 + M + N)
        y = fso.dense.linear(x, dw)
        ref = _dense_fp64_reference(x, w_clean, sw_clean)
        _assert_strict_fp64_parity(y, ref, ctx=f"canary {tag} plain")
        assert bool((w_big[N:] == 0x77).all().item()), f"{tag}: plain linear clobbered w canary!"
        assert bool((sw_big[N:] == 255).all().item()), f"{tag}: plain linear clobbered sw canary!"

        if test_epi:
            # Oversized bias & residual poisoned with NaN before and after valid slices
            b_big = torch.full((N + 64,), float("nan"), dtype=torch.bfloat16, device=dev)
            b_clean = (torch.randn((N,), dtype=torch.float32, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
            b_big[32 : 32 + N].copy_(b_clean)
            b_view = b_big[32 : 32 + N]

            r_big = torch.full((M * N + 64,), float("nan"), dtype=torch.bfloat16, device=dev)
            r_clean = (torch.randn((M, N), dtype=torch.float32, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
            r_big[32 : 32 + M * N].copy_(r_clean.reshape(-1))
            r_view = r_big[32 : 32 + M * N].view(M, N)

            y_e = fso.dense.linear(x, dw, bias=b_view, residual=r_view, activation="gelu_erf")
            ref_e = _dense_fp64_reference(x, w_clean, sw_clean, bias=b_clean, residual=r_clean, activation="gelu_erf")
            _assert_strict_fp64_parity(y_e, ref_e, ctx=f"canary {tag} epi")
            assert bool(torch.isnan(b_big[:32]).all().item() and torch.isnan(b_big[32 + N :]).all().item())
            assert bool(torch.isnan(r_big[:32]).all().item() and torch.isnan(r_big[32 + M * N :]).all().item())
            assert bool((w_big[N:] == 0x77).all().item() and (sw_big[N:] == 255).all().item())


def test_misaligned_noncontig_prepare_and_x_is_residual_aliasing():
    """Verify non-contiguous / 1B-misaligned w_u8 & sw_u8 in prepare_weight and x is residual aliasing."""
    dev = torch.device("cuda")
    N, K, M = 256, 256, 64
    w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=3500)

    # 1B-misaligned contiguous views
    w_pad = torch.zeros((N * (K // 2) + 16,), dtype=torch.uint8, device=dev)
    w_pad[1 : 1 + N * (K // 2)].copy_(w_u8.reshape(-1))
    w_mis = w_pad[1 : 1 + N * (K // 2)].view(N, K // 2)
    assert w_mis.data_ptr() % 16 == 1

    sw_pad = torch.zeros((N * (K // 32) + 16,), dtype=torch.uint8, device=dev)
    sw_pad[1 : 1 + N * (K // 32)].copy_(sw_u8.reshape(-1))
    sw_mis = sw_pad[1 : 1 + N * (K // 32)].view(N, K // 32)
    assert sw_mis.data_ptr() % 16 == 1

    w_mis_snap, sw_mis_snap = w_mis.clone(), sw_mis.clone()
    dw_mis = fso.dense.prepare_weight(w_mis, format="mxfp4", scale=sw_mis)
    assert dw_mis.weight.data_ptr() % 16 == 0 and dw_mis.scale.data_ptr() % 32 == 0
    assert torch.equal(w_mis, w_mis_snap) and torch.equal(sw_mis, sw_mis_snap)

    # Non-contiguous strided views
    w_nc = torch.stack([w_u8, w_u8], dim=1)[:, 0]
    sw_nc = torch.stack([sw_u8, sw_u8], dim=1)[:, 0]
    assert not w_nc.is_contiguous() and not sw_nc.is_contiguous()
    dw_nc = fso.dense.prepare_weight(w_nc, format="mxfp4", scale=sw_nc)

    x = _make_heavy_tail_x(M, K, seed=3501)
    x_snap = x.clone()
    ref = _dense_fp64_reference(x, w_u8, sw_u8)
    _assert_strict_fp64_parity(fso.dense.linear(x, dw_mis), ref, ctx="1B-misaligned prepare_weight")
    _assert_strict_fp64_parity(fso.dense.linear(x, dw_nc), ref, ctx="non-contig prepare_weight")

    # x is residual aliasing (N == K == 256): must match residual=x.clone() bit-for-bit & leave x untouched!
    y_alias = fso.dense.linear(x, dw_mis, residual=x, activation="gelu_erf")
    y_sep = fso.dense.linear(x, dw_mis, residual=x_snap, activation="gelu_erf")
    assert torch.equal(x, x_snap), "x is residual mutated caller x!"
    assert torch.equal(y_alias, y_sep), "x is residual diverged from separate residual!"
    ref_res = _dense_fp64_reference(x, w_u8, sw_u8, residual=x_snap, activation="gelu_erf")
    _assert_strict_fp64_parity(y_alias, ref_res, ctx="x is residual aliasing")


# All 7 Issue #15 Dense shapes (including N=12352 % 128 != 0)
ISSUE15_SHAPES = [
    ("gate_up", 12288, 2048),
    ("down", 2048, 6144),
    ("in_proj_n12352", 12352, 2048),
    ("qkv", 5120, 2048),
    ("o_proj", 2048, 4096),
    ("shared_up", 1024, 2048),
    ("shared_dn", 2048, 512),
]


@pytest.mark.parametrize("label,N,K", ISSUE15_SHAPES)
@pytest.mark.parametrize("M", [1, 8, 16, 32, 64, 128, 256, 512, 2048])
def test_issue15_all_shapes_and_ms_fp64_parity(label: str, N: int, K: int, M: int):
    """Verify ALL 7 Issue #15 shapes across M=1..2048 against zero-FSO pure-FP64 reference."""
    w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=100 + N + K + M)
    dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
    x = _make_heavy_tail_x(M, K, seed=200 + N + K + M)

    y = fso.dense.linear(x, dw)
    ref = _dense_fp64_reference(x, w_u8, sw_u8)
    _assert_strict_fp64_parity(y, ref, ctx=f"{label} [{N}x{K}] M={M}")

    # Pre-quantized (xq, x_scale) must be 100% bit-exact with bf16 x
    if M in (1, 64, 256, 2048):
        xq, sx = fso.dense.quantize_activation(x)
        y_pq = fso.dense.linear(xq, dw, x_scale=sx)
        assert torch.equal(y_pq, y), f"{label} M={M}: prequant diverged from bf16 x!"


@pytest.mark.parametrize("M,N,K", _EPILOGUE_ROUTE_SHAPES)
def test_epilogues_all_routes_and_odd_n(M: int, N: int, K: int):
    """Verify bias, residual, gelu_erf, full combo, 3-D shapes & non-contiguous x across ALL 38 dense cubins."""
    w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=400 + M + N + K)
    dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
    gen = _gen(500 + M + N + K)
    x = _make_heavy_tail_x(M, K, seed=501 + M + N)
    bias = (torch.randn((N,), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    res = (torch.randn((M, N), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)

    for tag, kw in [
        ("plain", {}),
        ("bias", dict(bias=bias)),
        ("gelu", dict(activation="gelu_erf")),
        ("res", dict(residual=res)),
        ("all_epi", dict(bias=bias, residual=res, activation="gelu_erf")),
    ]:
        y = fso.dense.linear(x, dw, **kw)
        ref = _dense_fp64_reference(x, w_u8, sw_u8, **kw)
        _assert_strict_fp64_parity(y, ref, ctx=f"M={M} N={N} K={K} {tag}")

    # 3-D leading shape & non-contiguous x check on representative shapes
    if M == 16 or (M == 33 and N == 17):
        x_nc = torch.stack([x, x], dim=1)[:, 0]
        assert not x_nc.is_contiguous() and torch.equal(x_nc, x)
        y_nc = fso.dense.linear(x_nc, dw, bias=bias, residual=res, activation="gelu_erf")
        y_c = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
        assert torch.equal(y_nc, y_c), f"Non-contiguous x diverged for M={M} N={N}!"
    if M == 8 and N == 12352:
        y3 = fso.dense.linear(x.view(2, 4, K), dw, bias=bias, residual=res.view(2, 4, N), activation="gelu_erf")
        y2 = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
        assert y3.shape == (2, 4, N) and torch.equal(y3.view(8, N), y2)


def test_edge_m0_k0_zeros_extreme_scales_and_nan_isolation():
    """Verify M=0, K=0 (B-2), all-zero/-0.0, non-canceling extreme scales (0 ULP), and NaN/Inf isolation."""
    dev = torch.device("cuda")
    gen = _gen(600)

    # M = 0 across N % 128 == 0, N = 12352, and odd N = 17
    for N in (256, 12352, 17):
        w_u8, sw_u8 = _make_mxfp4_weight(N, 256, seed=600 + N)
        dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
        x0 = torch.empty((0, 256), dtype=torch.bfloat16, device=dev)
        bias = torch.randn((N,), dtype=torch.bfloat16, device=dev, generator=gen)
        res0 = torch.empty((0, N), dtype=torch.bfloat16, device=dev)
        y0 = fso.dense.linear(x0, dw, bias=bias, residual=res0, activation="gelu_erf")
        assert y0.shape == (0, N) and y0.dtype == torch.bfloat16

    # B-2 regression: K = 0 on quantize_activation (1D/2D/3D), _flatten_x (linear), dense_linear & dense_linear_quantized
    for shape, exp_m in [((4, 0), 4), ((2, 3, 0), 6), ((0,), 1), ((0, 0), 0)]:
        xq_k0, sx_k0 = fso.dense.quantize_activation(torch.empty(shape, dtype=torch.bfloat16, device=dev))
        assert tuple(xq_k0.shape) == (exp_m, 0) and xq_k0.dtype == torch.float8_e4m3fn
        assert tuple(sx_k0.shape) == (0,) and sx_k0.dtype == torch.int32

    N = 128
    x_k0 = torch.empty((4, 0), dtype=torch.bfloat16, device=dev)
    w_k0 = torch.empty((N, 0), dtype=torch.uint8, device=dev)
    s_k0 = torch.empty((0,), dtype=torch.int32, device=dev)
    b_k0 = torch.randn((N,), dtype=torch.bfloat16, device=dev, generator=gen)
    r_k0 = torch.randn((4, N), dtype=torch.bfloat16, device=dev, generator=gen)
    y_k0 = torch.ops.fish_scales_ops.dense_linear(x_k0, w_k0, s_k0, "mxfp4", b_k0, None, r_k0, "gelu_erf")
    ref_k0 = (F.gelu(b_k0.float(), approximate="none").unsqueeze(0) + r_k0.float()).to(torch.bfloat16)
    assert torch.equal(y_k0, ref_k0), "K=0 dense_linear epilogue mismatch!"

    # Also test public fso.dense.linear with 2D & 3D K==0 (exercises _flatten_x directly)
    dw_k0 = fso.dense.DenseWeight("mxfp4", "mxfp4", current_device_ctx().arch, 0, N, w_k0, s_k0)
    y_k0_pub = fso.dense.linear(x_k0, dw_k0, bias=b_k0, residual=r_k0, activation="gelu_erf")
    assert torch.equal(y_k0_pub, ref_k0)
    y_k0_3d = fso.dense.linear(
        torch.empty((2, 2, 0), dtype=torch.bfloat16, device=dev),
        dw_k0,
        bias=b_k0,
        residual=r_k0.view(2, 2, N),
        activation="gelu_erf",
    )
    assert y_k0_3d.shape == (2, 2, N) and torch.equal(y_k0_3d.view(4, N), ref_k0)

    # K = 0 dense_linear_quantized (both bf16 and prequant from quantize_activation)
    ref_k0_nores = F.gelu(b_k0.float(), approximate="none").unsqueeze(0).expand(4, N).contiguous().to(torch.bfloat16)
    yq_ref_k0, sy_ref_k0 = fso.dense.quantize_activation(ref_k0_nores)
    yq_k0_bf, sy_k0_bf = torch.ops.fish_scales_ops.dense_linear_quantized(
        x_k0, w_k0, s_k0, "mxfp4", b_k0, None, "gelu_erf"
    )
    assert torch.equal(yq_k0_bf, yq_ref_k0) and torch.equal(sy_k0_bf, sy_ref_k0)
    xq_k0, sx_k0 = fso.dense.quantize_activation(x_k0)
    yq_k0_pq, sy_k0_pq = torch.ops.fish_scales_ops.dense_linear_quantized(
        xq_k0, w_k0, s_k0, "mxfp4", b_k0, sx_k0, "gelu_erf"
    )
    assert torch.equal(yq_k0_pq, yq_ref_k0) and torch.equal(sy_k0_pq, sy_ref_k0)

    # All-zero (0x00) and -0.0 (0x88) weights across b in {0, 254}
    for byte_val, b_scale in [(0x00, 0), (0x88, 254), (0x00, 254)]:
        w_z = torch.full((256, 128), byte_val, dtype=torch.uint8, device=dev)
        sw_z = torch.full((256, 8), b_scale, dtype=torch.uint8, device=dev)
        dw_z = fso.dense.prepare_weight(w_z, format="mxfp4", scale=sw_z)
        x = torch.randn((16, 256), dtype=torch.bfloat16, device=dev, generator=gen)
        y = fso.dense.linear(x, dw_z)
        assert torch.isfinite(y).all() and (y == 0).all()

    # V-1b: Non-canceling +6.0 (0x77) weights across ALL extreme UE8M0 scales b in {0,1,10,126,127,128,244,254}
    # Paired with compensating activation scales b_x = 254 - b_w so (b_x-127)+(b_w-127)=0 -> exact +1536.0 (0 ULP!).
    w_pos6 = torch.full((128, 128), 0x77, dtype=torch.uint8, device=dev)  # +6.0 / +6.0 (non-canceling!)
    xq_ones = torch.ones((8, 256), dtype=torch.float8_e4m3fn, device=dev)
    for b_w in (0, 1, 10, 126, 127, 128, 244, 254):
        b_x = 254 - b_w
        sw_ext = torch.full((128, 8), b_w, dtype=torch.uint8, device=dev)
        dw_ext = fso.dense.prepare_weight(w_pos6, format="mxfp4", scale=sw_ext)
        sx_u8 = torch.full((8, 8), b_x, dtype=torch.uint8, device=dev)
        sx_ext = _pack_sm100_act_scales_u8(sx_u8)
        y_ext = fso.dense.linear(xq_ones, dw_ext, x_scale=sx_ext)
        ref_ext = torch.full((8, 128), 6.0 * 256.0, dtype=torch.float64, device=dev)
        assert ref_ext.abs().min().item() > 0.0
        ulp = _bf16_ulp_dist(y_ext, ref_ext)
        assert int(ulp.max().item()) == 0, f"extreme b_w={b_w}/b_x={b_x}: max_ulp={int(ulp.max().item())}"

    # Also verify non-canceling BF16 path at extreme scales b_w=10 (x=2^100) and b_w=150 (x=2^-20)
    for b_w, x_val in [(10, 2.0 ** 100), (150, 2.0 ** -20)]:
        sw_bf = torch.full((128, 8), b_w, dtype=torch.uint8, device=dev)
        dw_bf = fso.dense.prepare_weight(w_pos6, format="mxfp4", scale=sw_bf)
        x_bf = torch.full((8, 256), x_val, dtype=torch.bfloat16, device=dev)
        y_bf = fso.dense.linear(x_bf, dw_bf)
        ref_bf = _dense_fp64_reference(x_bf, w_pos6, sw_bf)
        assert ref_bf.abs().min().item() > 0.0
        assert int(_bf16_ulp_dist(y_bf, ref_bf).max().item()) == 0

    # Single-row NaN / +Inf / -Inf isolation across Decode (M=8) and Prefill (M=256)
    for M in (8, 256):
        w_u8, sw_u8 = _make_mxfp4_weight(256, 256, seed=650 + M)
        dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
        x_clean = torch.randn((M, 256), dtype=torch.bfloat16, device=dev, generator=_gen(660 + M))
        y_clean = fso.dense.linear(x_clean, dw)
        x_bad = x_clean.clone()
        x_bad[0, 0] = float("nan")
        x_bad[1, 3] = float("inf")
        x_bad[2, 7] = float("-inf")
        y_bad = fso.dense.linear(x_bad, dw)
        assert torch.equal(y_bad[3:], y_clean[3:]), f"M={M}: NaN/±Inf leaked across token rows!"


@pytest.mark.parametrize("M,N,K", _QOUT_SHAPES)
def test_linear_quantized_all_qout_fp4_cubins(M: int, N: int, K: int):
    """Verify all 3 sm100_qout_*_fp4 cubins against independent zero-FSO FP64 + scale unpack + internal parity."""
    w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=700 + M + N)
    dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
    x = _make_heavy_tail_x(M, K, seed=701 + M)
    bias = (torch.randn((N,), dtype=torch.float32, device="cuda", generator=_gen(702 + M + N)) * 0.25).to(torch.bfloat16)

    for tag, kw in [
        ("plain", {}),
        ("bias", dict(bias=bias)),
        ("gelu", dict(activation="gelu_erf")),
        ("bias_gelu", dict(bias=bias, activation="gelu_erf")),
    ]:
        yq, sy = fso.dense.linear_quantized(x, dw, **kw)
        assert yq.shape == (M, N) and yq.dtype == torch.float8_e4m3fn
        if M == 0:
            assert sy.numel() == 0
            continue
        # 1. Independent zero-FSO FP64 + SM100 atom scale unpack (sy<=254, padded rows==0)
        ref_bf16_f64 = _dense_fp64_reference(x, w_u8, sw_u8, **kw)
        _assert_qout_fp64_parity(yq, sy, ref_bf16_f64, ctx=f"qout M={M} N={N} {tag}")
        # 2. Internal bit-exact consistency with quantize_activation(linear(...))
        y_bf16 = fso.dense.linear(x, dw, **kw)
        yq_ref, sy_ref = fso.dense.quantize_activation(y_bf16)
        assert torch.equal(yq, yq_ref), f"qout M={M} N={N} {tag}: fp8 bytes diverged!"
        assert torch.equal(sy, sy_ref), f"qout M={M} N={N} {tag}: scale words diverged!"


def test_linear_quantized_graph_mutation_and_nan_isolation():
    """Verify qout CUDA Graph capture + 50-replay + ALL-4-input mutation vs FP64 + NaN/Inf row isolation."""
    dev = torch.device("cuda")
    M, N, K = 256, 5120, 512  # hits sm100_qout_128x128_c1x1_fp4
    w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=750)
    dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
    x = _make_heavy_tail_x(M, K, seed=751)
    bias = (torch.randn((N,), dtype=torch.float32, device=dev, generator=_gen(752)) * 0.25).to(torch.bfloat16)

    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            yq_cap, sy_cap = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
        g.replay()
    s.synchronize()

    yq_eager, sy_eager = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
    torch.cuda.synchronize()
    assert torch.equal(yq_cap, yq_eager) and torch.equal(sy_cap, sy_eager)

    for _ in range(1000):
        with torch.cuda.stream(s):
            g.replay()
    s.synchronize()
    assert torch.equal(yq_cap, yq_eager) and torch.equal(sy_cap, sy_eager)

    # Mutate ALL 4 inputs in-place (x, weight, scale, bias) & verify against independent zero-FSO FP64
    prev_yq = yq_cap.clone()
    w_u8_2, sw_u8_2 = _make_mxfp4_weight(N, K, seed=760)
    sq_2 = _ue8m0_scale_handle(sw_u8_2.unsqueeze(0))[0]
    x.copy_(_make_heavy_tail_x(M, K, seed=761) * 1.5)
    dw.weight.copy_(w_u8_2)
    dw.scale.copy_(sq_2)
    bias.copy_((torch.randn((N,), dtype=torch.float32, device=dev, generator=_gen(762)) * 0.75).to(torch.bfloat16))
    torch.cuda.synchronize()

    with torch.cuda.stream(s):
        g.replay()
    s.synchronize()
    assert not torch.equal(yq_cap, prev_yq), "qout output unchanged after ALL-4-input mutation!"
    ref_mut = _dense_fp64_reference(x, w_u8_2, sw_u8_2, bias=bias, activation="gelu_erf")
    _assert_qout_fp64_parity(yq_cap, sy_cap, ref_mut, ctx="qout post-4-input-mutation replay")

    # Single-row NaN / +Inf / -Inf isolation on qout (yq & unpacked sy rows [3:] untouched!)
    yq_c, sy_c = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
    sy_c_u8, _ = _unpack_sm100_act_scales_u8(sy_c, M, N)
    x_bad = x.clone()
    x_bad[0, 0] = float("nan")
    x_bad[1, 3] = float("inf")
    x_bad[2, 5] = float("-inf")
    yq_b, sy_b = fso.dense.linear_quantized(x_bad, dw, bias=bias, activation="gelu_erf")
    sy_b_u8, _ = _unpack_sm100_act_scales_u8(sy_b, M, N)
    assert torch.equal(yq_b[3:], yq_c[3:]), "qout NaN/±Inf leaked into clean yq rows!"
    assert torch.equal(sy_b_u8[3:], sy_c_u8[3:]), "qout NaN/±Inf leaked into clean sy rows!"


def test_graph_1000_replay_all_input_mutation_and_dual_stream():
    """CUDA Graph capture, 1000-replay determinism, ALL-5-input mutation vs FP64, 1000-call leak, dual-stream."""
    routes = [
        ("decode_sk_s4", 8, 2048, 4096),
        ("decode_sp_n12352", 8, 12352, 2048),
        ("midm_peak_n12352", 256, 12352, 2048),
        ("prefill_clc_n12352", 2048, 12352, 2048),
    ]
    for label, M, N, K in routes:
        gen = _gen(802 + M + N)
        w_u8, sw_u8 = _make_mxfp4_weight(N, K, seed=800 + M + N)
        dw = fso.dense.prepare_weight(w_u8, format="mxfp4", scale=sw_u8)
        x = _make_heavy_tail_x(M, K, seed=801 + M)
        bias = (torch.randn((N,), dtype=torch.float32, device="cuda", generator=gen) * 0.25).to(torch.bfloat16)
        res = (torch.randn((M, N), dtype=torch.float32, device="cuda", generator=gen) * 0.25).to(torch.bfloat16)

        s = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                y_cap = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
            g.replay()
        s.synchronize()

        y_eager = fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf")
        torch.cuda.synchronize()
        assert torch.equal(y_cap, y_eager), f"{label}: captured output drifted from eager!"

        n_rep = 1000
        for _ in range(n_rep):
            with torch.cuda.stream(s):
                g.replay()
        s.synchronize()
        assert torch.equal(y_cap, y_eager), f"{label}: drifted over {n_rep} CUDA Graph replays!"

        # Mutate ALL 5 dynamic & static inputs in-place (x, weight, scale, bias, residual)!
        prev = y_cap.clone()
        w_u8_2, sw_u8_2 = _make_mxfp4_weight(N, K, seed=900 + M + N)
        sq_2 = _ue8m0_scale_handle(sw_u8_2.unsqueeze(0))[0]
        x.copy_(_make_heavy_tail_x(M, K, seed=901 + M) * 1.75)
        dw.weight.copy_(w_u8_2)
        dw.scale.copy_(sq_2)
        bias.copy_((torch.randn((N,), dtype=torch.float32, device="cuda", generator=gen) * 0.75).to(torch.bfloat16))
        res.copy_((torch.randn((M, N), dtype=torch.float32, device="cuda", generator=gen) * 0.75).to(torch.bfloat16))
        torch.cuda.synchronize()

        with torch.cuda.stream(s):
            g.replay()
        s.synchronize()
        assert not torch.equal(y_cap, prev), f"{label}: output unchanged after ALL-5-input mutation!"
        ref_mut = _dense_fp64_reference(x, w_u8_2, sw_u8_2, bias=bias, residual=res, activation="gelu_erf")
        _assert_strict_fp64_parity(y_cap, ref_mut, ctx=f"{label} post-5-input-mutation replay")

    # 1,000-call zero-leak check (PyTorch allocator + CUDA driver free memory)
    gen_l = _gen(951)
    w_l, sw_l = _make_mxfp4_weight(12352, 2048, seed=950)
    dw_l = fso.dense.prepare_weight(w_l, format="mxfp4", scale=sw_l)
    warm_y = fso.dense.linear(torch.randn((8, 2048), dtype=torch.bfloat16, device="cuda", generator=gen_l), dw_l)
    del warm_y
    torch.cuda.synchronize()
    mem0 = torch.cuda.memory_allocated()
    free0, _tot0 = torch.cuda.mem_get_info()
    for step in range(1000):
        m_s = (step % 5) * 16 + 1
        x_s = torch.randn((m_s, 2048), dtype=torch.bfloat16, device="cuda", generator=gen_l)
        y_s = fso.dense.linear(x_s, dw_l)
        del x_s, y_s
    torch.cuda.synchronize()
    free1, _tot1 = torch.cuda.mem_get_info()
    assert torch.cuda.memory_allocated() == mem0, "PyTorch CUDA memory leak in 1000-call dense loop!"
    assert (free0 - free1) < 32 * (1 << 20), f"Driver free memory dropped by {(free0 - free1)/(1<<20):.1f} MiB!"

    # Dual-stream concurrent eager + dual-stream concurrent CUDA Graph replay stress (verified vs FP64)
    gen_ds = _gen(964)
    w0, sw0 = _make_mxfp4_weight(12352, 2048, seed=960)
    w1, sw1 = _make_mxfp4_weight(2048, 4096, seed=961)
    dw0 = fso.dense.prepare_weight(w0, format="mxfp4", scale=sw0)
    dw1 = fso.dense.prepare_weight(w1, format="mxfp4", scale=sw1)
    x0 = _make_heavy_tail_x(64, 2048, seed=962)
    b0 = (torch.randn((12352,), dtype=torch.float32, device="cuda", generator=gen_ds) * 0.25).to(torch.bfloat16)
    r0 = (torch.randn((64, 12352), dtype=torch.float32, device="cuda", generator=gen_ds) * 0.25).to(torch.bfloat16)
    x1 = _make_heavy_tail_x(256, 4096, seed=963)
    b1 = (torch.randn((2048,), dtype=torch.float32, device="cuda", generator=gen_ds) * 0.25).to(torch.bfloat16)
    r1 = (torch.randn((256, 2048), dtype=torch.float32, device="cuda", generator=gen_ds) * 0.25).to(torch.bfloat16)

    ref0 = fso.dense.linear(x0, dw0, bias=b0, residual=r0, activation="gelu_erf")
    ref1 = fso.dense.linear(x1, dw1, bias=b1, residual=r1, activation="gelu_erf")
    torch.cuda.synchronize()
    assert ref0.abs().max().item() > 0.1 and ref1.abs().max().item() > 0.1
    _assert_strict_fp64_parity(ref0, _dense_fp64_reference(x0, w0, sw0, bias=b0, residual=r0, activation="gelu_erf"), ctx="dual-stream s0 fp64")
    _assert_strict_fp64_parity(ref1, _dense_fp64_reference(x1, w1, sw1, bias=b1, residual=r1, activation="gelu_erf"), ctx="dual-stream s1 fp64")

    s0, s1 = torch.cuda.Stream(), torch.cuda.Stream()
    o0s, o1s = [], []
    for _ in range(16):
        with torch.cuda.stream(s0):
            o0s.append(fso.dense.linear(x0, dw0, bias=b0, residual=r0, activation="gelu_erf"))
        with torch.cuda.stream(s1):
            o1s.append(fso.dense.linear(x1, dw1, bias=b1, residual=r1, activation="gelu_erf"))
    s0.synchronize()
    s1.synchronize()
    for i, (a, b) in enumerate(zip(o0s, o1s)):
        assert torch.equal(a, ref0), f"Dual-stream eager s0 round {i} drifted!"
        assert torch.equal(b, ref1), f"Dual-stream eager s1 round {i} drifted!"

    g0, g1 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.stream(s0):
        with torch.cuda.graph(g0, stream=s0):
            y0_g = fso.dense.linear(x0, dw0, bias=b0, residual=r0, activation="gelu_erf")
    s0.synchronize()
    with torch.cuda.stream(s1):
        with torch.cuda.graph(g1, stream=s1):
            y1_g = fso.dense.linear(x1, dw1, bias=b1, residual=r1, activation="gelu_erf")
    s1.synchronize()

    for _ in range(40):
        with torch.cuda.stream(s0):
            g0.replay()
        with torch.cuda.stream(s1):
            g1.replay()
    s0.synchronize()
    s1.synchronize()
    assert torch.equal(y0_g, ref0), "Dual-stream graph replay s0 drifted!"
    assert torch.equal(y1_g, ref1), "Dual-stream graph replay s1 drifted!"


@pytest.mark.parametrize("M", [1, 64, 256, 2048])
def test_caller_padded_projection(M: int):
    """N=12352 can use raw W, or caller-padded N=12416 for quantized output."""
    n, k, pad = 12352, 2048, 64
    x = _make_heavy_tail_x(M, k, seed=9901 + M)
    w, sf = _make_mxfp4_weight(n, k, seed=9902 + M)
    raw = fso.dense.prepare_weight(w, format="mxfp4", scale=sf)
    assert raw.weight.data_ptr() == w.data_ptr() and raw.weight.shape == (n, k // 2)
    padded = fso.dense.prepare_weight(
        F.pad(w, (0, 0, 0, pad)), format="mxfp4", scale=F.pad(sf, (0, 0, 0, pad))
    )
    assert torch.equal(raw.scale, padded.scale)
    y = fso.dense.linear(x, raw)
    yp = fso.dense.linear(x, padded)
    assert torch.equal(yp[:, :n], y) and torch.count_nonzero(yp[:, n:]) == 0
    xq, sx = fso.dense.quantize_activation(x)
    q, sq = fso.dense.linear_quantized(xq, padded, x_scale=sx)
    q_ref, sq_ref = fso.dense.linear_quantized(x, padded)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)) and torch.equal(sq, sq_ref)
    assert torch.count_nonzero(q[:, n:].float()) == 0
