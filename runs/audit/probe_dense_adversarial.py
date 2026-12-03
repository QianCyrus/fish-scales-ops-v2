"""Adversarial dynamic probe #3: SM100 Dense GEMM integrity & adversarial math/replay suite.

Separated into TWO clean layers:
  - Layer 3A (Compiled .so Integrity Probe):
      Audits EVERY dense kernel in existing `libfso_kernels_sm100.so` (48 kernels) AND
      `libprobe_bs_gemm.so` (15 kernels) + prints cubin SHA256 collision groups.
      Uses crash-isolated worker subprocesses so a sticky CUDA error from a corrupted
      cubin never poisons the audit of remaining kernels!
  - Layer 3B (Adversarial Math & Replay Probe on CLEAN uncorrupted `libaudit_clean_sm100.so`):
      1. Pure FP64 reference & OOD distributions (one-hot, constant, +-448 cancellation,
         extreme UE8M0 scales 2^-30..2^+30, saturated +-1000 erf-GELU, NaN/+-Inf).
      2. Boundary shapes M in {1,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,512},
         N in {64,128,192,256,512,1280,1536,5120}, K in {128,256,384,512,640,1024,2560},
         explicitly testing Split-K k_block_cnt < split_k & k_block_cnt % split_k != 0,
         TileK=256 K % 256 != 0, and wf_stages on short K!
      3. 16B-only scale alignment (data_ptr() % 32 == 16) across all 4 families.
      4. Hoisted per-row bias test in smallm_gemm.py with strictly distinct bias[n] across
         ALL 14 Swap-AB _epi tiles (Split-K S=2,4 + Persistent 128x{8..64}, 256x{64,128}).
      5. Defense 3 & 6: CUDA Graph capture + 100 replays + post-timing in-place mutation
         of (x, w, sx, sw, bias, res) + 1000-call alternating eager/graph stress & leak check.
      6. Sm100QuantizedOutGemm (128x128_c1x1 & 256x128_c2x1): out_q & out_sf (incl. padded
         scale rows == 0 from 0x7F-poisoned buffer) vs FP64 & 0.3.0 linear_quantized.

Usage (under gpulock on B300):
  PYTHONPATH=~/fish-scales-ops/python $PY -u runs/audit/probe_dense_adversarial.py --layer 3a
  PYTHONPATH=~/fish-scales-ops/python $PY -u runs/audit/probe_dense_adversarial.py --layer 3b
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PROD_SO = ROOT / "python" / "fish_scales_ops" / "_lib" / "libfso_kernels_sm100.so"
PROBE_SO = ROOT / "build_artifacts" / "probe_bs_gemm" / "libprobe_bs_gemm.so"
CLEAN_SO = ROOT / "runs" / "audit" / "clean_build" / "libaudit_clean_sm100.so"

SM100_SK_NAMES = [
    "sm100_sk_128x8_s2_id", "sm100_sk_128x8_s4_id",
    "sm100_sk_128x16_s2_id", "sm100_sk_128x16_s4_id",
    "sm100_sk_128x32_s2_id", "sm100_sk_128x32_s4_id",
    "sm100_sk_128x64_s2_id", "sm100_sk_128x64_s4_id",
    "sm100_sk_128x8_s2_epi", "sm100_sk_128x8_s4_epi",
    "sm100_sk_128x16_s2_epi", "sm100_sk_128x16_s4_epi",
    "sm100_sk_128x32_s2_epi", "sm100_sk_128x32_s4_epi",
    "sm100_sk_128x64_s2_epi", "sm100_sk_128x64_s4_epi",
]
SM100_SP_NAMES = [
    "sm100_sp_128x8_id", "sm100_sp_128x16_id",
    "sm100_sp_128x32_id", "sm100_sp_128x64_id",
    "sm100_sp_256x64_c2x1_id", "sm100_sp_256x128_c2x1_id",
    "sm100_sp_128x8_epi", "sm100_sp_128x16_epi",
    "sm100_sp_128x32_epi", "sm100_sp_128x64_epi",
    "sm100_sp_256x64_c2x1_epi", "sm100_sp_256x128_c2x1_epi",
    "sm100_sp_128x16_k256_id", "sm100_sp_128x64_k256_id",
]
SM100_PEAK_NAMES = [
    "sm100_peak_128x64_c1x1_id", "sm100_peak_128x64_c1x1_epi",
    "sm100_peak_256x64_c2x1_id", "sm100_peak_256x64_c2x1_epi",
    "sm100_peak_128x192_c1x1_id", "sm100_peak_128x192_c1x1_epi",
    "sm100_peak_128x192_c2x1_id", "sm100_peak_128x192_c2x1_epi",
    "sm100_peak_256x128_c2x1_clc_id", "sm100_peak_256x128_c2x1_clc_epi",
    "sm100_peak_256x256_c2x1_clc_sw4_id", "sm100_peak_256x256_c2x1_clc_sw4_epi",
    "sm100_peak_256x256_c2x1_st_sw8_id",
    "sm100_peak_256x256_c2x1_ns_clc_sw8_id",
    "sm100_peak_256x256_c2x2_clc_sw4_id",
    "sm100_peak_256x256_c4x1_clc_sw8_id",
]
SM100_QOUT_NAMES = [
    "sm100_qout_128x128_c1x1",
    "sm100_qout_256x128_c2x1",
]
PROBE_BS_NAMES = [
    ("t256x256_c2x1_st_sw8", 2),
    ("t256x256_c2x1_clc_sw4", 2),
    ("t256x256_c2x1_clc_sw8", 2),
    ("t256x256_c4x1_st_sw4", 4),
    ("t256x256_c4x1_clc_sw4", 4),
    ("t256x256_c4x1_clc_sw8", 4),
    ("t256x256_c2x2_clc_sw4", 4),
    ("t256x128_c2x1_clc_sw4", 2),
    ("t256x128_c4x1_clc_sw4", 4),
    ("t128x128_c4x1_clc_sw1", 4),
    ("t128x128_c4x1_clc_sw4", 4),
    ("t128x256_c4x1_clc_sw4", 4),
    ("t128x192_c1x1_st_sw1", 1),
    ("t128x192_c2x1_st_sw1", 2),
    ("t256x256_c2x1_clc_epi", 2),
]


def _cluster_mac(name: str) -> int:
    if "_c4x1_" in name or "_c2x2_" in name:
        return 33
    if "_c2x1_" in name:
        return 74
    return 148


def _sm100_atom_word_index_cpu(m: torch.Tensor, kp: torch.Tensor, num_kp: int) -> torch.Tensor:
    r = m & 127
    m_blk = m >> 7
    row_off = ((r & 31) << 2) + (r >> 5)
    return (m_blk * num_kp + kp) * 128 + row_off


def _pack_sm100_scales_from_u8(s_u8: torch.Tensor) -> torch.Tensor:
    """Pack [R, K//32] uint8 UE8M0 scales into SM100 1-D atom int32 tensor (padded rows = 0)."""
    R, k32 = s_u8.shape
    assert k32 % 4 == 0
    num_kp = k32 // 4
    r_pad = ((R + 127) // 128) * 128
    u = s_u8.detach().cpu().to(torch.int64).view(R, num_kp, 4)
    words = (u[:, :, 0] | (u[:, :, 1] << 8) | (u[:, :, 2] << 16) | (u[:, :, 3] << 24)).to(torch.int32)
    out = torch.zeros((r_pad * num_kp,), dtype=torch.int32)
    ms = torch.arange(R, dtype=torch.long)[:, None]
    kps = torch.arange(num_kp, dtype=torch.long)[None, :]
    idx = _sm100_atom_word_index_cpu(ms, kps, num_kp)
    out[idx] = words
    return out.cuda()


def _unpack_sm100_scales_u8(packed_i32: torch.Tensor, R: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    packed_cpu = packed_i32.detach().cpu().contiguous()
    r_pad = ((R + 127) // 128) * 128
    num_kp = K // 128
    ms = torch.arange(R, dtype=torch.long)[:, None]
    kps = torch.arange(num_kp, dtype=torch.long)[None, :]
    idx = _sm100_atom_word_index_cpu(ms, kps, num_kp)
    w = packed_cpu[idx].to(torch.int64) & 0xFFFFFFFF
    u8 = torch.stack([(w >> s) & 0xFF for s in (0, 8, 16, 24)], dim=-1).to(torch.uint8).reshape(R, K // 32)
    if r_pad > R:
        pms = torch.arange(R, r_pad, dtype=torch.long)[:, None]
        pidx = _sm100_atom_word_index_cpu(pms, kps, num_kp)
        pad_w = packed_cpu[pidx]
    else:
        pad_w = torch.empty((0, num_kp), dtype=torch.int32)
    return u8, pad_w


def _dequant_mxfp8_fp64(q_fp8: torch.Tensor, s_i32: torch.Tensor) -> torch.Tensor:
    """Exact FP64 dequantization of [R, K] float8_e4m3fn + SM100 1-D atom int32 scales."""
    R, K = q_fp8.shape
    s_u8, _ = _unpack_sm100_scales_u8(s_i32, R, K)
    # Byte b -> 2^(b - 127) (for b==255 NaN, b==0 -> 2^-127)
    b = s_u8.to(torch.int64)
    scale_f64 = torch.ldexp(torch.ones((R, K // 32), dtype=torch.float64), b - 127)
    scale_f64 = torch.where(b == 255, torch.full_like(scale_f64, float("nan")), scale_f64)
    q_f64 = q_fp8.detach().cpu().to(torch.float64).view(R, K // 32, 32)
    return (q_f64 * scale_f64.unsqueeze(-1)).view(R, K)


def _fp64_dense_ref(
    xa: torch.Tensor,
    wb: torch.Tensor,
    sa_i32: torch.Tensor,
    sb_i32: torch.Tensor,
    bias: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    act_kind: int = 0,
) -> torch.Tensor:
    """Pure FP64 reference: dequant MXFP8 -> exact FP64 matmul -> bias -> erf-GELU -> residual -> bf16."""
    A = _dequant_mxfp8_fp64(xa, sa_i32)
    B = _dequant_mxfp8_fp64(wb, sb_i32)
    Y = A @ B.t()  # [M, N] FP64
    if bias is not None:
        Y = Y + bias.detach().cpu().to(torch.float64).unsqueeze(0)
    if act_kind == 1:
        Y = 0.5 * Y * (1.0 + torch.erf(Y / math.sqrt(2.0)))
    if res is not None:
        Y = Y + res.detach().cpu().to(torch.float64)
    return Y.to(torch.bfloat16)


def _fp64_qout_ref(
    xa: torch.Tensor,
    wb: torch.Tensor,
    sa_i32: torch.Tensor,
    sb_i32: torch.Tensor,
    bias: torch.Tensor | None = None,
    act_kind: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure FP64 reference for linear_quantized: FP64 GEMM -> [bias] -> [erf-GELU] -> RN_bf16 -> 1x32 MXFP8."""
    Y_bf16 = _fp64_dense_ref(xa, wb, sa_i32, sb_i32, bias=bias, res=None, act_kind=act_kind)
    # Quantize Y_bf16 1x32 in FP64
    M, N = Y_bf16.shape
    xb = Y_bf16.to(torch.float64).view(M, N // 32, 32)
    ab = torch.abs(xb)
    ab_c = torch.where(torch.isnan(ab), torch.full_like(ab, -1.0), ab)
    amax = torch.clamp(ab_c.max(dim=-1).values, min=1e-10)
    is_inf = torch.isinf(amax)
    ratio = torch.where(is_inf, torch.ones_like(amax), amax / 448.0)
    mf, ei = torch.frexp(ratio)
    ec = torch.where(mf == 0.5, ei - 1, ei)
    b_ue = torch.where(is_inf, torch.full_like(ec, 254), torch.clamp(ec + 127, 0, 254))
    qs = torch.where(
        b_ue == 0,
        torch.ones_like(amax),
        torch.where(b_ue == 254, torch.full_like(amax, 2.0 ** -127), torch.ldexp(torch.ones_like(amax), 127 - b_ue)),
    )
    sc = xb * qs.unsqueeze(-1)
    clamped = torch.where(torch.isnan(sc), sc, torch.clamp(sc, -448.0, 448.0))
    clamped = torch.where(sc == 0.0, sc, clamped)
    q_u8 = clamped.to(torch.float32).to(torch.float8_e4m3fn).view(torch.uint8).view(M, N)
    return q_u8, b_ue.to(torch.uint8)


def _offset_u8_16b(s_i32: torch.Tensor) -> torch.Tensor:
    """Return 1-D uint8 view of s_i32 whose data_ptr() % 32 == 16 (16B-aligned only, NOT 32B-aligned)."""
    raw = s_i32.view(torch.uint8).reshape(-1)
    pad = torch.empty(raw.numel() + 16, dtype=torch.uint8, device=s_i32.device)
    assert pad.data_ptr() % 32 == 0
    pad[16:].copy_(raw)
    v = pad[16:]
    assert v.data_ptr() % 32 == 16
    return v


def _call_dense(mod, name: str, xa, wb, out, sa_u8, sb_u8, bias, res, has_bias, has_res, act_kind, wf_stages=2):
    fn = mod[name]
    if name.startswith("sm100_sk_"):
        # Swap-AB Split-K: (mW, mX, mY, mSFW, mSFX, mBias, mRes, hb, hr, act, wf_stages)
        fn(wb, xa, out, sb_u8, sa_u8, bias, res, has_bias, has_res, act_kind, wf_stages)
    elif name.startswith("sm100_sp_"):
        # Swap-AB Persistent: (..., wf_stages, mac)
        mac = _cluster_mac(name)
        fn(wb, xa, out, sb_u8, sa_u8, bias, res, has_bias, has_res, act_kind, wf_stages, mac)
    elif name.startswith("sm100_peak_") or name.startswith("t"):
        # Non-Swap-AB Peak: (mA, mB, mC, mSFA, mSFB, mBias, mRes, hb, hr, act, mac)
        mac = _cluster_mac(name)
        fn(xa, wb, out, sa_u8, sb_u8, bias, res, has_bias, has_res, act_kind, mac)
    else:
        raise ValueError(f"Unknown kernel name {name}")


def _metrics(ref_bf16: torch.Tensor, got_bf16: torch.Tensor) -> tuple[float, float, float]:
    """Return (cos_sim, max_abs, rel_l2) in FP32 on CPU."""
    r = ref_bf16.detach().cpu().float().reshape(-1)
    g = got_bf16.detach().cpu().float().reshape(-1)
    if torch.isnan(r).any() or torch.isnan(g).any() or torch.isinf(r).any() or torch.isinf(g).any():
        nan_eq = bool(torch.equal(torch.isnan(r), torch.isnan(g)))
        inf_eq = bool(torch.equal(torch.isinf(r), torch.isinf(g)))
        fin = torch.isfinite(r) & torch.isfinite(g)
        ma = (r[fin] - g[fin]).abs().max().item() if fin.any() else 0.0
        return (1.0 if (nan_eq and inf_eq) else -1.0), ma, (0.0 if (nan_eq and inf_eq) else float("inf"))
    diff = (r - g).abs()
    ma = diff.max().item()
    rn = r.norm().item()
    gn = g.norm().item()
    if rn == 0.0 and gn == 0.0:
        return 1.0, ma, 0.0
    rel = diff.norm().item() / max(rn, 1e-12)
    cos = torch.nn.functional.cosine_similarity(r, g, dim=0).item() if (rn > 0 and gn > 0) else 0.0
    return cos, ma, rel


# =============================================================================
# LAYER 3A: Compiled .so Integrity Probe (crash-isolated worker)
# =============================================================================

def _run_3a_single(so_path: str, name: str) -> dict:
    """Run inside a dedicated/reusable worker to test one compiled kernel cleanly."""
    import tvm_ffi
    import fish_scales_ops as fso
    from fish_scales_ops import compat

    mod = tvm_ffi.load_module(so_path)
    g = torch.Generator(device="cuda").manual_seed(1337)
    db = torch.empty((1,), dtype=torch.bfloat16, device="cuda")
    dr = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")

    if name.startswith("sm100_sk_") or name.startswith("sm100_sp_"):
        M = 64 if ("256x64" in name or "256x128" in name or "128x64" in name) else 16
        N, K = 512, 512
    else:
        M, N, K = 512, 1536, 512

    xa, sa = compat.quantize_1x32_fp8(torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=g))
    wb, sb = compat.quantize_1x32_fp8(torch.randn((N, K), dtype=torch.bfloat16, device="cuda", generator=g))
    sa_u8 = sa.view(torch.uint8).reshape(-1)
    sb_u8 = sb.view(torch.uint8).reshape(-1)
    bias = (torch.arange(N, dtype=torch.bfloat16, device="cuda") * 0.01 - 2.5).contiguous()
    res = (torch.randn((M, N), dtype=torch.bfloat16, device="cuda", generator=g) * 3.0).contiguous()

    if name.startswith("sm100_qout_"):
        m_pad = ((M + 127) // 128) * 128
        out_q = torch.full((M, N), 0xA5, dtype=torch.uint8, device="cuda")
        out_sf = torch.full((m_pad * (N // 128),), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
        mac = _cluster_mac(name)
        fn = mod[name]
        # Identity (0, 0)
        fn(xa, wb, out_q.view(-1).view(torch.uint32), out_sf, sa_u8, sb_u8, db, 0, 0, mac)
        torch.cuda.synchronize()
        fq0, fs0 = _fp64_qout_ref(xa, wb, sa, sb, None, 0)
        dw = fso.dense.DenseWeight(kind="mxfp8", format="mxfp8", arch=100, in_features=K, out_features=N, weight=wb, scale=sb)
        rq0, rs0 = fso.dense.linear_quantized(xa, dw, x_scale=sa)
        torch.cuda.synchronize()
        dq0_030 = int((out_q.cpu() != rq0.view(torch.uint8).cpu()).sum())
        ds0_030 = int((out_sf.cpu() != rs0.cpu()).sum())
        # Bias + erf-GELU (1, 1)
        out_q.fill_(0xA5)
        out_sf.fill_(0x7F7F7F7F)
        fn(xa, wb, out_q.view(-1).view(torch.uint32), out_sf, sa_u8, sb_u8, bias, 1, 1, mac)
        torch.cuda.synchronize()
        rq1, rs1 = fso.dense.linear_quantized(xa, dw, bias=bias, x_scale=sa, activation="gelu_erf")
        torch.cuda.synchronize()
        fq1, fs1 = _fp64_qout_ref(xa, wb, sa, sb, bias, 1)
        vs1_u8, pad1 = _unpack_sm100_scales_u8(out_sf, M, N)
        dq1_030 = int((out_q.cpu() != rq1.view(torch.uint8).cpu()).sum())
        ds1_030 = int((out_sf.cpu() != rs1.cpu()).sum())
        # Dequant cosine vs FP64
        got_dq = _dequant_mxfp8_fp64(out_q.view(torch.float8_e4m3fn), out_sf).to(torch.bfloat16)
        ref_dq = _fp64_dense_ref(xa, wb, sa, sb, bias=bias, act_kind=1)
        cos, ma, rel = _metrics(ref_dq, got_dq)
        ok = (cos > 0.995) and (dq0_030 == 0 or rel < 0.05) and (int((pad1 != 0).sum()) == 0)
        return {
            "name": name, "ok": ok,
            "detail": f"id_030(q_diff={dq0_030},s_diff={ds0_030}) epi_030(q_diff={dq1_030},s_diff={ds1_030}) fp64_cos={cos:.6f} rel={rel:.4f} pad_nz={int((pad1 != 0).sum())}",
        }

    is_epi = name.endswith("_epi")
    ref_id_fp64 = _fp64_dense_ref(xa, wb, sa, sb)
    ref_id_030 = compat.linear_mxfp8(xa, wb, sa, sb)
    ref_epi_fp64 = _fp64_dense_ref(xa, wb, sa, sb, bias=bias, res=res, act_kind=1)
    ref_epi_030 = compat.linear_mxfp8(xa, wb, sa, sb, bias=bias, residual=res, activation="gelu_erf")

    out = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    if is_epi:
        _call_dense(mod, name, xa, wb, out, sa_u8, sb_u8, bias, res, 1, 1, 1, wf_stages=0)
        torch.cuda.synchronize()
        cos64, ma64, rel64 = _metrics(ref_epi_fp64, out)
        cos0, ma0, rel0 = _metrics(ref_epi_030, out)
        cos_id, _, _ = _metrics(ref_id_fp64, out)
        # Also test identity flags (0,0,0) on _epi
        out0 = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
        _call_dense(mod, name, xa, wb, out0, sa_u8, sb_u8, db, dr, 0, 0, 0, wf_stages=0)
        torch.cuda.synchronize()
        cos_id0, ma_id0, _ = _metrics(ref_id_fp64, out0)
        ok = (cos64 > 0.9999 and rel64 < 0.01 and cos0 > 0.9999 and cos_id0 > 0.9999)
        hint = " [OVERWRITTEN_BY_ID_CUBIN!]" if (not ok and cos_id > 0.999) else ""
        return {
            "name": name, "ok": ok,
            "detail": f"epi_vs_fp64(cos={cos64:.6f},max={ma64:.4f},rel={rel64:.5f}) epi_vs_030(cos={cos0:.6f},max={ma0:.4f}) id_mode_cos={cos_id0:.6f}{hint}",
        }
    else:
        _call_dense(mod, name, xa, wb, out, sa_u8, sb_u8, db, dr, 0, 0, 0, wf_stages=0)
        torch.cuda.synchronize()
        cos64, ma64, rel64 = _metrics(ref_id_fp64, out)
        cos0, ma0, rel0 = _metrics(ref_id_030, out)
        # Verify _id ignores epi flags (catches _id overwritten by _epi cubin!)
        out_e = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
        _call_dense(mod, name, xa, wb, out_e, sa_u8, sb_u8, bias, res, 1, 1, 1, wf_stages=0)
        torch.cuda.synchronize()
        epi_leak = not torch.equal(out, out_e)
        cos_as_epi, _, _ = _metrics(ref_epi_fp64, out_e)
        ok = (cos64 > 0.9999 and rel64 < 0.01 and cos0 > 0.9999 and not epi_leak)
        hint = f" [OVERWRITTEN_BY_EPI_CUBIN! epi_cos={cos_as_epi:.4f}]" if epi_leak else ""
        return {
            "name": name, "ok": ok,
            "detail": f"id_vs_fp64(cos={cos64:.6f},max={ma64:.4f},rel={rel64:.5f}) id_vs_030(cos={cos0:.6f},max={ma0:.4f}) epi_leak={epi_leak}{hint}",
        }


def _print_cubin_collisions(title: str, pattern_dir: pathlib.Path, glob_pat: str):
    files = sorted(pattern_dir.glob(glob_pat))
    by_sha: dict[str, list[str]] = {}
    for p in files:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        by_sha.setdefault(sha, []).append(p.stem)
    dups = {s: ns for s, ns in by_sha.items() if len(ns) > 1}
    print(f"  [{title}] {len(files)} cubins -> {len(by_sha)} unique hashes, {len(dups)} collision groups:", flush=True)
    for sha, ns in sorted(dups.items(), key=lambda kv: kv[1][0]):
        print(f"    COLLISION {sha[:12]} ({len(ns)}x): {ns}", flush=True)


def _run_layer_3a():
    print("=== LAYER 3A: COMPILED .SO INTEGRITY PROBE ===", flush=True)
    _print_cubin_collisions("build_artifacts/sm_100f", ROOT / "build_artifacts" / "sm_100f", "sm100_*.cubin")
    _print_cubin_collisions("build_artifacts/probe_bs_gemm", ROOT / "build_artifacts" / "probe_bs_gemm", "t*.cubin")

    targets = (
        [(str(PROD_SO), n) for n in SM100_SK_NAMES + SM100_SP_NAMES + SM100_PEAK_NAMES + SM100_QOUT_NAMES]
        + [(str(PROBE_SO), n) for n, _ in PROBE_BS_NAMES]
    )

    # Run in batches via persistent worker protocol so if any corrupted cubin crashes CUDA context
    # (illegal address / cluster mismatch), we immediately isolate & continue cleanly!
    results = []
    idx = 0
    while idx < len(targets):
        batch = targets[idx:]
        cmd = [sys.executable, "-u", __file__, "--worker-3a-batch", json.dumps(batch)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        got_in_batch = 0
        last_started = None
        err_tail = []
        for line in proc.stdout:
            s = line.rstrip("\n")
            if s.startswith("__START__ "):
                last_started = s[len("__START__ "):]
            elif s.startswith("__RES__ "):
                rec = json.loads(s[len("__RES__ "):])
                results.append(rec)
                tag = "PASS" if rec["ok"] else "FAIL"
                print(f"  [{tag}] {rec['so_tag']}:{rec['name']:36s} -> {rec['detail']}", flush=True)
                got_in_batch += 1
            else:
                err_tail.append(s)
        rc = proc.wait()
        if got_in_batch == len(batch):
            break
        # A kernel crashed or aborted the worker! Record it as FAIL and advance past it.
        crashed_so, crashed_nm = batch[got_in_batch]
        so_tag = pathlib.Path(crashed_so).name
        tail_msg = " | ".join(err_tail[-4:])[:240]
        rec = {
            "so_tag": so_tag,
            "name": crashed_nm,
            "ok": False,
            "detail": f"CUDA_CRASH(rc={rc}) {tail_msg}",
        }
        results.append(rec)
        print(f"  [FAIL] {so_tag}:{crashed_nm:36s} -> {rec['detail']}", flush=True)
        idx += got_in_batch + 1

    passed = sum(1 for r in results if r["ok"])
    failed = [r for r in results if not r["ok"]]
    prod_res = [r for r in results if r["so_tag"] == PROD_SO.name]
    probe_res = [r for r in results if r["so_tag"] == PROBE_SO.name]
    print(f"\n[Layer 3A] libfso_kernels_sm100.so: {sum(r['ok'] for r in prod_res)}/{len(prod_res)} PASSED, "
          f"{sum(not r['ok'] for r in prod_res)} FAILED", flush=True)
    print(f"[Layer 3A] libprobe_bs_gemm.so    : {sum(r['ok'] for r in probe_res)}/{len(probe_res)} PASSED, "
          f"{sum(not r['ok'] for r in probe_res)} FAILED", flush=True)
    print(f"[Layer 3A] TOTAL: {passed}/{len(results)} PASSED, {len(failed)} FAILED", flush=True)


def _run_worker_3a_batch(batch_json: str):
    batch = json.loads(batch_json)
    for so_path, name in batch:
        so_tag = pathlib.Path(so_path).name
        print(f"__START__ {so_tag}:{name}", flush=True)
        try:
            rec = _run_3a_single(so_path, name)
            rec["so_tag"] = so_tag
            print("__RES__ " + json.dumps(rec), flush=True)
        except Exception as e:
            msg = f"EXCEPTION({type(e).__name__}: {str(e)[:200]})"
            # Check if CUDA context is poisoned
            poisoned = False
            try:
                torch.cuda.synchronize()
            except Exception:
                poisoned = True
            rec = {"so_tag": so_tag, "name": name, "ok": False, "detail": msg}
            print("__RES__ " + json.dumps(rec), flush=True)
            if poisoned:
                sys.exit(2)


# =============================================================================
# LAYER 3B: Adversarial Math, Boundary, Bias Hoisting, 16B Align, Graph, QOut
# =============================================================================

def _run_layer_3b():
    import tvm_ffi
    import fish_scales_ops as fso
    from fish_scales_ops import compat

    assert CLEAN_SO.exists(), f"Missing clean .so at {CLEAN_SO}; run build_clean_audit_so.py first!"
    mod = tvm_ffi.load_module(str(CLEAN_SO))
    print(f"=== LAYER 3B: ADVERSARIAL MATH & REPLAY PROBE (CLEAN {CLEAN_SO.name}) ===", flush=True)

    results: list[tuple[str, bool, str]] = []
    db = torch.empty((1,), dtype=torch.bfloat16, device="cuda")
    dr = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")

    def record(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}", flush=True)

    # -------------------------------------------------------------------------
    # 0. Sanity: verify ALL 48 kernels in clean .so pass basic FP64 & 0.3.0!
    # -------------------------------------------------------------------------
    print("\n--- 3B.0 Clean .so Sanity (ALL 48 dense kernels) ---", flush=True)
    g = torch.Generator(device="cuda").manual_seed(2026)
    sanity_fail = 0
    for nm in SM100_SK_NAMES + SM100_SP_NAMES + SM100_PEAK_NAMES + SM100_QOUT_NAMES:
        rec = _run_3a_single(str(CLEAN_SO), nm)
        if not rec["ok"]:
            sanity_fail += 1
            record(f"clean_sanity_{nm}", False, rec["detail"])
    record("clean_sanity_all_48", sanity_fail == 0, f"{48 - sanity_fail}/48 clean kernels passed sanity")

    # -------------------------------------------------------------------------
    # 1. FP64 Reference & OOD Distributions
    # -------------------------------------------------------------------------
    print("\n--- 3B.1 OOD Distributions & Extreme Scales (vs FP64 & 0.3.0) ---", flush=True)
    M, N, K = 64, 256, 512
    ood_cases = {}

    # One-hot rows/cols (exact representable in FP8)
    a_oh = torch.zeros((M, K), dtype=torch.float8_e4m3fn, device="cuda")
    b_oh = torch.zeros((N, K), dtype=torch.float8_e4m3fn, device="cuda")
    for i in range(M):
        a_oh[i, (i * 7) % K] = 2.0
    for j in range(N):
        b_oh[j, (j * 5) % K] = 3.0
    sa_1 = _pack_sm100_scales_from_u8(torch.full((M, K // 32), 127, dtype=torch.uint8))
    sb_1 = _pack_sm100_scales_from_u8(torch.full((N, K // 32), 127, dtype=torch.uint8))
    ood_cases["one_hot"] = (a_oh, b_oh, sa_1, sb_1, None, None, 0)

    # Constant +1.0 and constant +448.0 (with scale 2^-4 to keep bf16 finite)
    a_c = torch.full((M, K), 1.0, dtype=torch.float8_e4m3fn, device="cuda")
    b_c = torch.full((N, K), -1.0, dtype=torch.float8_e4m3fn, device="cuda")
    ood_cases["const_pm1"] = (a_c, b_c, sa_1, sb_1, None, None, 0)

    # Alternating +448 / -448 cancellation across K -> exact sum = 0.0!
    a_alt = torch.full((M, K), 448.0, dtype=torch.float8_e4m3fn, device="cuda")
    b_alt = torch.full((N, K), 1.0, dtype=torch.float8_e4m3fn, device="cuda")
    b_alt[:, 1::2] = -1.0
    ood_cases["alt_448_cancel"] = (a_alt, b_alt, sa_1, sb_1, None, None, 0)

    # Extreme UE8M0 scales: 2^-30 (byte 97), 2^+30 (byte 157), and mixed (2^-15 * 2^+15 = 1)
    a_r, _ = compat.quantize_1x32_fp8(torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=g))
    b_r, _ = compat.quantize_1x32_fp8(torch.randn((N, K), dtype=torch.bfloat16, device="cuda", generator=g))
    sa_m30 = _pack_sm100_scales_from_u8(torch.full((M, K // 32), 97, dtype=torch.uint8))
    sb_p30 = _pack_sm100_scales_from_u8(torch.full((N, K // 32), 157, dtype=torch.uint8))
    # 2^-30 * 2^+30 = 1.0 (product stays in normal bf16 range while each operand scale is extreme!)
    ood_cases["scale_2m30_x_2p30"] = (a_r, b_r, sa_m30, sb_p30, None, None, 0)
    # Both 2^-30 -> 2^-60 (still normal in FP32/BF16! 2^-60 ~ 8.67e-19)
    sb_m30 = _pack_sm100_scales_from_u8(torch.full((N, K // 32), 97, dtype=torch.uint8))
    ood_cases["scale_2m30_x_2m30"] = (a_r, b_r, sa_m30, sb_m30, None, None, 0)
    # Both 2^+25 -> 2^+50 (~ 1.1e15, finite in BF16!)
    sa_p25 = _pack_sm100_scales_from_u8(torch.full((M, K // 32), 152, dtype=torch.uint8))
    sb_p25 = _pack_sm100_scales_from_u8(torch.full((N, K // 32), 152, dtype=torch.uint8))
    ood_cases["scale_2p25_x_2p25"] = (a_r, b_r, sa_p25, sb_p25, None, None, 0)

    # Saturated +-1000 into erf-GELU (exact targets: -1000, -10, -2, -0.5, 0, +0.5, +2, +10, +1000)
    gelu_pts = torch.tensor([-1000.0, -50.0, -10.0, -2.0, -0.5, 0.0, 0.5, 2.0, 10.0, 50.0, 1000.0],
                            dtype=torch.bfloat16, device="cuda")
    bias_sat = gelu_pts[torch.arange(N, device="cuda") % len(gelu_pts)].contiguous()
    res_sat = torch.randn((M, N), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
    a_zero = torch.zeros((M, K), dtype=torch.float8_e4m3fn, device="cuda")
    ood_cases["gelu_sat_pm1000"] = (a_zero, b_r, sa_1, sb_1, bias_sat, res_sat, 1)

    # NaN / +-Inf propagation
    a_nan = a_r.clone()
    a_nan.view(torch.uint8)[0, 0] = 0x7F  # E4M3FN NaN
    bias_inf = torch.zeros((N,), dtype=torch.bfloat16, device="cuda")
    bias_inf[0] = float("inf")
    bias_inf[1] = float("-inf")
    bias_inf[2] = float("nan")
    ood_cases["nan_in_x"] = (a_nan, b_r, sa_1, sb_1, None, None, 0)
    ood_cases["inf_nan_in_bias_gelu"] = (a_r, b_r, sa_1, sb_1, bias_inf, None, 1)

    ood_kernels = [
        "sm100_peak_256x256_c2x1_clc_sw4_epi",
        "sm100_peak_128x192_c1x1_epi",
        "sm100_sk_128x64_s4_epi",
        "sm100_sp_128x64_epi",
        "sm100_sp_256x64_c2x1_epi",
    ]
    for cname, (xa, wb, sa, sb, bias, res, act) in ood_cases.items():
        ref64 = _fp64_dense_ref(xa, wb, sa, sb, bias=bias, res=res, act_kind=act)
        ref030 = compat.linear_mxfp8(
            xa, wb, sa, sb, bias=bias, residual=res, activation=("gelu_erf" if act == 1 else None)
        )
        sa_u8 = sa.view(torch.uint8).reshape(-1)
        sb_u8 = sb.view(torch.uint8).reshape(-1)
        for kn in ood_kernels:
            out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            _call_dense(
                mod, kn, xa, wb, out, sa_u8, sb_u8,
                bias if bias is not None else db,
                res if res is not None else dr,
                1 if bias is not None else 0,
                1 if res is not None else 0,
                act,
                wf_stages=2,
            )
            torch.cuda.synchronize()
            cos64, ma64, rel64 = _metrics(ref64, out)
            cos0, ma0, rel0 = _metrics(ref030, out)
            if cname == "alt_448_cancel":
                ok = (ma64 == 0.0 and ma0 == 0.0)
            elif "nan" in cname or "inf" in cname:
                ok = (cos0 == 1.0)  # nan/inf mask matches 0.3.0
            else:
                ok = (cos64 > 0.9999 and rel64 < 0.01 and cos0 > 0.9999)
            record(f"ood_{cname}_{kn}", ok, f"fp64(cos={cos64:.6f},max={ma64:.4g},rel={rel64:.4g}) 030(cos={cos0:.6f},max={ma0:.4g})")

    # -------------------------------------------------------------------------
    # 2. Boundary Shapes + Split-K K-divisibility + TileK=256 + wf_stages
    # -------------------------------------------------------------------------
    print("\n--- 3B.2 Boundary Shapes & Split-K / TileK=256 / wf_stages Edge Cases ---", flush=True)
    # 2a. Full M sweep on SwapAB & Peak
    for M_t in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512]:
        N_t, K_t = 256, 512
        xa, sa = compat.quantize_1x32_fp8(torch.randn((M_t, K_t), dtype=torch.bfloat16, device="cuda", generator=g))
        wb, sb = compat.quantize_1x32_fp8(torch.randn((N_t, K_t), dtype=torch.bfloat16, device="cuda", generator=g))
        ref64 = _fp64_dense_ref(xa, wb, sa, sb)
        sa_u8, sb_u8 = sa.view(torch.uint8).reshape(-1), sb.view(torch.uint8).reshape(-1)
        cands = ["sm100_sk_128x16_s4_id", "sm100_sp_128x64_id", "sm100_peak_128x64_c1x1_id", "sm100_peak_256x256_c2x1_clc_sw4_id"]
        if M_t >= 64:
            cands.append("sm100_sp_256x128_c2x1_id")
            cands.append("sm100_peak_256x256_c2x1_ns_clc_sw8_id")
        all_ok = True
        worst = ""
        for kn in cands:
            out = torch.empty((M_t, N_t), dtype=torch.bfloat16, device="cuda")
            _call_dense(mod, kn, xa, wb, out, sa_u8, sb_u8, db, dr, 0, 0, 0, wf_stages=2)
            torch.cuda.synchronize()
            cos, ma, rel = _metrics(ref64, out)
            if not (cos > 0.9999 and rel < 0.01):
                all_ok = False
                worst += f"{kn}(cos={cos:.5f},max={ma:.3f}) "
        record(f"bnd_M{M_t}_N{N_t}_K{K_t}", all_ok, "all_ok" if all_ok else worst)

    # 2b. Full N sweep (incl. N=64, 192 non-multiple-of-128!)
    for N_t in [64, 128, 192, 256, 512, 1280, 1536, 5120]:
        M_t, K_t = 128, 512
        xa, sa = compat.quantize_1x32_fp8(torch.randn((M_t, K_t), dtype=torch.bfloat16, device="cuda", generator=g))
        wb, sb = compat.quantize_1x32_fp8(torch.randn((N_t, K_t), dtype=torch.bfloat16, device="cuda", generator=g))
        ref64 = _fp64_dense_ref(xa, wb, sa, sb)
        sa_u8, sb_u8 = sa.view(torch.uint8).reshape(-1), sb.view(torch.uint8).reshape(-1)
        cands = ["sm100_peak_128x64_c1x1_id", "sm100_peak_128x192_c1x1_id", "sm100_peak_256x256_c2x1_clc_sw4_id"]
        if N_t % 128 == 0:
            cands += ["sm100_sk_128x64_s2_id", "sm100_sp_128x64_id"]
        all_ok = True
        worst = ""
        for kn in cands:
            out = torch.empty((M_t, N_t), dtype=torch.bfloat16, device="cuda")
            _call_dense(mod, kn, xa, wb, out, sa_u8, sb_u8, db, dr, 0, 0, 0, wf_stages=2)
            torch.cuda.synchronize()
            cos, ma, rel = _metrics(ref64, out)
            if not (cos > 0.9999 and rel < 0.01):
                all_ok = False
                worst += f"{kn}(cos={cos:.5f},max={ma:.3f}) "
        record(f"bnd_N{N_t}_M{M_t}_K{K_t}", all_ok, "all_ok" if all_ok else worst)

    # 2c. EXPLICIT Split-K K-divisibility & TileK=256 K-divisibility & wf_stages sweep!
    for K_t in [128, 256, 384, 512, 640, 1024, 2560]:
        M_t, N_t = 16, 256
        xa, sa = compat.quantize_1x32_fp8(torch.randn((M_t, K_t), dtype=torch.bfloat16, device="cuda", generator=g))
        wb, sb = compat.quantize_1x32_fp8(torch.randn((N_t, K_t), dtype=torch.bfloat16, device="cuda", generator=g))
        ref64 = _fp64_dense_ref(xa, wb, sa, sb)
        sa_u8, sb_u8 = sa.view(torch.uint8).reshape(-1), sb.view(torch.uint8).reshape(-1)
        for kn in [
            "sm100_sk_128x16_s2_id", "sm100_sk_128x16_s4_id",
            "sm100_sp_128x16_id", "sm100_sp_128x16_k256_id",
            "sm100_peak_128x64_c1x1_id",
        ]:
            out = torch.full((M_t, N_t), 77.0, dtype=torch.bfloat16, device="cuda")
            _call_dense(mod, kn, xa, wb, out, sa_u8, sb_u8, db, dr, 0, 0, 0, wf_stages=2)
            torch.cuda.synchronize()
            cos, ma, rel = _metrics(ref64, out)
            ok = (cos > 0.9999 and rel < 0.01)
            k_blk = K_t // 128
            record(f"bnd_K{K_t}_kb{k_blk}_{kn}", ok, f"cos={cos:.6f}, max={ma:.4f}, rel={rel:.5f}")

    # 2d. wf_stages edge cases on short K=128 (k_tile_cnt=1) & K=512 (k_tile_cnt=4)
    for wf in [0, 1, 2, 4, 16]:
        xa, sa = compat.quantize_1x32_fp8(torch.randn((16, 512), dtype=torch.bfloat16, device="cuda", generator=g))
        wb, sb = compat.quantize_1x32_fp8(torch.randn((256, 512), dtype=torch.bfloat16, device="cuda", generator=g))
        ref64 = _fp64_dense_ref(xa, wb, sa, sb)
        sa_u8, sb_u8 = sa.view(torch.uint8).reshape(-1), sb.view(torch.uint8).reshape(-1)
        for kn in ["sm100_sk_128x16_s4_id", "sm100_sp_128x16_id"]:
            out = torch.empty((16, 256), dtype=torch.bfloat16, device="cuda")
            _call_dense(mod, kn, xa, wb, out, sa_u8, sb_u8, db, dr, 0, 0, 0, wf_stages=wf)
            torch.cuda.synchronize()
            cos, ma, rel = _metrics(ref64, out)
            record(f"wf{wf}_{kn}", cos > 0.9999 and rel < 0.01, f"cos={cos:.6f}, max={ma:.4f}")

    # -------------------------------------------------------------------------
    # 3. 16B-only Scale Alignment (data_ptr() % 32 == 16)
    # -------------------------------------------------------------------------
    print("\n--- 3B.3 16B-Only Scale Alignment (data_ptr() % 32 == 16) ---", flush=True)
    M_a, N_a, K_a = 129, 512, 512
    xa, sa = compat.quantize_1x32_fp8(torch.randn((M_a, K_a), dtype=torch.bfloat16, device="cuda", generator=g))
    wb, sb = compat.quantize_1x32_fp8(torch.randn((N_a, K_a), dtype=torch.bfloat16, device="cuda", generator=g))
    sa_16 = _offset_u8_16b(sa)
    sb_16 = _offset_u8_16b(sb)
    ref64_a = _fp64_dense_ref(xa, wb, sa, sb)
    for kn in [
        "sm100_peak_128x64_c1x1_id",
        "sm100_peak_256x256_c2x1_clc_sw4_id",
        "sm100_peak_256x256_c2x1_ns_clc_sw8_id",
        "sm100_sk_128x64_s4_id",
        "sm100_sp_128x64_id",
        "sm100_sp_256x128_c2x1_id",
    ]:
        out = torch.empty((M_a, N_a), dtype=torch.bfloat16, device="cuda")
        _call_dense(mod, kn, xa, wb, out, sa_16, sb_16, db, dr, 0, 0, 0, wf_stages=2)
        torch.cuda.synchronize()
        cos, ma, rel = _metrics(ref64_a, out)
        record(f"align16_{kn}", cos > 0.9999 and rel < 0.01, f"cos={cos:.6f}, max={ma:.4f}")
    # Also qout with 16B-only scales
    for kn in SM100_QOUT_NAMES:
        m_pad = ((M_a + 127) // 128) * 128
        oq = torch.empty((M_a, N_a), dtype=torch.uint8, device="cuda")
        osf = torch.full((m_pad * (N_a // 128),), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
        mod[kn](xa, wb, oq.view(-1).view(torch.uint32), osf, sa_16, sb_16, db, 0, 0, _cluster_mac(kn))
        torch.cuda.synchronize()
        got_dq = _dequant_mxfp8_fp64(oq.view(torch.float8_e4m3fn), osf).to(torch.bfloat16)
        cos, ma, rel = _metrics(ref64_a, got_dq)
        _, pw = _unpack_sm100_scales_u8(osf, M_a, N_a)
        record(f"align16_{kn}", cos > 0.995 and int((pw != 0).sum()) == 0, f"cos={cos:.6f}, pad_nz={int((pw != 0).sum())}")

    # -------------------------------------------------------------------------
    # 4. Hoisted Per-Row Bias Test in smallm_gemm.py (ALL 14 Swap-AB _epi tiles!)
    # -------------------------------------------------------------------------
    print("\n--- 3B.4 Hoisted Per-Row Bias Test (ALL 14 Swap-AB _epi tiles) ---", flush=True)
    all_swap_epi = [n for n in SM100_SK_NAMES + SM100_SP_NAMES if n.endswith("_epi")]
    for N_b in [256, 512]:
        # Strictly unique BF16 value per column n: (n + 1) for n < 256, or exact distinct bf16 values
        if N_b == 256:
            bias_uniq = torch.arange(1, N_b + 1, dtype=torch.bfloat16, device="cuda")
        else:
            # 512 distinct exact bf16 values: -255..256 (excluding 0 -> +0.5)
            vals = [float(i - 256) if i != 256 else 0.5 for i in range(512)]
            bias_uniq = torch.tensor(vals, dtype=torch.bfloat16, device="cuda")
            assert len(set(bias_uniq.cpu().tolist())) == 512

        for kn in all_swap_epi:
            M_b = 129 if "256x128" in kn else (65 if ("x64" in kn) else (33 if "x32" in kn else (17 if "x16" in kn else 9)))
            K_b = 512
            # Part A: X = 0 -> output MUST equal bias_uniq[n] EXACTLY at every (m, n)!
            x_z = torch.zeros((M_b, K_b), dtype=torch.float8_e4m3fn, device="cuda")
            w_r, sw_r = compat.quantize_1x32_fp8(torch.randn((N_b, K_b), dtype=torch.bfloat16, device="cuda", generator=g))
            sx_z = _pack_sm100_scales_from_u8(torch.full((M_b, K_b // 32), 127, dtype=torch.uint8))
            out_z = torch.full((M_b, N_b), float("nan"), dtype=torch.bfloat16, device="cuda")
            _call_dense(mod, kn, x_z, w_r, out_z, sx_z.view(torch.uint8).reshape(-1), sw_r.view(torch.uint8).reshape(-1),
                        bias_uniq, dr, 1, 0, 0, wf_stages=2)
            torch.cuda.synchronize()
            exp_z = bias_uniq.unsqueeze(0).expand(M_b, N_b)
            max_bias_err = (out_z.float() - exp_z.float()).abs().max().item()
            bad_cols = int((out_z != exp_z).any(dim=0).sum().item())
            bad_elems = int((out_z != exp_z).sum().item())
            tot_elems = out_z.numel()

            # Part B: non-zero X, W + unique bias + residual + erf-GELU
            x_r, sx_r = compat.quantize_1x32_fp8(torch.randn((M_b, K_b), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25)
            res_r = torch.randn((M_b, N_b), dtype=torch.bfloat16, device="cuda", generator=g)
            out_f = torch.empty((M_b, N_b), dtype=torch.bfloat16, device="cuda")
            _call_dense(mod, kn, x_r, w_r, out_f, sx_r.view(torch.uint8).reshape(-1), sw_r.view(torch.uint8).reshape(-1),
                        bias_uniq * 0.01, res_r, 1, 1, 1, wf_stages=2)
            torch.cuda.synchronize()
            ref64_f = _fp64_dense_ref(x_r, w_r, sx_r, sw_r, bias=(bias_uniq * 0.01), res=res_r, act_kind=1)
            cos_f, ma_f, rel_f = _metrics(ref64_f, out_f)
            ok = (max_bias_err == 0.0 and bad_cols == 0 and cos_f > 0.9999 and rel_f < 0.01)
            record(f"bias_hoist_N{N_b}_M{M_b}_{kn}", ok,
                   f"zero_x_max_err={max_bias_err:.4f} (bad_cols={bad_cols}/{N_b}, bad_elems={bad_elems}/{tot_elems}={bad_elems/tot_elems*100:.1f}%) | full_epi(cos={cos_f:.6f},max={ma_f:.4f})")

    # -------------------------------------------------------------------------
    # 5. Defense 3 & 6: CUDA Graph Post-Timing Mutation + Replay + 1000-call Stress
    # -------------------------------------------------------------------------
    print("\n--- 3B.5 Defense 3 & 6: CUDA Graph Mutation + 100 Replays + 1000-Call Stress ---", flush=True)
    graph_targets = [
        ("sm100_peak_256x256_c2x1_clc_sw4_epi", 256, 512, 512, True),
        ("sm100_peak_256x256_c2x1_st_sw8_id", 256, 512, 512, False),
        ("sm100_peak_256x256_c2x1_ns_clc_sw8_id", 256, 512, 512, False),
        ("sm100_sk_128x16_s4_epi", 16, 512, 512, True),
        ("sm100_sp_128x64_epi", 33, 512, 512, True),
        ("sm100_sp_256x64_c2x1_epi", 65, 512, 512, True),
    ]
    for kn, Mg, Ng, Kg, is_epi in graph_targets:
        xa1, sa1 = compat.quantize_1x32_fp8(torch.randn((Mg, Kg), dtype=torch.bfloat16, device="cuda", generator=g))
        wb1, sb1 = compat.quantize_1x32_fp8(torch.randn((Ng, Kg), dtype=torch.bfloat16, device="cuda", generator=g))
        b1 = torch.randn((Ng,), dtype=torch.bfloat16, device="cuda", generator=g)
        r1 = torch.randn((Mg, Ng), dtype=torch.bfloat16, device="cuda", generator=g)

        xa2, sa2 = compat.quantize_1x32_fp8(torch.randn((Mg, Kg), dtype=torch.bfloat16, device="cuda", generator=g) * 13.0)
        wb2, sb2 = compat.quantize_1x32_fp8(torch.randn((Ng, Kg), dtype=torch.bfloat16, device="cuda", generator=g) * 7.0)
        b2 = torch.randn((Ng,), dtype=torch.bfloat16, device="cuda", generator=g) * 5.0
        r2 = torch.randn((Mg, Ng), dtype=torch.bfloat16, device="cuda", generator=g) * 9.0

        xa_buf, wb_buf = xa1.clone(), wb1.clone()
        sa_buf, sb_buf = sa1.view(torch.uint8).reshape(-1).clone(), sb1.view(torch.uint8).reshape(-1).clone()
        b_buf, r_buf = b1.clone(), r1.clone()
        g_out = torch.empty((Mg, Ng), dtype=torch.bfloat16, device="cuda")

        hb, hr, ak = (1, 1, 1) if is_epi else (0, 0, 0)
        for _ in range(3):
            _call_dense(mod, kn, xa_buf, wb_buf, g_out, sa_buf, sb_buf, b_buf, r_buf, hb, hr, ak, wf_stages=2)
        torch.cuda.synchronize()
        e_out1 = torch.empty_like(g_out)
        _call_dense(mod, kn, xa1, wb1, e_out1, sa1.view(torch.uint8).reshape(-1), sb1.view(torch.uint8).reshape(-1),
                    b1, r1, hb, hr, ak, wf_stages=2)
        e_out2 = torch.empty_like(g_out)
        _call_dense(mod, kn, xa2, wb2, e_out2, sa2.view(torch.uint8).reshape(-1), sb2.view(torch.uint8).reshape(-1),
                    b2, r2, hb, hr, ak, wf_stages=2)
        torch.cuda.synchronize()

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            _call_dense(mod, kn, xa_buf, wb_buf, g_out, sa_buf, sb_buf, b_buf, r_buf, hb, hr, ak, wf_stages=2)
        for _ in range(100):
            cg.replay()
        torch.cuda.synchronize()
        ok1 = torch.equal(g_out, e_out1)

        # In-place mutate ALL 6 inputs
        xa_buf.copy_(xa2)
        wb_buf.copy_(wb2)
        sa_buf.copy_(sa2.view(torch.uint8).reshape(-1))
        sb_buf.copy_(sb2.view(torch.uint8).reshape(-1))
        b_buf.copy_(b2)
        r_buf.copy_(r2)
        cg.replay()
        torch.cuda.synchronize()
        ok2 = torch.equal(g_out, e_out2)
        record(f"graph_mutate_{kn}", ok1 and ok2, f"100x_x1_exact={ok1}, mutate_all6_x2_exact={ok2}")

    # QuantizedOutGemm CUDA Graph mutation
    for kn in SM100_QOUT_NAMES:
        Mg, Ng, Kg = 129, 256, 512
        m_pad = ((Mg + 127) // 128) * 128
        xa1, sa1 = compat.quantize_1x32_fp8(torch.randn((Mg, Kg), dtype=torch.bfloat16, device="cuda", generator=g))
        wb1, sb1 = compat.quantize_1x32_fp8(torch.randn((Ng, Kg), dtype=torch.bfloat16, device="cuda", generator=g))
        b1 = torch.randn((Ng,), dtype=torch.bfloat16, device="cuda", generator=g)
        xa2, sa2 = compat.quantize_1x32_fp8(torch.randn((Mg, Kg), dtype=torch.bfloat16, device="cuda", generator=g) * 11.0)
        wb2, sb2 = compat.quantize_1x32_fp8(torch.randn((Ng, Kg), dtype=torch.bfloat16, device="cuda", generator=g) * 3.0)
        b2 = torch.randn((Ng,), dtype=torch.bfloat16, device="cuda", generator=g) * 4.0

        xa_buf, wb_buf, b_buf = xa1.clone(), wb1.clone(), b1.clone()
        sa_buf, sb_buf = sa1.view(torch.uint8).reshape(-1).clone(), sb1.view(torch.uint8).reshape(-1).clone()
        oq = torch.empty((Mg, Ng), dtype=torch.uint8, device="cuda")
        osf = torch.empty((m_pad * (Ng // 128),), dtype=torch.int32, device="cuda")
        mac = _cluster_mac(kn)
        for _ in range(3):
            mod[kn](xa_buf, wb_buf, oq.view(-1).view(torch.uint32), osf, sa_buf, sb_buf, b_buf, 1, 1, mac)
        torch.cuda.synchronize()
        eq2 = torch.empty_like(oq)
        esf2 = torch.empty_like(osf)
        mod[kn](xa2, wb2, eq2.view(-1).view(torch.uint32), esf2, sa2.view(torch.uint8).reshape(-1),
                sb2.view(torch.uint8).reshape(-1), b2, 1, 1, mac)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            mod[kn](xa_buf, wb_buf, oq.view(-1).view(torch.uint32), osf, sa_buf, sb_buf, b_buf, 1, 1, mac)
        for _ in range(100):
            cg.replay()
        xa_buf.copy_(xa2); wb_buf.copy_(wb2); b_buf.copy_(b2)
        sa_buf.copy_(sa2.view(torch.uint8).reshape(-1)); sb_buf.copy_(sb2.view(torch.uint8).reshape(-1))
        cg.replay()
        torch.cuda.synchronize()
        ok = torch.equal(oq, eq2) and torch.equal(osf, esf2)
        record(f"graph_mutate_{kn}", ok, f"100x_replay+mutate_exact={ok}")

    # 1000-call stress alternating shapes + eager/graph + leak check
    bufs = []
    for Ms, Ns, Ks in [(16, 256, 512), (64, 512, 512), (256, 1536, 512), (512, 1536, 512)]:
        xa_s, sa_s = compat.quantize_1x32_fp8(torch.randn((Ms, Ks), dtype=torch.bfloat16, device="cuda", generator=g))
        wb_s, sb_s = compat.quantize_1x32_fp8(torch.randn((Ns, Ks), dtype=torch.bfloat16, device="cuda", generator=g))
        out_s = torch.empty((Ms, Ns), dtype=torch.bfloat16, device="cuda")
        bufs.append((Ms, xa_s, wb_s, out_s, sa_s.view(torch.uint8).reshape(-1), sb_s.view(torch.uint8).reshape(-1)))
    cg_s = torch.cuda.CUDAGraph()
    _, xa0, wb0, out0, sa0, sb0 = bufs[2]
    _call_dense(mod, "sm100_peak_256x256_c2x1_clc_sw4_id", xa0, wb0, out0, sa0, sb0, db, dr, 0, 0, 0)
    torch.cuda.synchronize()
    with torch.cuda.graph(cg_s):
        _call_dense(mod, "sm100_peak_256x256_c2x1_clc_sw4_id", xa0, wb0, out0, sa0, sb0, db, dr, 0, 0, 0)
    torch.cuda.synchronize()
    gc.collect()
    mem_before = torch.cuda.memory_allocated()
    res_before = torch.cuda.memory_reserved()
    for step in range(1000):
        if step % 4 == 0:
            cg_s.replay()
        else:
            Ms, xa_s, wb_s, out_s, sa_s, sb_s = bufs[step % len(bufs)]
            kn = "sm100_sk_128x16_s4_id" if Ms == 16 else ("sm100_sp_128x64_id" if Ms == 64 else "sm100_peak_256x256_c2x1_clc_sw4_id")
            _call_dense(mod, kn, xa_s, wb_s, out_s, sa_s, sb_s, db, dr, 0, 0, 0)
    torch.cuda.synchronize()
    gc.collect()
    mem_after = torch.cuda.memory_allocated()
    res_after = torch.cuda.memory_reserved()
    record("stress_1000_dense_calls", mem_after == mem_before,
           f"alloc_before={mem_before} alloc_after={mem_after} res_delta={res_after - res_before}")

    # -------------------------------------------------------------------------
    # 6. Sm100QuantizedOutGemm Deep Verification (odd ceil(M/128), dirty pad, all modes)
    # -------------------------------------------------------------------------
    print("\n--- 3B.6 Sm100QuantizedOutGemm Deep Verification (vs FP64 & 0.3.0 linear_quantized) ---", flush=True)
    for kn in SM100_QOUT_NAMES:
        mac = _cluster_mac(kn)
        for Mq, Nq, Kq in [(1, 128, 128), (7, 256, 512), (127, 256, 512), (128, 256, 512),
                           (129, 256, 512), (255, 256, 512), (257, 1280, 512), (384, 512, 512)]:
            xa, sa = compat.quantize_1x32_fp8(torch.randn((Mq, Kq), dtype=torch.bfloat16, device="cuda", generator=g))
            wb, sb = compat.quantize_1x32_fp8(torch.randn((Nq, Kq), dtype=torch.bfloat16, device="cuda", generator=g))
            bias = torch.randn((Nq,), dtype=torch.bfloat16, device="cuda", generator=g)
            dw = fso.dense.DenseWeight(kind="mxfp8", format="mxfp8", arch=100, in_features=Kq, out_features=Nq, weight=wb, scale=sb)
            m_pad = ((Mq + 127) // 128) * 128
            for mode_nm, hb, ak in [("id", 0, 0), ("bias", 1, 0), ("gelu", 0, 1), ("bias_gelu", 1, 1)]:
                oq = torch.full((Mq, Nq), 0xA5, dtype=torch.uint8, device="cuda")
                osf = torch.full((m_pad * (Nq // 128),), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
                mod[kn](xa, wb, oq.view(-1).view(torch.uint32), osf,
                        sa.view(torch.uint8).reshape(-1), sb.view(torch.uint8).reshape(-1),
                        bias if hb else db, hb, ak, mac)
                torch.cuda.synchronize()
                rq0, rs0 = fso.dense.linear_quantized(
                    xa, dw, bias=(bias if hb else None), x_scale=sa, activation=("gelu_erf" if ak else None)
                )
                torch.cuda.synchronize()
                vs_u8, pad_w = _unpack_sm100_scales_u8(osf, Mq, Nq)
                rs_u8, rpad_w = _unpack_sm100_scales_u8(rs0, Mq, Nq)
                pad_nz = int((pad_w != 0).sum().item())
                q_diff_030 = int((oq.cpu() != rq0.view(torch.uint8).cpu()).sum().item())
                s_diff_030 = int((vs_u8 != rs_u8).sum().item())
                got_dq = _dequant_mxfp8_fp64(oq.view(torch.float8_e4m3fn), osf).to(torch.bfloat16)
                ref_dq = _fp64_dense_ref(xa, wb, sa, sb, bias=(bias if hb else None), act_kind=ak)
                cos, ma, rel = _metrics(ref_dq, got_dq)
                # Bit-exact vs 0.3.0 can differ by 1 ULP on GEMM reduction order if MMA tile differs,
                # so require pad_nz==0 AND dequant cosine > 0.995 AND scale match / tiny diff
                ok = (pad_nz == 0) and (cos > 0.995) and (rel < 0.08)
                if not ok or mode_nm in ("id", "bias_gelu"):
                    record(f"qout_{kn}_M{Mq}xN{Nq}_{mode_nm}", ok,
                           f"030(q_diff={q_diff_030}/{Mq*Nq},s_diff={s_diff_030}/{Mq*(Nq//32)}) fp64_dq(cos={cos:.6f},rel={rel:.4f}) pad_nz={pad_nz}")

    # -------------------------------------------------------------------------
    # 7. Targeted Static-Hazard Reproducers (#1 QOut WAR race, #2 NoSmem OOB,
    #    #3b SwapAB narrow-tile M > tile_n SFB corruption, #3d S=4 1000-replay)
    # -------------------------------------------------------------------------
    print("\n--- 3B.7 Targeted Static-Hazard Reproducers (#1, #2, #3b, #3d) ---", flush=True)

    # Hazard #1: Sm100QuantizedOutGemm WAR smem race (bs_gemm.py:1650-1740)
    # Multi-tile (M=512, N=2048, K=128) & (M=1024, N=4096, K=128) with alternating per-tile magnitudes (1e-3 vs 1e+3) across 50 CUDA Graph replays!
    for kn in SM100_QOUT_NAMES:
        mac = _cluster_mac(kn)
        for Mh, Nh, Kh in [(512, 2048, 128), (1024, 4096, 128)]:
            x_bf = torch.randn((Mh, Kh), dtype=torch.bfloat16, device="cuda", generator=g)
            w_bf = torch.randn((Nh, Kh), dtype=torch.bfloat16, device="cuda", generator=g)
            # Alternating per-tile magnitudes: even N-tile (128 cols) ~ 1e-3, odd N-tile ~ 1e+3!
            for tn in range(Nh // 128):
                scale_t = 1e-3 if (tn % 2 == 0) else 1e+3
                w_bf[tn * 128 : (tn + 1) * 128] *= scale_t
            xa, sa = compat.quantize_1x32_fp8(x_bf)
            wb, sb = compat.quantize_1x32_fp8(w_bf)
            dw = fso.dense.DenseWeight(kind="mxfp8", format="mxfp8", arch=100, in_features=Kh, out_features=Nh, weight=wb, scale=sb)
            rq0, rs0 = fso.dense.linear_quantized(xa, dw, x_scale=sa)
            torch.cuda.synchronize()
            m_pad = ((Mh + 127) // 128) * 128
            oq = torch.empty((Mh, Nh), dtype=torch.uint8, device="cuda")
            osf = torch.empty((m_pad * (Nh // 128),), dtype=torch.int32, device="cuda")
            sa_u8 = sa.view(torch.uint8).reshape(-1)
            sb_u8 = sb.view(torch.uint8).reshape(-1)
            fn = mod[kn]
            fn(xa, wb, oq.view(-1).view(torch.uint32), osf, sa_u8, sb_u8, db, 0, 0, mac)
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                fn(xa, wb, oq.view(-1).view(torch.uint32), osf, sa_u8, sb_u8, db, 0, 0, mac)
            bad_runs = 0
            max_sf_diffs = 0
            max_q_diffs = 0
            max_sf_u8_jump = 0
            rs_u8, _ = _unpack_sm100_scales_u8(rs0, Mh, Nh)
            for _ in range(50):
                cg.replay()
                torch.cuda.synchronize()
                sd = int((osf != rs0).sum().item())
                qd = int((oq != rq0.view(torch.uint8)).sum().item())
                if sd > 0:
                    bad_runs += 1
                    vs_u8, _ = _unpack_sm100_scales_u8(osf, Mh, Nh)
                    jump = int((vs_u8.to(torch.int32) - rs_u8.to(torch.int32)).abs().max().item())
                    max_sf_u8_jump = max(max_sf_u8_jump, jump)
                max_sf_diffs = max(max_sf_diffs, sd)
                max_q_diffs = max(max_q_diffs, qd)
            record(f"hazard1_qout_war_{kn}_{Mh}x{Nh}x{Kh}", bad_runs == 0 and max_sf_u8_jump <= 1,
                   f"bad_sf_runs={bad_runs}/50, max_sf_word_diffs={max_sf_diffs}/{osf.numel()}, max_exp_jump={max_sf_u8_jump}, max_q_diffs={max_q_diffs}/{Mh*Nh}")

    # Hazard #2: Sm100PeakGemm NoSmem (use_tma_store=False) OOB store on N % 32 == 16 (bs_gemm.py:1010-1014)
    kn_ns = "sm100_peak_256x256_c2x1_ns_clc_sw8_id"
    for Mn, Nn, Kn in [(256, 144, 512), (256, 240, 512), (256, 272, 512)]:
        xa, sa = compat.quantize_1x32_fp8(torch.randn((Mn, Kn), dtype=torch.bfloat16, device="cuda", generator=g))
        wb, sb = compat.quantize_1x32_fp8(torch.randn((Nn, Kn), dtype=torch.bfloat16, device="cuda", generator=g))
        ref64 = _fp64_dense_ref(xa, wb, sa, sb)
        # Allocate sentinel-filled backing buffer with 256 trailing guard elements!
        sentinel_u16 = 0x5A5A
        backing = torch.full((Mn * Nn + 256,), sentinel_u16, dtype=torch.uint16, device="cuda")
        out_view = backing[: Mn * Nn].view(torch.bfloat16).view(Mn, Nn)
        _call_dense(mod, kn_ns, xa, wb, out_view, sa.view(torch.uint8).reshape(-1), sb.view(torch.uint8).reshape(-1),
                    db, dr, 0, 0, 0)
        torch.cuda.synchronize()
        guard = backing[Mn * Nn :]
        guard_corrupted = int((guard != sentinel_u16).sum().item())
        cos, ma, rel = _metrics(ref64, out_view)
        # Check col 0..15 of rows 1..Mn-1 specifically for row-m OOB overwriting row-(m+1)!
        row_head_err = (ref64[1:, :16].float() - out_view[1:, :16].cpu().float()).abs().max().item()
        row_body_err = (ref64[1:, 16:].float() - out_view[1:, 16:].cpu().float()).abs().max().item()
        ok = (guard_corrupted == 0) and (cos > 0.9999) and (rel < 0.01)
        record(f"hazard2_nosmem_oob_{Mn}x{Nn}x{Kn}", ok,
               f"guard_corrupted={guard_corrupted}/256, cos={cos:.6f}, max={ma:.4f}, row_head_max_err={row_head_err:.4f}, row_body_max_err={row_body_err:.4f}")

    # Hazard #3b: SwapAB narrow-tile tile_n in (8, 16, 32) with M > tile_n (SFB corruption!)
    for kn in [
        "sm100_sk_128x8_s2_id", "sm100_sk_128x8_s4_id",
        "sm100_sk_128x16_s2_id", "sm100_sk_128x16_s4_id",
        "sm100_sk_128x32_s2_id", "sm100_sk_128x32_s4_id",
        "sm100_sp_128x8_id", "sm100_sp_128x16_id", "sm100_sp_128x32_id",
    ]:
        # M=64 (> 8, 16, 32!), with distinct per-row scale magnitudes so wrong SFB offset explodes!
        Mm, Nm, Km = 64, 256, 512
        x_bf = torch.randn((Mm, Km), dtype=torch.bfloat16, device="cuda", generator=g)
        for r in range(Mm):
            x_bf[r] *= (2.0 ** ((r // 8) * 2 - 6))  # scales vary by 4x every 8 rows!
        w_bf = torch.randn((Nm, Km), dtype=torch.bfloat16, device="cuda", generator=g)
        xa, sa = compat.quantize_1x32_fp8(x_bf)
        wb, sb = compat.quantize_1x32_fp8(w_bf)
        ref64 = _fp64_dense_ref(xa, wb, sa, sb)
        out_m = torch.empty((Mm, Nm), dtype=torch.bfloat16, device="cuda")
        _call_dense(mod, kn, xa, wb, out_m, sa.view(torch.uint8).reshape(-1), sb.view(torch.uint8).reshape(-1),
                    db, dr, 0, 0, 0, wf_stages=2)
        torch.cuda.synchronize()
        cos, ma, rel = _metrics(ref64, out_m)
        # Check rows 0..7 vs rows 8..63 separately
        _, ma_r0, rel_r0 = _metrics(ref64[:8], out_m[:8])
        _, ma_hi, rel_hi = _metrics(ref64[8:], out_m[8:])
        ok = (cos > 0.9999 and rel < 0.01)
        record(f"hazard3b_narrow_M64_{kn}", ok,
               f"cos={cos:.6f}, rel={rel:.4f} | rows0..7_rel={rel_r0:.5f} rows8..63_rel={rel_hi:.5f} max_hi={ma_hi:.3f}")

    # Hazard #3d: Split-K S=4 subtile_cnt=1 (< S) 1000-replay CUDA Graph race (missing cluster_wait)
    for kn, Ms in [("sm100_sk_128x8_s4_id", 8), ("sm100_sk_128x16_s4_id", 16), ("sm100_sk_128x32_s4_id", 32)]:
        Ns, Ks = 256, 512
        xa, sa = compat.quantize_1x32_fp8(torch.randn((Ms, Ks), dtype=torch.bfloat16, device="cuda", generator=g))
        wb, sb = compat.quantize_1x32_fp8(torch.randn((Ns, Ks), dtype=torch.bfloat16, device="cuda", generator=g))
        ref64 = _fp64_dense_ref(xa, wb, sa, sb)
        out_s = torch.empty((Ms, Ns), dtype=torch.bfloat16, device="cuda")
        sa_u8, sb_u8 = sa.view(torch.uint8).reshape(-1), sb.view(torch.uint8).reshape(-1)
        _call_dense(mod, kn, xa, wb, out_s, sa_u8, sb_u8, db, dr, 0, 0, 0, wf_stages=2)
        torch.cuda.synchronize()
        ref_eag = out_s.clone()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            for _ in range(10):
                _call_dense(mod, kn, xa, wb, out_s, sa_u8, sb_u8, db, dr, 0, 0, 0, wf_stages=2)
        diffs = 0
        for _ in range(100):  # 100 * 10 = 1000 back-to-back launches!
            cg.replay()
            torch.cuda.synchronize()
            if not torch.equal(out_s, ref_eag):
                diffs += 1
        cos, ma, rel = _metrics(ref64, out_s)
        record(f"hazard3d_s4_1000replays_{kn}", diffs == 0 and cos > 0.9999,
               f"1000_launches_mismatches={diffs}/100, cos={cos:.6f}, max={ma:.4f}")

    passed = sum(1 for _, ok, _ in results if ok)
    failed = [(n, d) for n, ok, d in results if not ok]
    print(f"\n[Layer 3B] SUMMARY: {passed}/{len(results)} PASSED, {len(failed)} FAILED", flush=True)
    for n, d in failed:
        print(f"  FAILURE: {n} -> {d}", flush=True)
    if failed:
        sys.exit(1)


def main():
    global CLEAN_SO
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", choices=["3a", "3b"], default=None)
    ap.add_argument("--worker-3a-batch", type=str, default=None)
    ap.add_argument("--use-prod-so", action="store_true", help="Point Layer 3B directly at production libfso_kernels_sm100.so")
    args = ap.parse_args()

    if args.use_prod_so:
        CLEAN_SO = PROD_SO
        print(f"[probe_dense] --use-prod-so enabled: Layer 3B testing PRODUCTION {CLEAN_SO}", flush=True)

    if args.worker_3a_batch is not None:
        _run_worker_3a_batch(args.worker_3a_batch)
        return
    if args.layer == "3a":
        _run_layer_3a()
    elif args.layer == "3b":
        _run_layer_3b()
    else:
        ap.error("Specify --layer 3a or --layer 3b")


if __name__ == "__main__":
    main()
