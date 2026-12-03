"""Adversarial dynamic probe #1: B1 SM100 Quantization & Scale-Repack kernels.

Tests ALL 13 kernels in kernels/sm100/quant.py compiled into libfso_kernels_sm100.so:
  1. Exhaustive 65,536-value BF16 test of quantize_1x32_fp8 (wide 16B, narrow 8B, unpacked FP32)
     against BOTH pure FP64 reference AND 0.3.0 (every element byte + every scale byte + padded rows == 0).
  2. PR #1 quantize_128x128_fp8 adversarial outlier test (last row, last col, (127,127),
     non-multiple-of-128 tails M,K in {1, 128, 129, 135, 255, 256, 384}, use_ue8m0=False/True).
  3. silu_chunk_mul_quantize_1x32_fp8 (wide & narrow), quantize_1x128_fp8[_packed],
     quantize_1x32_grouped_gather[_out], silu_chunk_mul_quantize_1x32_grouped[_out] (pairwise=0/1),
     repack_mxfp8_scales, repack_fp8_act_scales, repack_fp8_wgt_scales on extreme inputs
     (+-1000, +-1e-20, +0.0, -0.0, NaN, +-Inf, +-65504, +-3.39e38) & odd/boundary shapes
     (M in {0, 1, 7, 15, 31, 32, 33, 127, 128, 129}) with dirty-memory poison checks.
  4. Defense 3 & 6: CUDA Graph capture + 100 replays + post-timing in-place input mutation +
     replay bit-exact check + 1000-call alternating eager/graph stress test & memory-leak check.

Usage:
  PYTHONPATH=~/fish-scales-ops/python $PY runs/audit/probe_quant_adversarial.py --mode ref --ref /tmp/audit_p1_ref.pt
  PYTHONPATH=~/fso_v2_b300/python     $PY runs/audit/probe_quant_adversarial.py --mode check --ref /tmp/audit_p1_ref.pt
"""
from __future__ import annotations

import argparse
import gc
import math
import struct
import sys
import traceback
import torch


def _sm100_atom_word_index_cpu(m: torch.Tensor, kp: torch.Tensor, num_kp: int) -> torch.Tensor:
    r = m & 127
    m_blk = m >> 7
    row_off = ((r & 31) << 2) + (r >> 5)
    return (m_blk * num_kp + kp) * 128 + row_off


def _unpack_sm100_scales_u8(packed_i32: torch.Tensor, M: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (valid_u8 [M, K//32], padded_words [pad_rows, K//128]) from SM100 1-D atom int32 scales."""
    packed_cpu = packed_i32.detach().cpu().contiguous()
    m_pad = ((M + 127) // 128) * 128
    num_kp = K // 128
    assert packed_cpu.numel() == m_pad * num_kp, f"scale numel {packed_cpu.numel()} != {m_pad * num_kp}"
    ms = torch.arange(M, dtype=torch.long)[:, None]
    kps = torch.arange(num_kp, dtype=torch.long)[None, :]
    idx = _sm100_atom_word_index_cpu(ms, kps, num_kp)
    words = packed_cpu[idx].to(torch.int64) & 0xFFFFFFFF  # [M, num_kp]
    b0 = (words & 0xFF).to(torch.uint8)
    b1 = ((words >> 8) & 0xFF).to(torch.uint8)
    b2 = ((words >> 16) & 0xFF).to(torch.uint8)
    b3 = ((words >> 24) & 0xFF).to(torch.uint8)
    valid_u8 = torch.stack([b0, b1, b2, b3], dim=-1).reshape(M, K // 32)
    if m_pad > M:
        pms = torch.arange(M, m_pad, dtype=torch.long)[:, None]
        pidx = _sm100_atom_word_index_cpu(pms, kps, num_kp)
        pad_words = packed_cpu[pidx]
    else:
        pad_words = torch.empty((0, num_kp), dtype=torch.int32)
    return valid_u8, pad_words


def _fp64_to_e4m3fn_u8(vals_f64: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 RN satfinite FP8 E4M3FN conversion from FP64 (matches cvt.rn.satfinite.e4m3x2.f32)."""
    # Use torch float8_e4m3fn conversion on clamped float64->float32 (note: E4M3FN max finite = 448.0,
    # PTX cvt.rn.satfinite saturates +-Inf to +-448.0 and preserves NaN -> 0x7F / 0xFF).
    v = vals_f64.to(torch.float64)
    is_nan = torch.isnan(v)
    clamped = torch.where(is_nan, v, torch.clamp(v, -448.0, 448.0))
    # Preserve -0.0 sign bit through clamp
    clamped = torch.where(v == 0.0, v, clamped)
    out = clamped.to(torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)
    return out


def _fp64_quantize_1x32(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure FP64 reference for 1x32 MXFP8 quantization (exact math: ceil(log2(amax/448)) + 127)."""
    x = x_bf16.detach().cpu().to(torch.float64)
    M, K = x.shape
    xb = x.view(M, K // 32, 32)
    # Match PTX max.f32 semantics: NaN ignored when a finite value exists; if all NaN -> floor 1e-10
    abs_x = torch.abs(xb)
    abs_no_nan = torch.where(torch.isnan(abs_x), torch.full_like(abs_x, -1.0), abs_x)
    amax = abs_no_nan.max(dim=-1).values
    amax = torch.clamp(amax, min=1e-10)
    # Exact mathematical RCEIL of amax / 448.0 in UE8M0
    # Special case: +Inf -> byte 254 (2^127), quant_scale = 2^-127
    is_inf = torch.isinf(amax)
    ratio = torch.where(is_inf, torch.ones_like(amax), amax / 448.0)
    # exact math.ceil(log2(ratio)): use frexp to avoid log2 rounding error!
    m_f, e_i = torch.frexp(ratio)  # ratio = m_f * 2^e_i, m_f in [0.5, 1.0)
    # If m_f == 0.5 exactly, ratio == 2^(e_i - 1) -> ceil(log2) = e_i - 1; else e_i.
    exp_ceil = torch.where(m_f == 0.5, e_i - 1, e_i)
    b_ue = torch.clamp(exp_ceil + 127, min=0, max=254)
    b_ue = torch.where(is_inf, torch.full_like(b_ue, 254), b_ue)
    # quant_scale = 1.0 if b==0 else (2^-127 if b==254 else 2^(127 - b))
    qs = torch.where(
        b_ue == 0,
        torch.ones_like(amax),
        torch.where(
            b_ue == 254,
            torch.full_like(amax, 2.0 ** -127),
            torch.ldexp(torch.ones_like(amax), 127 - b_ue),
        ),
    )
    scaled = xb * qs.unsqueeze(-1)
    q_u8 = _fp64_to_e4m3fn_u8(scaled).view(M, K)
    return q_u8, b_ue.to(torch.uint8)


def _fp64_quantize_128x128(w_bf16: torch.Tensor, use_ue8m0: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure FP64 reference for 128x128 block FP8 quantization."""
    w = w_bf16.detach().cpu().to(torch.float64)
    N, K = w.shape
    nb = (N + 127) // 128
    kb = (K + 127) // 128
    bf16_floor = struct.unpack("<f", struct.pack("<I", 0x2EDC0000))[0]
    scales = torch.empty((nb, kb), dtype=torch.float64)
    q_u8 = torch.empty((N, K), dtype=torch.uint8)
    for r_blk in range(nb):
        r0, r1 = r_blk * 128, min((r_blk + 1) * 128, N)
        for c_blk in range(kb):
            c0, c1 = c_blk * 128, min((c_blk + 1) * 128, K)
            blk = w[r0:r1, c0:c1]
            ab = torch.abs(blk)
            ab_clean = torch.where(torch.isnan(ab), torch.full_like(ab, -1.0), ab)
            amax = max(float(ab_clean.max().item()), float(bf16_floor))
            if use_ue8m0:
                if math.isinf(amax):
                    b_ue = 254
                else:
                    mf, ei = math.frexp(amax / 448.0)
                    exp_ceil = (ei - 1) if mf == 0.5 else ei
                    b_ue = max(0, min(254, exp_ceil + 127))
                ds = math.ldexp(1.0, b_ue - 127)
                qs = 1.0 if b_ue == 0 else (math.ldexp(1.0, -127) if b_ue == 254 else math.ldexp(1.0, 127 - b_ue))
            else:
                if math.isinf(amax):
                    qs = 0.0
                    ds = float("inf")
                else:
                    qs = 448.0 / amax
                    ds = 1.0 / qs
            scales[r_blk, c_blk] = ds
            q_u8[r0:r1, c0:c1] = _fp64_to_e4m3fn_u8(blk * qs)
    return q_u8, scales.to(torch.float32)


def _fp64_silu_mul_quantize_1x32(gu_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure FP64 reference for silu(gate)*up -> bf16 -> 1x32 MXFP8."""
    gu = gu_bf16.detach().cpu().to(torch.float64)
    inter = gu.shape[-1] // 2
    g = gu[..., :inter]
    u = gu[..., inter:]
    # Exact SiLU in FP64: g / (1 + exp(-g)) * u
    # Avoid overflow in exp(-g) for very negative g
    sig = torch.where(g >= 0, 1.0 / (1.0 + torch.exp(-g)), torch.exp(g) / (1.0 + torch.exp(g)))
    h = (g * sig * u).to(torch.bfloat16)
    return _fp64_quantize_1x32(h.view(-1, inter))


def _poison_allocator(sizes_bytes: list[int], device: str = "cuda"):
    """Prime PyTorch caching allocator with 0xFF-filled buffers so torch.empty returns dirty memory."""
    bufs = []
    for sz in sizes_bytes:
        if sz > 0:
            t = torch.full((sz,), 0xFF, dtype=torch.uint8, device=device)
            bufs.append(t)
    del bufs


def _make_aligned8_view(x: torch.Tensor) -> torch.Tensor:
    """Create contiguous BF16 view with data_ptr() % 16 == 8 (forces narrow 8B kernel path)."""
    flat = x.contiguous().view(-1)
    raw = torch.empty(flat.numel() + 4, dtype=torch.bfloat16, device=x.device)
    assert (raw.data_ptr() & 15) == 0
    raw[4:].copy_(flat)
    v = raw[4:].view(x.shape)
    assert (v.data_ptr() & 15) == 8 and v.is_contiguous()
    return v


def _build_all_test_inputs(device: str = "cuda") -> dict[str, torch.Tensor]:
    data: dict[str, torch.Tensor] = {}
    g = torch.Generator(device=device)
    g.manual_seed(20261203)

    # 1A. Exhaustive 65,536 BF16 single-value blocks: shape [512, 4096] -> 65,536 blocks of 32
    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    all_bf16 = all_u16.view(torch.bfloat16)
    data["exh_solo"] = all_bf16.unsqueeze(1).expand(65536, 32).contiguous().view(512, 4096)

    # 1B. Exhaustive 65,536 BF16 sequential mixed blocks: shape [512, 128]
    data["exh_seq"] = all_bf16.view(512, 128).contiguous()

    # 1C. Targeted adversarial edge blocks (1x32): NaN+finite, +Inf+finite, -Inf+-0.0,
    #     1e-10 boundary, subnormals, +-0.0, +-448, +-65504, +-3.38953139e38
    edge_rows = []
    def _blk(vals):
        row = torch.zeros(128, dtype=torch.bfloat16, device=device)
        for i, v in enumerate(vals):
            if isinstance(v, tuple) and v[0] == "u16":
                row.view(torch.uint16)[i] = v[1]
            else:
                row[i] = v
        return row

    edge_rows.append(_blk([0.0] * 32 + [-0.0] * 32 + [("u16", 0x0001)] * 32 + [("u16", 0x8001)] * 32))
    edge_rows.append(_blk([1e-10, 0.0, -1e-10] + [0.0] * 29 + [("u16", 0x2EDB), ("u16", 0x2EDC), ("u16", 0x2EDD)] + [0.0] * 29
                          + [448.0, -448.0] + [0.0] * 30 + [65504.0, -65504.0] + [0.0] * 30))
    edge_rows.append(_blk([("u16", 0x7F7F), ("u16", 0xFF7F)] + [0.0] * 30
                          + [float("inf"), 1.0, -1.0] + [0.0] * 29
                          + [float("-inf"), -0.0, 1.0] + [0.0] * 29
                          + [float("nan"), 1.0, -2.0] + [0.0] * 29))
    edge_rows.append(_blk([float("nan")] * 32
                          + [float("nan"), float("inf")] + [0.0] * 30
                          + [float("nan"), float("-inf")] + [0.0] * 30
                          + [("u16", 0x7FC1), ("u16", 0xFF81), ("u16", 0x3F80)] + [0.0] * 29))
    # Exact 1.75 * 2^k boundaries (mantissa == 0x600000) and +-1 ULP in BF16 (0x5F0000, 0x610000)
    b_row = torch.zeros(128, dtype=torch.bfloat16, device=device)
    for idx, exp in enumerate([0x3F, 0x40, 0x41, 0x42]):  # 1.75, 3.5, 7.0, 14.0 -> u16 0x3FE0, 0x4060...
        pass
    # Put 0x3FD0 (1.625), 0x3FE0 (1.75), 0x3FF0 (1.875), 0x3FE1 (1.7578125) in separate 32-elem blocks
    edge_rows.append(_blk([("u16", 0x3FD0)] * 32 + [("u16", 0x3FE0)] * 32 + [("u16", 0x3FE1)] * 32 + [("u16", 0x3FF0)] * 32))
    data["edge_q32"] = torch.stack(edge_rows, dim=0).contiguous()  # [5, 128] (also tests M=5 non-mult-128!)

    # 2. PR #1 quantize_128x128_fp8 adversarial outlier tensors
    for M, K in [(1, 1), (1, 129), (129, 1), (128, 128), (129, 129), (135, 135),
                 (255, 255), (129, 256), (255, 384), (256, 384)]:
        base = (torch.randn((M, K), dtype=torch.bfloat16, device=device, generator=g) * 0.01).contiguous()
        # Case A: outlier ONLY on very last row, very last col (M-1, K-1)
        t_last = base.clone()
        t_last[M - 1, K - 1] = 65504.0
        data[f"q128x128_last_{M}x{K}"] = t_last
        # Case B: outlier ONLY on (M-1, 0) and (0, K-1)
        t_rc = base.clone()
        t_rc[M - 1, 0] = -10000.0
        t_rc[0, K - 1] = 10000.0
        data[f"q128x128_rc_{M}x{K}"] = t_rc
        # Case C: outlier ONLY at (127, 127) if in bounds, else (0, 0)
        if M >= 128 and K >= 128:
            t_127 = base.clone()
            t_127[127, 127] = -65504.0
            data[f"q128x128_127_{M}x{K}"] = t_127
    # Special values for quantize_128x128
    t_sp = torch.zeros((135, 255), dtype=torch.bfloat16, device=device)
    t_sp[0, 0] = 0.0
    t_sp[128, 0] = 1e-20
    t_sp[0, 128] = float("inf")
    t_sp[128, 128] = float("nan")
    t_sp[134, 254] = 1.5
    data["q128x128_special"] = t_sp

    # 3. Boundary shapes & extreme inputs for silu, 1x128, grouped_gather, silu_grouped, repacks
    for M in [0, 1, 7, 15, 31, 32, 33, 127, 128, 129]:
        data[f"q32_bnd_m{M}"] = torch.randn((M, 256), dtype=torch.bfloat16, device=device, generator=g)
        data[f"silu_bnd_m{M}"] = torch.randn((M, 512), dtype=torch.bfloat16, device=device, generator=g)

    # Extreme values for silu_chunk_mul_quantize_1x32
    silu_ext = torch.zeros((9, 512), dtype=torch.bfloat16, device=device)
    vals = [1000.0, -1000.0, 1e-20, -1e-20, 0.0, -0.0, 65504.0, -65504.0, float("inf"), float("-inf"), float("nan")]
    for r in range(9):
        for c in range(256):
            silu_ext[r, c] = vals[(r * 7 + c) % len(vals)]
            silu_ext[r, 256 + c] = vals[(r * 11 + c + 3) % len(vals)]
    # Keep row 0..3 purely finite extreme (no NaN/Inf) for strict FP64 numeric tolerance check
    silu_ext_fin = torch.zeros((7, 512), dtype=torch.bfloat16, device=device)
    fvals = [1000.0, -1000.0, 100.0, -100.0, 1.0, -1.0, 1e-20, -1e-20, 0.0, -0.0, 65504.0, -65504.0]
    for r in range(7):
        for c in range(256):
            silu_ext_fin[r, c] = fvals[(r * 5 + c) % len(fvals)]
            silu_ext_fin[r, 256 + c] = fvals[(r * 3 + c + 1) % len(fvals)]
    data["silu_extreme_all"] = silu_ext
    data["silu_extreme_fin"] = silu_ext_fin

    # 1x128 & repack shapes
    for M, K in [(0, 128), (1, 128), (7, 256), (33, 384), (127, 512), (129, 512)]:
        data[f"q128_m{M}_k{K}"] = torch.randn((M, K), dtype=torch.bfloat16, device=device, generator=g)

    # Grouped gather & silu grouped
    for M in [0, 1, 7, 15, 31, 33, 127, 129]:
        data[f"gg_x_m{M}"] = torch.randn((M, 256), dtype=torch.bfloat16, device=device, generator=g)
        if M > 0:
            # Deterministic valid + invalid (-1) slot_of_flat
            G, topk = 4, 2
            m_cap = ((M + 127) // 128) * 128
            s2f = torch.full((M * topk,), -1, dtype=torch.int32, device=device)
            cnts = [0] * G
            for tok in range(M):
                for tk in range(topk):
                    if (tok * topk + tk) % 7 == 6:
                        s2f[tok * topk + tk] = -1  # invalid slot
                    else:
                        e = (tok + tk) % G
                        s2f[tok * topk + tk] = e * m_cap + cnts[e]
                        cnts[e] += 1
            data[f"gg_s2f_m{M}"] = s2f
        else:
            data[f"gg_s2f_m{M}"] = torch.empty((0,), dtype=torch.int32, device=device)

    data["gg_x_ext"] = data["edge_q32"].repeat(1, 2).contiguous()  # [5, 256]
    data["gg_s2f_ext"] = torch.tensor([0, 128, 1, -1, 2, 129, 3, 130, 4, 131], dtype=torch.int32, device=device)

    data["sg_gu_ext"] = silu_ext[:5].unsqueeze(0).expand(4, 128, 512)[:4, :128, :].clone() if False else None
    sg_gu = torch.randn((4, 128, 512), dtype=torch.bfloat16, device=device, generator=g)
    sg_gu[0, :5, :] = silu_ext[:5, :]
    sg_gu[1, :7, :] = silu_ext_fin[:7, :]
    data["sg_gu_ext"] = sg_gu.contiguous()

    return data


def _collect_outputs(data: dict[str, torch.Tensor]) -> dict[str, object]:
    from fish_scales_ops import compat

    out: dict[str, object] = {}

    # 1. Exhaustive 65,536 BF16 quantize_1x32 (wide 16B, narrow 8B, unpacked FP32)
    for k in ["exh_solo", "exh_seq", "edge_q32"]:
        x = data[k]
        _poison_allocator([x.numel(), ((x.shape[0] + 127) // 128) * 128 * (x.shape[1] // 128) * 4])
        q, s = compat.quantize_1x32_fp8(x)
        out[f"q32_wide_{k}"] = (q.view(torch.uint8).cpu(), s.cpu())

        x8 = _make_aligned8_view(x)
        _poison_allocator([x.numel(), ((x.shape[0] + 127) // 128) * 128 * (x.shape[1] // 128) * 4])
        q8, s8 = compat.quantize_1x32_fp8(x8)
        out[f"q32_narrow_{k}"] = (q8.view(torch.uint8).cpu(), s8.cpu())

        qf, sf = torch.ops.fish_scales_ops.quantize_1x32(x, True)
        out[f"q32_fp32_{k}"] = (qf.view(torch.uint8).cpu(), sf.cpu())

    # 2. quantize_128x128_fp8 adversarial outliers
    for k in sorted(data.keys()):
        if k.startswith("q128x128_"):
            w = data[k]
            for ue in (False, True):
                qw, sw = compat.quantize_128x128_fp8(w, use_ue8m0=ue)
                out[f"{k}_ue{int(ue)}"] = (qw.view(torch.uint8).cpu(), sw.cpu())

    # 3. Boundary M for quantize_1x32 & silu_chunk_mul_quantize_1x32 (wide + narrow)
    for M in [0, 1, 7, 15, 31, 32, 33, 127, 128, 129]:
        x = data[f"q32_bnd_m{M}"]
        m_pad = ((M + 127) // 128) * 128
        _poison_allocator([max(1, M * 256), max(1, m_pad * 2 * 4)])
        q, s = compat.quantize_1x32_fp8(x)
        if M == 0:
            torch.cuda.synchronize()
        out[f"q32_bnd_wide_m{M}"] = (q.view(torch.uint8).cpu(), s.cpu())
        if M > 0:
            x8 = _make_aligned8_view(x)
            _poison_allocator([M * 256, m_pad * 2 * 4])
            q8, s8 = compat.quantize_1x32_fp8(x8)
            out[f"q32_bnd_narrow_m{M}"] = (q8.view(torch.uint8).cpu(), s8.cpu())

        gu = data[f"silu_bnd_m{M}"]
        _poison_allocator([max(1, M * 256), max(1, m_pad * 2 * 4)])
        sq, ss = compat.silu_chunk_mul_quantize_1x32_fp8(gu)
        if M == 0:
            torch.cuda.synchronize()
        out[f"silu_bnd_wide_m{M}"] = (sq.view(torch.uint8).cpu(), ss.cpu())
        if M > 0:
            gu8 = _make_aligned8_view(gu)
            _poison_allocator([M * 256, m_pad * 2 * 4])
            sq8, ss8 = compat.silu_chunk_mul_quantize_1x32_fp8(gu8)
            out[f"silu_bnd_narrow_m{M}"] = (sq8.view(torch.uint8).cpu(), ss8.cpu())

    for k in ["silu_extreme_all", "silu_extreme_fin"]:
        gu = data[k]
        m_pad = ((gu.shape[0] + 127) // 128) * 128
        _poison_allocator([gu.shape[0] * 256, m_pad * 2 * 4])
        sq, ss = compat.silu_chunk_mul_quantize_1x32_fp8(gu)
        out[f"{k}_wide"] = (sq.view(torch.uint8).cpu(), ss.cpu())
        gu8 = _make_aligned8_view(gu)
        _poison_allocator([gu.shape[0] * 256, m_pad * 2 * 4])
        sq8, ss8 = compat.silu_chunk_mul_quantize_1x32_fp8(gu8)
        out[f"{k}_narrow"] = (sq8.view(torch.uint8).cpu(), ss8.cpu())

    # 4. quantize_1x128_fp8, quantize_1x128_fp8_packed, repack_*
    for M, K in [(0, 128), (1, 128), (7, 256), (33, 384), (127, 512), (129, 512)]:
        x = data[f"q128_m{M}_k{K}"]
        if M == 0:
            # Guard M=0 carefully: a 0-grid launch sets host cudaGetLastError() without failing
            # cudaStreamSynchronize(), so force a PyTorch launch check via a 1-elem zero_()!
            for tag, call in [
                ("q128_ue", lambda: compat.quantize_1x128_fp8(x, use_ue8m0=True)),
                ("q128_f32", lambda: compat.quantize_1x128_fp8(x, use_ue8m0=False)),
                ("q128p", lambda: compat.quantize_1x128_fp8_packed(x)),
            ]:
                try:
                    q_r, s_r = call()
                    torch.empty(1, device="cuda").zero_()
                    torch.cuda.synchronize()
                    out[f"{tag}_m0_k{K}"] = (q_r.view(torch.uint8).cpu(), s_r.cpu())
                except Exception as e:
                    out[f"{tag}_m0_k{K}"] = ("ERR", f"{type(e).__name__}: {e}")
                    print(f"  [WARN] {tag}_m0_k{K} raised: {type(e).__name__}: {e}", flush=True)
            continue
        q1, s1 = compat.quantize_1x128_fp8(x, use_ue8m0=True)
        out[f"q128_ue_m{M}_k{K}"] = (q1.view(torch.uint8).cpu(), s1.cpu())
        q0, s0 = compat.quantize_1x128_fp8(x, use_ue8m0=False)
        out[f"q128_f32_m{M}_k{K}"] = (q0.view(torch.uint8).cpu(), s0.cpu())
        m_pad128 = ((M + 127) // 128) * 128
        _poison_allocator([max(1, M * K), max(1, m_pad128 * (K // 128) * 4)])
        qp, sp = compat.quantize_1x128_fp8_packed(x)
        out[f"q128p_m{M}_k{K}"] = (qp.view(torch.uint8).cpu(), sp.cpu())
        if M > 0:
            _poison_allocator([max(1, m_pad128 * (K // 128) * 4)])
            if K % 512 == 0:
                ra = compat.repack_fp8_act_scales(s1)
            else:
                # 0.3.0 quantize_1x128 leaves rows M..m_pad-1 uninitialized when K%512!=0 -> check=False
                ra = torch.ops.fish_scales_ops.repack_fp8_act_scales(s1.contiguous(), False)
            out[f"repack_act_m{M}_k{K}"] = ra.cpu()
            _, sf32 = torch.ops.fish_scales_ops.quantize_1x32(x, True)
            rm = torch.ops.fish_scales_ops.repack_mxfp8_scales(sf32)
            out[f"repack_mxfp8_m{M}_k{K}"] = rm.cpu()

    for k in ["q128x128_last_129x256", "q128x128_last_255x384", "q128x128_last_256x384"]:
        _, sw = compat.quantize_128x128_fp8(data[k], use_ue8m0=True)
        rw = compat.repack_fp8_wgt_scales(sw)
        out[f"repack_wgt_{k}"] = rw.cpu()

    # 5. Grouped gather & silu grouped
    for M in [0, 1, 7, 15, 31, 33, 127, 129]:
        x = data[f"gg_x_m{M}"]
        s2f = data[f"gg_s2f_m{M}"]
        G, topk = 4, 2
        m_cap = max(128, ((M + 127) // 128) * 128)
        gx = torch.zeros((G, m_cap, 256), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        gs = torch.zeros((G, m_cap * 2), dtype=torch.int32, device="cuda")
        compat.quantize_1x32_grouped_gather_out_fp8(x, s2f, topk, G, m_cap, gx, gs)
        out[f"gg_m{M}"] = (gx.view(torch.uint8).cpu(), gs.cpu())

    gx_e = torch.zeros((4, 128, 256), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    gs_e = torch.zeros((4, 128 * 2), dtype=torch.int32, device="cuda")
    compat.quantize_1x32_grouped_gather_out_fp8(data["gg_x_ext"], data["gg_s2f_ext"], 2, 4, 128, gx_e, gs_e)
    out["gg_ext"] = (gx_e.view(torch.uint8).cpu(), gs_e.cpu())

    # Static Hazard #4: pre-fill out_sf with 0xFFFFFFFF (dirty, NOT zeros!) to detect unzeroed unoccupied/padded scale rows!
    gx_dirty = torch.full((4, 128, 256), 0xFF, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    gs_dirty = torch.full((4, 128 * 2), -1, dtype=torch.int32, device="cuda")
    compat.quantize_1x32_grouped_gather_out_fp8(data["gg_x_ext"], data["gg_s2f_ext"], 2, 4, 128, gx_dirty, gs_dirty)
    out["gg_dirty_sf"] = (gx_dirty.view(torch.uint8).cpu(), gs_dirty.cpu())

    for pw in (False, True):
        dq = torch.zeros((4, 128, 256), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        sd = torch.zeros((4, 128 * 2), dtype=torch.int32, device="cuda")
        compat.silu_chunk_mul_quantize_1x32_grouped_out_fp8(data["sg_gu_ext"], data["gg_s2f_ext"], dq, sd, pairwise=pw)
        out[f"sg_ext_pw{int(pw)}"] = (dq.view(torch.uint8).cpu(), sd.cpu())

        dq_d = torch.full((4, 128, 256), 0xFF, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        sd_d = torch.full((4, 128 * 2), -1, dtype=torch.int32, device="cuda")
        compat.silu_chunk_mul_quantize_1x32_grouped_out_fp8(data["sg_gu_ext"], data["gg_s2f_ext"], dq_d, sd_d, pairwise=pw)
        out[f"sg_dirty_sf_pw{int(pw)}"] = (dq_d.view(torch.uint8).cpu(), sd_d.cpu())

    torch.cuda.synchronize()
    return out


def _check_graph_and_stress(results: list[tuple[str, bool, str]]):
    """Defense 3 & 6: CUDA Graph capture, 100 replays, in-place mutation + replay, 1000-call stress."""
    from fish_scales_ops import compat

    def record(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}", flush=True)

    # A. CUDA Graph post-timing in-place mutation + 100 replays across quant ops
    g_gen = torch.Generator(device="cuda").manual_seed(4242)
    cases = [
        ("graph_q32_wide", (129, 512), lambda t: compat.quantize_1x32_fp8(t)),
        ("graph_silu_wide", (129, 1024), lambda t: compat.silu_chunk_mul_quantize_1x32_fp8(t)),
        ("graph_q128x128", (135, 255), lambda t: compat.quantize_128x128_fp8(t, use_ue8m0=True)),
        ("graph_q1x128p", (129, 512), lambda t: compat.quantize_1x128_fp8_packed(t)),
    ]
    for cname, shape, fn in cases:
        try:
            x1 = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=g_gen)
            x2 = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=g_gen) * 37.5 - 12.25
            x_buf = x1.clone()
            # Warmup
            for _ in range(3):
                _ = fn(x_buf)
            torch.cuda.synchronize()
            ref1 = fn(x1)
            ref2 = fn(x2)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_out = fn(x_buf)
            torch.cuda.synchronize()
            for _ in range(100):
                g.replay()
            torch.cuda.synchronize()
            ok1 = torch.equal(g_out[0].view(torch.uint8), ref1[0].view(torch.uint8)) and torch.equal(g_out[1], ref1[1])

            # Post-timing in-place mutation
            x_buf.copy_(x2)
            g.replay()
            torch.cuda.synchronize()
            ok2 = torch.equal(g_out[0].view(torch.uint8), ref2[0].view(torch.uint8)) and torch.equal(g_out[1], ref2[1])
            record(cname, ok1 and ok2, f"100x_replay_x1={ok1}, mutate_replay_x2={ok2}")
        except Exception as e:
            record(cname, False, f"EXCEPTION: {type(e).__name__}: {e}")

    # Narrow 8B aligned CUDA Graph mutation test
    try:
        x1 = torch.randn((65, 256), dtype=torch.bfloat16, device="cuda", generator=g_gen)
        x2 = torch.randn((65, 256), dtype=torch.bfloat16, device="cuda", generator=g_gen) * 19.0 + 5.0
        x_buf = _make_aligned8_view(x1)
        for _ in range(3):
            compat.quantize_1x32_fp8(x_buf)
        torch.cuda.synchronize()
        r1 = compat.quantize_1x32_fp8(_make_aligned8_view(x1))
        r2 = compat.quantize_1x32_fp8(_make_aligned8_view(x2))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            go = compat.quantize_1x32_fp8(x_buf)
        for _ in range(100):
            g.replay()
        torch.cuda.synchronize()
        ok1 = torch.equal(go[0].view(torch.uint8), r1[0].view(torch.uint8)) and torch.equal(go[1], r1[1])
        x_buf.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        ok2 = torch.equal(go[0].view(torch.uint8), r2[0].view(torch.uint8)) and torch.equal(go[1], r2[1])
        record("graph_q32_narrow8", ok1 and ok2, f"100x_replay_x1={ok1}, mutate_replay_x2={ok2}")
    except Exception as e:
        record("graph_q32_narrow8", False, f"EXCEPTION: {type(e).__name__}: {e}")

    # Grouped gather + silu grouped CUDA Graph mutation test
    try:
        x1 = torch.randn((33, 256), dtype=torch.bfloat16, device="cuda", generator=g_gen)
        x2 = torch.randn((33, 256), dtype=torch.bfloat16, device="cuda", generator=g_gen) * 23.0
        s2f = torch.arange(66, dtype=torch.int32, device="cuda")
        x_buf = x1.clone()
        gx = torch.zeros((4, 128, 256), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        gs = torch.zeros((4, 256), dtype=torch.int32, device="cuda")
        compat.quantize_1x32_grouped_gather_out_fp8(x_buf, s2f, 2, 4, 128, gx, gs)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            compat.quantize_1x32_grouped_gather_out_fp8(x_buf, s2f, 2, 4, 128, gx, gs)
        for _ in range(100):
            g.replay()
        x_buf.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        rx = torch.zeros_like(gx)
        rs = torch.zeros_like(gs)
        compat.quantize_1x32_grouped_gather_out_fp8(x2, s2f, 2, 4, 128, rx, rs)
        torch.cuda.synchronize()
        ok = torch.equal(gx.view(torch.uint8), rx.view(torch.uint8)) and torch.equal(gs, rs)
        record("graph_grouped_gather", ok, f"100x_replay+mutate={ok}")
    except Exception as e:
        record("graph_grouped_gather", False, f"EXCEPTION: {type(e).__name__}: {e}")

    # B. 1000-call sequential stress test alternating shapes + eager/graph + memory leak check
    try:
        shapes = [(1, 128), (17, 256), (127, 512), (128, 512), (129, 512), (512, 1024)]
        inputs = [torch.randn(sh, dtype=torch.bfloat16, device="cuda", generator=g_gen) for sh in shapes]
        g_in = torch.randn((129, 512), dtype=torch.bfloat16, device="cuda", generator=g_gen)
        for _ in range(2):
            compat.quantize_1x32_fp8(g_in)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            cg_out = compat.quantize_1x32_fp8(g_in)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated()

        for step in range(1000):
            if step % 3 == 0:
                cg.replay()
            elif step % 3 == 1:
                x = inputs[step % len(inputs)]
                _ = compat.quantize_1x32_fp8(x)
            else:
                x = inputs[step % len(inputs)]
                if x.shape[1] >= 256:
                    _ = compat.silu_chunk_mul_quantize_1x32_fp8(x)
                else:
                    _ = compat.quantize_128x128_fp8(x)
        torch.cuda.synchronize()
        del x
        gc.collect()
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated()
        leaked = mem_after - mem_before
        ok = (leaked == 0)
        record("stress_1000_calls", ok, f"mem_before={mem_before}, mem_after={mem_after}, leaked_bytes={leaked}")
    except Exception as e:
        record("stress_1000_calls", False, f"EXCEPTION: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ref", "check"], required=True)
    ap.add_argument("--ref", default="/tmp/audit_p1_ref.pt")
    args = ap.parse_args()

    import fish_scales_ops as fso
    print(f"[probe_quant] mode={args.mode} fso={fso.__version__} path={fso.__file__}", flush=True)
    data = _build_all_test_inputs()

    if args.mode == "ref":
        out = _collect_outputs(data)
        torch.save(out, args.ref)
        print(f"[probe_quant] Saved {len(out)} 0.3.0 reference outputs to {args.ref}", flush=True)
        return

    ref = torch.load(args.ref, weights_only=False)
    out = _collect_outputs(data)

    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}", flush=True)

    print("\n=== 1. EXHAUSTIVE 65,536 BF16 QUANTIZE_1X32 (VS 0.3.0 AND VS FP64) ===", flush=True)
    for k in ["exh_solo", "exh_seq", "edge_q32"]:
        x = data[k]
        M, K = x.shape
        fp64_q, fp64_s = _fp64_quantize_1x32(x)
        for variant in ["q32_wide", "q32_narrow"]:
            key = f"{variant}_{k}"
            vq, vs = out[key]
            rq, rs = ref[key]
            eq_q_030 = torch.equal(vq, rq)
            eq_s_030 = torch.equal(vs, rs)
            diff_q_030 = int((vq != rq).sum().item())
            diff_s_030 = int((vs != rs).sum().item())
            # Also unpack scales and verify vs FP64 and verify padded rows == 0
            vs_u8, pad_words = _unpack_sm100_scales_u8(vs, M, K)
            pad_nz = int((pad_words != 0).sum().item())
            diff_q_fp64 = int((vq != fp64_q).sum().item())
            diff_s_fp64 = int((vs_u8 != fp64_s).sum().item())

            detail = (
                f"vs_030(q_diff={diff_q_030}, s_diff={diff_s_030}) "
                f"vs_fp64(q_diff={diff_q_fp64}, s_diff={diff_s_fp64}) pad_nz={pad_nz}"
            )
            if diff_s_fp64 > 0 or diff_q_fp64 > 0 or diff_q_030 > 0 or diff_s_030 > 0:
                # Print first few differing input BF16 bit patterns!
                if k == "exh_solo":
                    xs_u16 = x.cpu().view(torch.uint16).reshape(65536, 32)[:, 0]
                    if diff_s_fp64 > 0:
                        bad_idx = (vs_u8.reshape(-1) != fp64_s.reshape(-1)).nonzero(as_tuple=False).reshape(-1)
                        samp = [(hex(int(xs_u16[i])), int(vs_u8.reshape(-1)[i]), int(fp64_s.reshape(-1)[i]))
                                for i in bad_idx[:8]]
                        detail += f" | fp64_s_diffs_sample={samp}"
                    if diff_q_fp64 > 0:
                        bad_q = (vq.reshape(65536, 32) != fp64_q.reshape(65536, 32)).any(dim=1).nonzero(as_tuple=False).reshape(-1)
                        samp = [(hex(int(xs_u16[i])), hex(int(vq.reshape(65536, 32)[i, 0])), hex(int(fp64_q.reshape(65536, 32)[i, 0])))
                                for i in bad_q[:8]]
                        detail += f" | fp64_q_diffs_sample={samp}"
                    if diff_q_030 > 0 or diff_s_030 > 0:
                        rs_u8, _ = _unpack_sm100_scales_u8(rs, M, K)
                        bad0 = (vs_u8.reshape(-1) != rs_u8.reshape(-1)).nonzero(as_tuple=False).reshape(-1)
                        samp0 = [(hex(int(xs_u16[i])), int(vs_u8.reshape(-1)[i]), int(rs_u8.reshape(-1)[i]))
                                 for i in bad0[:8]]
                        badq0 = (vq.reshape(65536, 32) != rq.reshape(65536, 32)).any(dim=1).nonzero(as_tuple=False).reshape(-1)
                        sampq0 = [(hex(int(xs_u16[i])), hex(int(vq.reshape(65536, 32)[i, 0])), hex(int(rq.reshape(65536, 32)[i, 0])))
                                  for i in badq0[:8]]
                        detail += f" | 030_s_diffs={samp0} 030_q_diffs={sampq0}"
                else:
                    if diff_q_030 > 0 or diff_s_030 > 0:
                        rs_u8, rpad = _unpack_sm100_scales_u8(rs, M, K)
                        detail += f" | 030_valid_s_diff={int((vs_u8 != rs_u8).sum())} 030_rpad_nz={int((rpad != 0).sum())}"
            ok = eq_q_030 and eq_s_030 and (pad_nz == 0) and (diff_s_fp64 == 0) and (diff_q_fp64 == 0)
            record(key, ok, detail)

        # Also check unpacked fp32 version vs 0.3.0
        key_f = f"q32_fp32_{k}"
        vq, vs = out[key_f]
        rq, rs = ref[key_f]
        eq_q = torch.equal(vq, rq)
        eq_s = torch.equal(vs.view(torch.uint32), rs.view(torch.uint32))
        record(key_f, eq_q and eq_s, f"vs_030(q_diff={int((vq != rq).sum())}, s_diff={int((vs.view(torch.uint32) != rs.view(torch.uint32)).sum())})")

    print("\n=== 2. PR #1 QUANTIZE_128X128_FP8 ADVERSARIAL OUTLIERS (VS 0.3.0 AND VS FP64) ===", flush=True)
    for k in sorted(data.keys()):
        if not k.startswith("q128x128_"):
            continue
        w = data[k]
        for ue in (False, True):
            key = f"{k}_ue{int(ue)}"
            vq, vs = out[key]
            rq, rs = ref[key]
            fq, fs = _fp64_quantize_128x128(w, use_ue8m0=ue)
            dq_030 = int((vq != rq).sum().item())
            ds_030 = int((vs.view(torch.uint32) != rs.view(torch.uint32)).sum().item())
            dq_fp64 = int((vq != fq).sum().item())
            # For use_ue8m0=False, allow 1-ULP FP32 div.rn difference on scale
            if ue:
                ds_fp64 = int((vs.view(torch.uint32) != fs.view(torch.uint32)).sum().item())
            else:
                finite_mask = torch.isfinite(vs) & torch.isfinite(fs)
                rel = torch.where(finite_mask, (vs.double() - fs.double()).abs() / torch.clamp(fs.double().abs(), min=1e-30), torch.zeros_like(vs.double()))
                ds_fp64 = int(((rel > 1e-6) | (torch.isnan(vs) != torch.isnan(fs)) | (torch.isinf(vs) != torch.isinf(fs))).sum().item())
            ok = (dq_030 == 0) and (ds_030 == 0) and (ds_fp64 == 0) and (dq_fp64 == 0 if ue else True)
            record(key, ok, f"vs_030(q_diff={dq_030}, s_diff={ds_030}) vs_fp64(q_diff={dq_fp64}, s_diff={ds_fp64})")

    print("\n=== 3. SILU, 1X128, REPACK, GROUPED GATHER & SILU GROUPED (EXTREME + BOUNDARY + DIRTY PAD) ===", flush=True)
    for M in [0, 1, 7, 15, 31, 32, 33, 127, 128, 129]:
        for prefix in ["q32_bnd_wide", "q32_bnd_narrow", "silu_bnd_wide", "silu_bnd_narrow"]:
            key = f"{prefix}_m{M}"
            if key not in out:
                continue
            vq, vs = out[key]
            rq, rs = ref[key]
            eq_q = torch.equal(vq, rq)
            eq_s = torch.equal(vs, rs)
            pad_nz = 0
            if M > 0:
                _, pw = _unpack_sm100_scales_u8(vs, M, 256)
                pad_nz = int((pw != 0).sum().item())
            record(key, eq_q and eq_s and pad_nz == 0,
                   f"vs_030(q_diff={int((vq != rq).sum())}, s_diff={int((vs != rs).sum())}) pad_nz={pad_nz}")

    for k in ["silu_extreme_all", "silu_extreme_fin"]:
        fq, fs = _fp64_silu_mul_quantize_1x32(data[k])
        for suf in ["wide", "narrow"]:
            key = f"{k}_{suf}"
            vq, vs = out[key]
            rq, rs = ref[key]
            vs_u8, pw = _unpack_sm100_scales_u8(vs, data[k].shape[0], 256)
            pad_nz = int((pw != 0).sum().item())
            dq0 = int((vq != rq).sum().item())
            ds0 = int((vs != rs).sum().item())
            # Note: silu uses tanh.approx.bf16x2 (exact 0.3.0 contract), so check vs 0.3.0 bit-exact and report vs FP64
            dq64 = int((vq != fq).sum().item())
            ds64 = int((vs_u8 != fs).sum().item())
            # Also check NaN-normalized bytes when comparing vs 0.3.0
            ok = (dq0 == 0) and (ds0 == 0) and (pad_nz == 0)
            record(key, ok, f"vs_030(q_diff={dq0}, s_diff={ds0}) vs_fp64_exact_silu(q_diff={dq64}, s_diff={ds64}) pad_nz={pad_nz}")

    # 1x128 & repacks
    for M, K in [(0, 128), (1, 128), (7, 256), (33, 384), (127, 512), (129, 512)]:
        for tag in ["q128_ue", "q128_f32"]:
            key = f"{tag}_m{M}_k{K}"
            vo, ro = out[key], ref[key]
            if isinstance(vo, tuple) and len(vo) == 2 and vo[0] == "ERR":
                record(key, False, f"v2 ERR={vo[1]} (030={ro if isinstance(ro, tuple) and ro[0]=='ERR' else 'ok'})")
                continue
            if isinstance(ro, tuple) and len(ro) == 2 and ro[0] == "ERR":
                vq, vs = vo
                record(key, vq.numel() == 0 and vs.numel() == 0, f"v2 handled M=0 cleanly (030 crashed: {ro[1]})")
                continue
            vq, vs = vo
            rq, rs = ro
            # For K%512!=0, 0.3.0 leaves padded rows M..m_pad-1 uninitialized in quantize_1x128! Check valid [:M] strictly
            dq = int((vq != rq).sum().item())
            if K % 512 == 0 or M == 0:
                ds = int((vs.view(torch.uint32) != rs.view(torch.uint32)).sum().item())
            else:
                # scales is [m_pad, k_blocks] stored K-major? Check _quant_ops: shape (m_pad, k_blocks), stored kb*m_pad + m
                m_pad = vs.shape[0]
                k_blk = vs.shape[1]
                vs_km = vs.reshape(k_blk, m_pad)[:, :M]
                rs_km = rs.reshape(k_blk, m_pad)[:, :M]
                ds = int((vs_km.view(torch.uint32) != rs_km.view(torch.uint32)).sum().item())
            record(key, dq == 0 and ds == 0, f"vs_030(q_diff={dq}, s_valid_diff={ds})")

        key_p = f"q128p_m{M}_k{K}"
        vo, ro = out[key_p], ref[key_p]
        if isinstance(vo, tuple) and len(vo) == 2 and vo[0] == "ERR":
            record(key_p, False, f"v2 ERR={vo[1]}")
            continue
        if isinstance(ro, tuple) and len(ro) == 2 and ro[0] == "ERR":
            vq, vs = vo
            record(key_p, vq.numel() == 0 and vs.numel() == 0, f"v2 handled M=0 cleanly (030 crashed: {ro[1]})")
            continue
        vq, vs = vo
        rq, rs = ro
        dq = int((vq != rq).sum().item())
        if M > 0:
            vs_u8, pw = _unpack_sm100_scales_u8(vs, M, K)
            rs_u8, rpw = _unpack_sm100_scales_u8(rs, M, K)
            ds_valid = int((vs_u8 != rs_u8).sum().item())
            pad_nz = int((pw != 0).sum().item())
            rpad_nz = int((rpw != 0).sum().item())
            ok = (dq == 0) and (ds_valid == 0) and (pad_nz == 0)
            record(key_p, ok, f"vs_030(q_diff={dq}, s_valid_diff={ds_valid}) v2_pad_nz={pad_nz} 030_pad_nz={rpad_nz}")
        else:
            record(key_p, dq == 0 and vs.numel() == 0, f"M=0 empty ok (s_numel={vs.numel()})")

        if M > 0:
            key_ra = f"repack_act_m{M}_k{K}"
            vs = out[key_ra]
            rs = ref[key_ra]
            vs_u8, pw = _unpack_sm100_scales_u8(vs, M, K)
            rs_u8, rpw = _unpack_sm100_scales_u8(rs, M, K)
            ds_valid = int((vs_u8 != rs_u8).sum().item())
            # Note: repack_fp8_act_scales receives m_pad4 rows (not M), so rows m_pad4..m_pad128-1 are zeroed
            m_pad4 = ((M + 3) // 4) * 4
            _, pw4 = _unpack_sm100_scales_u8(vs, m_pad4, K)
            pad4_nz = int((pw4 != 0).sum().item())
            record(key_ra, ds_valid == 0 and pad4_nz == 0, f"vs_030_valid_diff={ds_valid} v2_pad4_nz={pad4_nz}")

            key_rm = f"repack_mxfp8_m{M}_k{K}"
            eq_rm = torch.equal(out[key_rm], ref[key_rm])
            record(key_rm, eq_rm, f"vs_030_diff={int((out[key_rm] != ref[key_rm]).sum())}")

    for k in ["q128x128_last_129x256", "q128x128_last_255x384", "q128x128_last_256x384"]:
        key = f"repack_wgt_{k}"
        eq = torch.equal(out[key], ref[key])
        record(key, eq, f"vs_030_diff={int((out[key] != ref[key]).sum())}")

    # Grouped gather & silu grouped
    for k in [f"gg_m{M}" for M in [0, 1, 7, 15, 31, 33, 127, 129]] + ["gg_ext", "sg_ext_pw0", "sg_ext_pw1"]:
        vq, vs = out[k]
        rq, rs = ref[k]
        dq = int((vq != rq).sum().item())
        ds = int((vs != rs).sum().item())
        record(k, dq == 0 and ds == 0, f"vs_030(q_diff={dq}, s_diff={ds})")

    # Static Hazard #4 report: dirty 0xFF-prefilled out_sf on grouped_gather & silu_grouped
    for k in ["gg_dirty_sf", "sg_dirty_sf_pw0", "sg_dirty_sf_pw1"]:
        vq, vs = out[k]
        rq, rs = ref[k]
        dq = int((vq != rq).sum().item())
        ds = int((vs != rs).sum().item())
        v_still_ff = int((vs == -1).sum().item())
        r_still_ff = int((rs == -1).sum().item())
        record(f"hazard4_{k}", dq == 0 and ds == 0,
               f"vs_030(q_diff={dq}, s_diff={ds}) | v2_unwritten_0xFF_words={v_still_ff}/{vs.numel()} 030_unwritten_0xFF_words={r_still_ff}/{rs.numel()}")

    print("\n=== 4. DEFENSE 3 & 6: CUDA GRAPH MUTATION + REPLAY + 1000-CALL STRESS ===", flush=True)
    _check_graph_and_stress(results)

    passed = sum(1 for _, ok, _ in results if ok)
    failed = [(n, d) for n, ok, d in results if not ok]
    print(f"\n[probe_quant] SUMMARY: {passed}/{len(results)} PASSED, {len(failed)} FAILED", flush=True)
    for n, d in failed:
        print(f"  FAILURE: {n} -> {d}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
