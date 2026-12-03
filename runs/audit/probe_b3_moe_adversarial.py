"""Independent Adversarial Dynamic Probe Auditor — Stage B3 MoE & Stage B2 Closure on B300 (sm_103).

Tests production `libfso_kernels_sm100.so` against BOTH:
  (1) Independent pure-FP64 / CPU-int64 reference implementations, AND
  (2) Reference `0.3.0` (`~/fish-scales-ops/python`, via --mode ref / --mode check).

Suites (run each under its own `~/bin/gpulock` so lock holds stay <= 60-90s):
  --suite moe_glue          Routing compact (small/cta/cluster8 across 32768), moe_combine
                            (non-pow2 K, topk 1..16, OOD, sentinel guards), grouped gather quant
                            (wide & narrow, use_ue8m0 T/F, 0xFF poison).
  --suite moe_gemm_edges    Sm100MoEFusedFc1Fc2Gemm lim=16 sEpi boundary (uniform + mixed skewed),
                            step=2 paired-draw boundary (around 14*148=2072, odd/even t1/t2),
                            duplicate expert IDs on same token, sentinel OOB & 0xFF poison guards,
                            and OOD / Extreme FP64 reference checks on fso.moe.layer.
  --suite moe_prefill_graph Sm100MoEPrefillGemm (128x128/192/256 plain+swiglu, compact+masked,
                            N%192!=0 & N%256!=0, odd expert counts), post-timing CUDA Graph
                            in-place mutation replay (50x across M=1..4096), and 1000-call stress
                            + alternating shapes + eager/graph interleaving leak check.
  --suite b2_regression     Closure verification of all Stage B2 confirmed findings on production
                            libfso_kernels_sm100.so: QOut (N%512!=0 + WAR 50x + graph), PeakGemm
                            NoSmem (N%32==16 OOB guard), Swap-AB _epi (hoisted bias, narrow-tile
                            SFB M>tile_n, Split-K K_tiles<S & K_tiles%S!=0, odd-offset bias),
                            and Router all-NaN / all--Inf INT32_MAX parity with 0.3.0.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import pathlib
import sys
import time
import traceback
from typing import Any

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PROD_SO = ROOT / "python" / "fish_scales_ops" / "_lib" / "libfso_kernels_sm100.so"
INT32_MAX = (1 << 31) - 1
INT32_MIN = -(1 << 31)


class AuditTracker:
    def __init__(self, suite_name: str):
        self.suite_name = suite_name
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def record(self, name: str, ok: bool, detail: str = "") -> bool:
        tag = "PASS" if ok else "FAIL"
        line = f"  [{tag}] {name}" + (f": {detail}" if detail else "")
        print(line, flush=True)
        if ok:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append(f"{name}: {detail}")
        return ok

    def summary(self) -> int:
        print(
            f"\n=== SUITE {self.suite_name} SUMMARY: {self.passed} PASS / {self.failed} FAIL ===",
            flush=True,
        )
        if self.failures:
            print("FAILURES:", flush=True)
            for f in self.failures:
                print(f"  - {f}", flush=True)
        return 0 if self.failed == 0 else 1


# =============================================================================
# Independent Pure CPU / FP64 Reference Helpers
# =============================================================================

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
    packed_cpu = packed_i32.detach().cpu().contiguous().reshape(-1)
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


def _dequant_mxfp8_2d_fp64(q_fp8: torch.Tensor, s_i32: torch.Tensor) -> torch.Tensor:
    """Exact FP64 dequantization of [R, K] float8_e4m3fn + SM100 1-D atom int32 scales."""
    R, K = int(q_fp8.shape[0]), int(q_fp8.shape[1])
    if R == 0:
        return torch.empty((0, K), dtype=torch.float64)
    s_u8, _ = _unpack_sm100_scales_u8(s_i32, R, K)
    b = s_u8.to(torch.int64)
    scale_f64 = torch.ldexp(torch.ones((R, K // 32), dtype=torch.float64), b - 127)
    scale_f64 = torch.where(b == 255, torch.full_like(scale_f64, float("nan")), scale_f64)
    q_f64 = q_fp8.detach().cpu().to(torch.float64).view(R, K // 32, 32)
    return (q_f64 * scale_f64.unsqueeze(-1)).view(R, K)


def _dequant_mxfp8_3d_fp64(w_fp8: torch.Tensor, sw_i32: torch.Tensor) -> torch.Tensor:
    """Exact FP64 dequantization of [G, N, K] float8_e4m3fn + SM100 [G, N*K/128] int32 scales."""
    G, N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1]), int(w_fp8.shape[2])
    sw_2d = sw_i32.detach().cpu().reshape(G, -1)
    out = torch.empty((G, N, K), dtype=torch.float64)
    for g in range(G):
        out[g] = _dequant_mxfp8_2d_fp64(w_fp8[g], sw_2d[g])
    return out


def _quantize_1x32_fp64_ref(
    x_f64: torch.Tensor,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure FP64 1x32 MXFP8 quantization matching CUDA PTX contract.

    Returns (q_u8 [R, K], s_u8 [R, K//32], deq_f64 [R, K]).
    """
    R, K = x_f64.shape
    if R == 0:
        return (
            torch.empty((0, K), dtype=torch.uint8),
            torch.empty((0, K // 32), dtype=torch.uint8),
            torch.empty((0, K), dtype=torch.float64),
        )
    xb = x_f64.view(R, K // 32, 32)
    ab = torch.abs(xb)
    # PTX max.f32 ignores NaN when paired with finite numbers (and floor 1e-10).
    ab_no_nan = torch.where(torch.isnan(ab), torch.full_like(ab, -1.0), ab)
    amax = torch.clamp(ab_no_nan.max(dim=-1).values, min=1e-10)
    is_inf = torch.isinf(amax)
    ratio = torch.where(is_inf, torch.ones_like(amax), amax / 448.0)

    if use_ue8m0:
        # Exact ceil_pow2(ratio): 2^e >= ratio
        mf, ei = torch.frexp(ratio)  # ratio = mf * 2^ei, mf in [0.5, 1.0)
        # If mf == 0.5, ratio == 2^(ei - 1), else ceil_pow2 is 2^ei
        exp = torch.where(mf == 0.5, ei - 1, ei)
        b_i64 = torch.clamp(exp + 127, 0, 254)
        b_i64 = torch.where(is_inf, torch.full_like(b_i64, 254), b_i64)
        s_u8 = b_i64.to(torch.uint8)
        scale_f64 = torch.ldexp(torch.ones_like(amax), b_i64 - 127)
        qscale_f64 = torch.ldexp(torch.ones_like(amax), 127 - b_i64)
    else:
        # Non-UE8M0 mode: e8m0_from_amax(..., use_ue8m0=0) computes q_raw = 448.0 / amax, scale = 1.0 / q_raw
        q_raw_f32 = (448.0 / amax.to(torch.float32))
        r_f32 = (1.0 / q_raw_f32)
        b_u32 = (r_f32.view(torch.int32).to(torch.int64) >> 23) & 0xFF
        b_u32 = torch.where(is_inf, torch.full_like(b_u32, 254), b_u32)
        s_u8 = b_u32.to(torch.uint8)
        scale_f64 = r_f32.to(torch.float64)
        qscale_f64 = q_raw_f32.to(torch.float64)

    scaled = (xb * qscale_f64.unsqueeze(-1)).to(torch.float32)
    # Match cvt.rn.satfinite.e4m3x2.f32: clamp non-NaN to [-448, 448], preserve NaN as 0x7F
    is_nan = torch.isnan(scaled)
    clamped = torch.where(is_nan, scaled, torch.clamp(scaled, -448.0, 448.0))
    q_fp8 = clamped.to(torch.float8_e4m3fn)
    q_u8 = q_fp8.view(torch.uint8)
    # Canonicalize NaN byte to 0x7F (matches PTX cvt.rn.satfinite.e4m3x2.f32)
    q_u8 = torch.where(is_nan, torch.full_like(q_u8, 0x7F), q_u8)
    q_fp8_c = q_u8.view(torch.float8_e4m3fn)
    deq_f64 = (q_fp8_c.to(torch.float64) * scale_f64.unsqueeze(-1)).view(R, K)
    return q_u8.view(R, K), s_u8, deq_f64


def _fp64_silu(x: torch.Tensor) -> torch.Tensor:
    # Exact FP64 SiLU = 0.5 * x * (1 + tanh(0.5 * x))
    hx = 0.5 * x
    return hx * (1.0 + torch.tanh(hx))


def _fp64_moe_layer_ref(
    x_bf16: torch.Tensor,
    w13_fp8: torch.Tensor,
    sw13_i32: torch.Tensor,
    w2_fp8: torch.Tensor,
    sw2_i32: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    w13_interleaved: bool = True,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent pure-FP64 reference for fso.moe.layer using exact MXFP8 quantization stages."""
    M, H = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if M == 0:
        return torch.empty((0, H), dtype=torch.bfloat16)
    E = int(w13_fp8.shape[0])
    I = int(w2_fp8.shape[2])
    topk = int(topk_ids.shape[1])

    # Stage 0: 1x32 MXFP8 quantize x in FP64 -> dequantize back to FP64
    _, _, x_deq = _quantize_1x32_fp64_ref(x_bf16.detach().cpu().to(torch.float64), use_ue8m0=True)

    ids_cpu = topk_ids.detach().cpu().to(torch.int64)
    w_cpu = topk_w.detach().cpu().to(torch.float64)
    sw13_2d = sw13_i32.detach().cpu().reshape(E, -1)
    sw2_2d = sw2_i32.detach().cpu().reshape(E, -1)

    # Group pairs by expert so we only dequantize active experts (fast on large E!)
    pairs_by_e: dict[int, list[tuple[int, int]]] = {}
    for t in range(M):
        for k_i in range(topk):
            eid = int(ids_cpu[t, k_i].item())
            if 0 <= eid < E:
                pairs_by_e.setdefault(eid, []).append((t, k_i))

    acc = torch.zeros((M, H), dtype=torch.float64)
    for eid, plist in pairs_by_e.items():
        toks = torch.tensor([p[0] for p in plist], dtype=torch.long)
        wts = torch.tensor([w_cpu[p[0], p[1]].item() for p in plist], dtype=torch.float64)

        w13_e = _dequant_mxfp8_2d_fp64(w13_fp8[eid], sw13_2d[eid])  # [2*I, H]
        w2_e = _dequant_mxfp8_2d_fp64(w2_fp8[eid], sw2_2d[eid])     # [H, I]

        x_e = x_deq[toks]  # [cnt, H]
        gu = x_e @ w13_e.t()  # [cnt, 2*I]
        if w13_interleaved:
            gate = gu[:, 0::2]
            up = gu[:, 1::2]
        else:
            gate = gu[:, :I]
            up = gu[:, I:]
        sw = _fp64_silu(gate) * up  # [cnt, I]
        _, _, dq_deq = _quantize_1x32_fp64_ref(sw, use_ue8m0=True)
        dn = (dq_deq @ w2_e.t()).to(torch.bfloat16).to(torch.float64)  # [cnt, H]
        for idx_p, (tok_i, _) in enumerate(plist):
            acc[tok_i] = acc[tok_i] + wts[idx_p] * dn[idx_p]

    if bias is not None:
        b_f64 = bias.detach().cpu().to(torch.float64)
        if bias_scale is not None:
            bs_f64 = bias_scale.detach().cpu().reshape(M, 1).to(torch.float64)
            acc = acc + b_f64 * bs_f64
        else:
            acc = acc + b_f64
    return acc.to(torch.bfloat16)


def _fp64_dense_ref(
    xa: torch.Tensor,
    wb: torch.Tensor,
    sa_i32: torch.Tensor,
    sb_i32: torch.Tensor,
    bias: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    act_kind: int = 0,
) -> torch.Tensor:
    A = _dequant_mxfp8_2d_fp64(xa, sa_i32)
    B = _dequant_mxfp8_2d_fp64(wb, sb_i32)
    Y = A @ B.t()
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
    Y_bf16 = _fp64_dense_ref(xa, wb, sa_i32, sb_i32, bias=bias, res=None, act_kind=act_kind)
    q_u8, s_u8, _ = _quantize_1x32_fp64_ref(Y_bf16.to(torch.float64), use_ue8m0=True)
    return q_u8, s_u8


def _err_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    g = got.detach().cpu().to(torch.float64)
    r = ref.detach().cpu().to(torch.float64)
    if g.numel() == 0 and r.numel() == 0:
        return {"max_abs": 0.0, "rel_l2": 0.0, "cos": 1.0, "nan_mis": 0, "inf_mis": 0, "exact": True}
    nan_g, nan_r = torch.isnan(g), torch.isnan(r)
    inf_g, inf_r = torch.isinf(g), torch.isinf(r)
    nan_mis = int((nan_g != nan_r).sum().item())
    inf_mis = int(((inf_g != inf_r) | (inf_g & (torch.sign(g) != torch.sign(r)))).sum().item())
    fin = (~nan_g) & (~nan_r) & (~inf_g) & (~inf_r)
    if fin.any():
        gf, rf = g[fin], r[fin]
        diff = (gf - rf).abs()
        max_abs = float(diff.max().item())
        rn = float(torch.linalg.vector_norm(rf).item())
        gn = float(torch.linalg.vector_norm(gf).item())
        dn = float(torch.linalg.vector_norm(diff).item())
        rel_l2 = dn / max(rn, 1e-12)
        cos = float((gf * rf).sum().item() / max(gn * rn, 1e-30)) if (gn > 0 and rn > 0) else (1.0 if dn == 0 else 0.0)
    else:
        max_abs, rel_l2, cos = 0.0, 0.0, 1.0
    exact = (nan_mis == 0) and (inf_mis == 0) and (max_abs == 0.0)
    return {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos, "nan_mis": nan_mis, "inf_mis": inf_mis, "exact": exact}


def _py_ref_compact(
    topk_ids_cpu: torch.Tensor,
    G: int,
    num_blocks: int,
    with_slots: bool,
    with_tiles: bool,
) -> dict[str, torch.Tensor]:
    """Independent pure-CPU int64 reference for SM100 moe_build_routing_compact."""
    flat = topk_ids_cpu.reshape(-1).to(torch.int64).tolist()
    counts = [0] * G
    for eid in flat:
        if 0 <= eid < G:
            counts[eid] += 1

    masked_m = torch.tensor(counts, dtype=torch.int32)
    blk0_list = []
    b = 0
    for c in counts:
        blk0_list.append(b)
        b += (c + 127) // 128
    blk0_list.append(b)
    blk0 = torch.tensor(blk0_list, dtype=torch.int32)
    ref: dict[str, torch.Tensor] = {"masked_m": masked_m, "blk0": blk0}

    if with_slots:
        active_experts = [e for e, c in enumerate(counts) if c > 0]
        s2e = active_experts + [-1] * (G - len(active_experts))
        ref["slot_to_expert"] = torch.tensor(s2e, dtype=torch.int32)

        sched_len = 2 + 2 * G + (num_blocks if with_tiles else 0)
        sched = [0] * sched_len
        for idx, e in enumerate(active_experts):
            c_clamp = min(counts[e], 0xFFFF)
            u32 = e | (c_clamp << 16)
            i32 = u32 - (1 << 32) if u32 >= (1 << 31) else u32
            sched[2 + G + idx] = i32
        for idx in range(len(active_experts), G):
            sched[2 + G + idx] = -1
        if with_tiles:
            blk_base = 2 + 2 * G
            for e, c in enumerate(counts):
                nb = (c + 127) // 128
                for bl in range(nb):
                    rem = c - bl * 128
                    h = 2 if rem > 64 else 1
                    sched[blk_base + blk0_list[e] + bl] = h << 20
        ref["slot_sched_used"] = torch.tensor(sched[: 2 + 2 * G + (b if with_tiles else 0)], dtype=torch.int32)

    if with_tiles:
        pairs = len(flat)
        tiles_cap = max(1, (pairs + 63 * min(G, pairs)) // 64)
        tiles = []
        for e, c in enumerate(counts):
            nt = (c + 63) // 64
            for k in range(nt):
                rr = min(64, c - k * 64)
                packed = ((blk0_list[e] << 1) + k) | (e << 14) | ((rr - 1) << 24)
                tiles.append(packed)
        total_tiles = min(len(tiles), tiles_cap)
        tiles_padded = tiles[:tiles_cap] + [-1] * max(0, tiles_cap - len(tiles)) + [total_tiles]
        ref["slot_tiles"] = torch.tensor(tiles_padded, dtype=torch.int32)
    return ref


def _check_compact_bijection(
    topk_ids_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor | None,
    G: int,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    s2f: torch.Tensor,
    row_map: torch.Tensor,
    wslot: torch.Tensor,
) -> tuple[bool, str]:
    M, topk = topk_ids_cpu.shape
    flat_ids = topk_ids_cpu.reshape(-1).to(torch.int64)
    s2f_c = s2f.detach().cpu().reshape(-1).to(torch.int64)
    mm_c = masked_m.detach().cpu().to(torch.int64)
    b0_c = blk0.detach().cpu().to(torch.int64)

    valid = (flat_ids >= 0) & (flat_ids < G)
    if (~valid).any():
        bad_inv = int((s2f_c[~valid] != -1).sum().item())
        if bad_inv > 0:
            return False, f"{bad_inv} invalid pairs did not get slot=-1"

    if valid.any():
        v_idx = torch.nonzero(valid, as_tuple=False).reshape(-1)
        v_eid = flat_ids[v_idx]
        v_slot = s2f_c[v_idx]
        lo = b0_c[v_eid] * 128
        hi = lo + mm_c[v_eid]
        if bool(((v_slot < lo) | (v_slot >= hi)).any().item()):
            return False, "assigned slot out of [blk0[e]*128, blk0[e]*128 + masked_m[e])"
        # Check uniqueness of slots across ALL valid pairs (exact bijection!)
        uniq = torch.unique(v_slot)
        if uniq.numel() != v_slot.numel():
            return False, f"duplicate slots assigned: {v_slot.numel()} valid pairs -> {uniq.numel()} unique slots"
        if int(mm_c.sum().item()) != int(v_slot.numel()):
            return False, f"sum(masked_m)={int(mm_c.sum().item())} != valid pairs {int(v_slot.numel())}"
        if row_map.numel() > 0:
            rm_c = row_map.detach().cpu().to(torch.int64)
            expected_tok = v_idx // topk
            bad_rm = int((rm_c[v_slot] != expected_tok).sum().item())
            if bad_rm > 0:
                return False, f"row_map mismatch on {bad_rm} slots"
        if wslot.numel() > 0 and topk_w_cpu is not None:
            ws_c = wslot.detach().cpu()
            tw_c = topk_w_cpu.reshape(-1)
            bad_w = int((ws_c[v_slot].view(torch.int32) != tw_c[v_idx].view(torch.int32)).sum().item())
            if bad_w > 0:
                return False, f"weight_of_slot bit mismatch on {bad_w} slots"
    else:
        if int(mm_c.sum().item()) != 0:
            return False, f"all-invalid input gave sum(masked_m)={int(mm_c.sum().item())}"
    return True, f"bijection_ok(valid={int(valid.sum().item())})"


# =============================================================================
# SUITE 1: moe_glue (Routing Compact + Combine + Grouped Gather Quant)
# =============================================================================

def _make_suite1_routing_cases(device: str = "cuda") -> list[tuple[str, torch.Tensor, int, torch.Tensor, bool]]:
    """Return list of (name, topk_ids, E, topk_w, with_tiles)."""
    g = torch.Generator(device=device).manual_seed(202612031)
    cases = []

    # 1a. pairs across small (<=128), CTA (129..4096), cluster8 (>4096), and 32768 reg-cache overflow!
    for M in (0, 1, 16, 17, 512, 513, 4095, 4096, 4097, 8192):
        for E in (1, 2, 7, 64, 128, 256):
            # Keep total fast while hitting every requested (M, E) combination cleanly
            if M in (4095, 4097) and E not in (7, 128, 256):
                continue
            if M in (17, 512, 513) and E not in (2, 128):
                continue
            topk = 8
            if M == 0:
                ids = torch.empty((0, topk), dtype=torch.int32, device=device)
                w = torch.empty((0, topk), dtype=torch.float32, device=device)
            else:
                ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device=device, generator=g)
                w = torch.rand((M, topk), dtype=torch.float32, device=device, generator=g)
            # Test with_tiles=False for M<=16 (hits small path!) and with_tiles=True for all
            if M <= 16:
                cases.append((f"grid_small_M{M}_E{E}_k8", ids, E, w, False))
            cases.append((f"grid_tiles_M{M}_E{E}_k8", ids, E, w, True))

    # 1b. Extreme routing: all -1, all E, INT32_MAX, INT32_MIN, mixed valid/invalid
    for M, E in [(16, 64), (64, 128), (1024, 256), (4097, 128)]:
        topk = 8
        w = torch.rand((M, topk), dtype=torch.float32, device=device, generator=g)
        cases.append((f"all_neg1_M{M}_E{E}", torch.full((M, topk), -1, dtype=torch.int32, device=device), E, w, M > 16))
        cases.append((f"all_E_M{M}_E{E}", torch.full((M, topk), E, dtype=torch.int32, device=device), E, w, M > 16))
        cases.append((f"all_I32MAX_M{M}_E{E}", torch.full((M, topk), INT32_MAX, dtype=torch.int32, device=device), E, w, M > 16))
        cases.append((f"all_I32MIN_M{M}_E{E}", torch.full((M, topk), INT32_MIN, dtype=torch.int32, device=device), E, w, M > 16))
        mix = torch.randint(0, E, (M, topk), dtype=torch.int32, device=device, generator=g)
        mix[:, 0] = -1
        mix[:, 1] = E
        mix[:, 2] = INT32_MAX
        mix[:, 3] = INT32_MIN
        mix[::3, 4] = -999999
        mix[1::3, 5] = E + 12345
        cases.append((f"mixed_inv_M{M}_E{E}", mix, E, w, M > 16))

    # 1c. Single hot expert around 32767, 32768, 32769, 65535, 65536!
    for target_cnt in (32767, 32768, 32769, 65535, 65536):
        M = (target_cnt + 7) // 8
        E = 128
        ids = torch.full((M * 8,), -1, dtype=torch.int32, device=device)
        ids[:target_cnt] = 37  # arbitrary hot expert
        ids = ids.view(M, 8).contiguous()
        w = torch.rand((M, 8), dtype=torch.float32, device=device, generator=g)
        cases.append((f"hot_cnt{target_cnt}_E{E}", ids, E, w, True))

    # 1d. Duplicate expert IDs on same token (all 8 same, and paired duplicates)
    for M, E in [(16, 64), (513, 128), (4097, 256)]:
        base = torch.randint(0, E, (M, 1), dtype=torch.int32, device=device, generator=g)
        dup_all = base.expand(M, 8).contiguous()
        w = torch.rand((M, 8), dtype=torch.float32, device=device, generator=g)
        cases.append((f"dup_all8_M{M}_E{E}", dup_all, E, w, M > 16))
        p4 = torch.randint(0, E, (M, 4), dtype=torch.int32, device=device, generator=g)
        dup_pair = torch.cat([p4, p4], dim=1).contiguous()
        cases.append((f"dup_pair_M{M}_E{E}", dup_pair, E, w, M > 16))

    return cases


def _run_suite_moe_glue(mode: str, ref_path: str | None) -> int:
    import fish_scales_ops.compat as compat
    tr = AuditTracker(f"moe_glue({mode})")
    ref_out: dict[str, Any] = {}
    ref_in: dict[str, Any] = torch.load(ref_path, map_location="cpu") if (mode == "check" and ref_path and os.path.exists(ref_path)) else {}

    # -------------------------------------------------------------------------
    # 1. moe_build_routing_compact
    # -------------------------------------------------------------------------
    print("\n--- [1.1] moe_build_routing_compact (small / CTA / cluster8 + 32768 + extreme) ---", flush=True)
    rcases = _make_suite1_routing_cases("cuda")
    for name, ids, E, w, with_tiles in rcases:
        M, topk = int(ids.shape[0]), int(ids.shape[1])
        pairs = M * topk
        num_blocks = max(1, (pairs + 127 * min(E, pairs)) // 128)
        # Pre-poison allocator so any uninitialized output leaks immediately
        poison = torch.full((max(1024, (num_blocks * 128 + E * 4) * 4),), 0xA5, dtype=torch.uint8, device="cuda")
        del poison
        try:
            res = compat.moe_build_routing_compact(
                ids, E, num_blocks,
                with_slots=True, with_row_map=True, topk_w=w,
                problem_shapes_for=[(256, 512), (512, 128)],
                with_tiles=with_tiles,
            )
            torch.cuda.synchronize()
        except Exception as e:
            tr.record(f"routing_{name}", False, f"CRASH: {e}")
            continue

        masked_m, blk0, s2f, s2e, ps, ptrs, rm, ws, sched, tiles = res
        if mode == "ref":
            b_live = int(blk0[E].item())
            used_sched = sched[: 2 + 2 * E + (b_live if with_tiles else 0)].cpu()
            ref_out[f"routing_{name}"] = {
                "masked_m": masked_m.cpu(),
                "blk0": blk0.cpu(),
                "s2e": s2e.cpu(),
                "sched_used": used_sched,
                "tiles": tiles.cpu(),
                "ps": ps.cpu(),
            }
            tr.record(f"routing_{name}", True, f"0.3.0 ref saved (pairs={pairs}, live_blks={b_live})")
            continue

        # Pure CPU int64 reference check
        py_ref = _py_ref_compact(ids.cpu(), E, num_blocks, with_slots=True, with_tiles=with_tiles)
        ok_mm = torch.equal(masked_m.cpu(), py_ref["masked_m"])
        ok_b0 = torch.equal(blk0.cpu(), py_ref["blk0"])
        ok_s2e = torch.equal(s2e.cpu(), py_ref["slot_to_expert"])
        b_live = int(py_ref["blk0"][E].item())
        sched_used = sched[: 2 + 2 * E + (b_live if with_tiles else 0)].cpu()
        ok_sched = torch.equal(sched_used, py_ref["slot_sched_used"])
        ok_tiles = True if not with_tiles else torch.equal(tiles.cpu(), py_ref["slot_tiles"])
        ok_bij, bij_msg = _check_compact_bijection(ids.cpu(), w.cpu(), E, masked_m, blk0, s2f, rm, ws)
        # Problem shapes check
        ps_cpu = ps.cpu()
        ok_ps = (
            torch.equal(ps_cpu[0, :, 0], py_ref["masked_m"])
            and bool((ps_cpu[0, :, 1] == 256).all().item())
            and bool((ps_cpu[0, :, 2] == 512).all().item())
            and torch.equal(ps_cpu[1, :, 0], py_ref["masked_m"])
            and bool((ps_cpu[1, :, 1] == 512).all().item())
            and bool((ps_cpu[1, :, 2] == 128).all().item())
        )
        ok_030 = True
        d030 = ""
        if f"routing_{name}" in ref_in:
            r0 = ref_in[f"routing_{name}"]
            ok_030 = (
                torch.equal(masked_m.cpu(), r0["masked_m"])
                and torch.equal(blk0.cpu(), r0["blk0"])
                and torch.equal(s2e.cpu(), r0["s2e"])
                and torch.equal(sched_used, r0["sched_used"])
                and torch.equal(tiles.cpu(), r0["tiles"])
                and torch.equal(ps_cpu, r0["ps"])
            )
            if not ok_030:
                d030 = " [DIFF vs 0.3.0!]"
        ok = ok_mm and ok_b0 and ok_s2e and ok_sched and ok_tiles and ok_bij and ok_ps and ok_030
        extra_note = ""
        if name.startswith("hot_cnt"):
            packed_val = int(sched_used[2 + E].item())
            extra_note = f" sched_fact={packed_val} (neg={packed_val < 0})"
        tr.record(
            f"routing_{name}",
            ok,
            f"mm={ok_mm} b0={ok_b0} s2e={ok_s2e} sched={ok_sched} tiles={ok_tiles} ps={ok_ps} {bij_msg}{d030}{extra_note}",
        )

    # 1.1b CUDA Graph in-place mutation replay on routing compact (small, CTA, cluster8)
    if mode == "check":
        print("\n--- [1.1b] moe_build_routing_compact CUDA Graph mutation replay (small/CTA/cluster8) ---", flush=True)
        for label, M, E, with_tiles in [("small_M16", 16, 64, False), ("cta_M256", 256, 128, True), ("cluster8_M4097", 4097, 256, True)]:
            topk = 8
            nb = max(1, (M * topk + 127 * min(E, M * topk)) // 128)
            g = torch.Generator(device="cuda").manual_seed(9001 + M)
            ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device="cuda", generator=g)
            tw = torch.rand((M, topk), dtype=torch.float32, device="cuda", generator=g)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _ = compat.moe_build_routing_compact(ids, E, nb, with_slots=True, with_row_map=True, topk_w=tw, with_tiles=with_tiles)
            torch.cuda.current_stream().wait_stream(s)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                out_g = compat.moe_build_routing_compact(ids, E, nb, with_slots=True, with_row_map=True, topk_w=tw, with_tiles=with_tiles)
            all_ok = True
            fail_msg = ""
            for step in range(10):
                if step == 0:
                    ids.fill_(-1)
                elif step == 1:
                    ids.fill_(E - 1)
                elif step == 2:
                    ids.fill_(0)
                else:
                    ids.copy_(torch.randint(-2, E + 2, (M, topk), dtype=torch.int32, device="cuda", generator=g))
                tw.copy_(torch.rand((M, topk), dtype=torch.float32, device="cuda", generator=g))
                with torch.cuda.stream(s):
                    cg.replay()
                s.synchronize()
                mm, b0, s2f, s2e, _, _, rm, ws, sched, tiles = out_g
                py_ref = _py_ref_compact(ids.cpu(), E, nb, with_slots=True, with_tiles=with_tiles)
                b_live = int(py_ref["blk0"][E].item())
                ok_b, msg_b = _check_compact_bijection(ids.cpu(), tw.cpu(), E, mm, b0, s2f, rm, ws)
                if not (
                    torch.equal(mm.cpu(), py_ref["masked_m"])
                    and torch.equal(b0.cpu(), py_ref["blk0"])
                    and torch.equal(s2e.cpu(), py_ref["slot_to_expert"])
                    and torch.equal(sched[: 2 + 2 * E + (b_live if with_tiles else 0)].cpu(), py_ref["slot_sched_used"])
                    and (not with_tiles or torch.equal(tiles.cpu(), py_ref["slot_tiles"]))
                    and ok_b
                ):
                    all_ok = False
                    fail_msg = f"step={step} {msg_b}"
                    break
            tr.record(f"routing_graph_mut_{label}", all_ok, "10/10 mutated replays exact" if all_ok else fail_msg)

    # -------------------------------------------------------------------------
    # 2. moe_combine (non-pow2 K, topk 1..16, M 0..1024, OOD, sentinel guard)
    # -------------------------------------------------------------------------
    print("\n--- [1.2] moe_combine (non-pow2 K, topk 1..16, extreme values, sentinel guard) ---", flush=True)
    g_c = torch.Generator(device="cuda").manual_seed(202612032)
    combine_shapes: list[tuple[str, int, int, int, bool, bool]] = []
    # Sweep ALL requested non-power-of-2 K (plus 4096 for tiles_per_tok==8 branch!)
    for K in (128, 256, 384, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 7168):
        combine_shapes.append((f"K{K}_M17_k8", 17, K, 8, True, True))
    # Sweep ALL requested topk and M
    for topk in (1, 2, 3, 4, 7, 8, 9, 16):
        combine_shapes.append((f"topk{topk}_M64_K1280", 64, 1280, topk, True, False))
    for M in (0, 1, 7, 17, 64, 1024):
        combine_shapes.append((f"M{M}_K2560_k8", M, 2560, 8, False, False))

    for cname, M, K, topk, use_bias, use_bscale in combine_shapes:
        R = max(16, M * topk + 32)
        dn = torch.randn((R, K), dtype=torch.bfloat16, device="cuda", generator=g_c) * 2.5
        if M == 0:
            sof = torch.empty((0,), dtype=torch.int32, device="cuda")
            tw = torch.empty((0, topk), dtype=torch.float32, device="cuda")
        else:
            sof = torch.randint(0, R, (M * topk,), dtype=torch.int32, device="cuda", generator=g_c)
            # Inject some -1 invalid slots
            sof[:: max(1, topk + 1)] = -1
            tw = torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=g_c)
        bias = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=g_c) if (use_bias and M > 0) else None
        bscale = torch.randn((M,), dtype=torch.float32, device="cuda", generator=g_c) if (use_bias and use_bscale and M > 0) else None

        # Poison out buffer + 4 sentinel guard rows past M!
        guard_rows = 4
        out_full = torch.empty((M + guard_rows, K), dtype=torch.bfloat16, device="cuda")
        out_full.view(torch.uint16).fill_(0xA5A5)
        out_view = out_full[:M]
        try:
            y = compat.moe_combine(dn.view(1, R, K), sof, tw, bias=bias, bias_scale=bscale, out=out_view if M > 0 else None)
            torch.cuda.synchronize()
        except Exception as e:
            tr.record(f"combine_{cname}", False, f"CRASH: {e}")
            continue

        if mode == "ref":
            ref_out[f"combine_{cname}"] = y.cpu()
            tr.record(f"combine_{cname}", True, "0.3.0 ref saved")
            continue

        guard_bad = 0 if M == 0 else int((out_full[M:].view(torch.uint16) != 0xA5A5).sum().item())
        # Independent FP64 reference
        if M == 0:
            y_ref = torch.empty((0, K), dtype=torch.bfloat16)
        else:
            dn_f64 = dn.cpu().to(torch.float64)
            sof_c = sof.cpu().view(M, topk).to(torch.int64)
            tw_f64 = tw.cpu().to(torch.float64)
            acc = torch.zeros((M, K), dtype=torch.float64)
            for j in range(topk):
                s_j = sof_c[:, j]
                valid = s_j >= 0
                if valid.any():
                    acc[valid] += tw_f64[valid, j : j + 1] * dn_f64[s_j[valid]]
            if bias is not None:
                bf = bias.cpu().to(torch.float64)
                if bscale is not None:
                    acc += bf * bscale.cpu().to(torch.float64).unsqueeze(1)
                else:
                    acc += bf
            y_ref = acc.to(torch.bfloat16)

        m_f64 = _err_metrics(y, y_ref)
        # Allow <= 1 BF16 ULP between FP32 FMA order and FP64 sum
        ok_f64 = (m_f64["nan_mis"] == 0 and m_f64["inf_mis"] == 0 and m_f64["rel_l2"] <= 1e-2)
        ok_030 = True
        d030 = ""
        if f"combine_{cname}" in ref_in:
            r0 = ref_in[f"combine_{cname}"]
            # Exact bit match vs 0.3.0!
            diff0 = int((y.cpu().view(torch.uint16) != r0.view(torch.uint16)).sum().item())
            if diff0 != 0:
                m0 = _err_metrics(y, r0)
                ok_030 = m0["max_abs"] == 0.0 and m0["nan_mis"] == 0 and m0["inf_mis"] == 0
                d030 = f" vs030_bits={diff0}(max={m0['max_abs']:.3e})"
        tr.record(
            f"combine_{cname}",
            ok_f64 and ok_030 and guard_bad == 0,
            f"rel_f64={m_f64['rel_l2']:.3e} max={m_f64['max_abs']:.3e} guard_bad={guard_bad}{d030}",
        )

    # 1.2b Extreme OOD values in moe_combine: +-65504, +-1e-20, -0.0, NaN, +-Inf, zero weights, all -1
    for topk_e in (3, 8):
        M_e, K_e = 9, 1280
        R_e = M_e * topk_e
        dn_e = torch.zeros((R_e, K_e), dtype=torch.bfloat16, device="cuda")
        # Row patterns per token
        dn_e[0:topk_e] = 65504.0
        dn_e[topk_e : 2 * topk_e] = -65504.0
        dn_e[2 * topk_e : 3 * topk_e] = 1e-20
        dn_e[3 * topk_e : 4 * topk_e] = -1e-20
        dn_e[4 * topk_e : 5 * topk_e] = -0.0
        dn_e[5 * topk_e : 6 * topk_e] = float("nan")
        dn_e[6 * topk_e : 7 * topk_e] = float("inf")
        dn_e[7 * topk_e : 8 * topk_e] = float("-inf")
        dn_e[8 * topk_e : 9 * topk_e] = 3.5  # valid normal row right after Inf/NaN!

        sof_e = torch.arange(R_e, dtype=torch.int32, device="cuda")
        tw_e = torch.full((M_e, topk_e), 1.0 / topk_e, dtype=torch.float32, device="cuda")
        tw_e[0] = 0.0  # zero weight on +65504 -> must be 0.0
        tw_e[1] = 0.5  # sum of -65504*0.5
        sof_e[8 * topk_e :] = -1  # all -1 on row 8 -> must be exact 0.0 (even though out poisoned with NaN!)
        out_p = torch.full((M_e + 2, K_e), float("nan"), dtype=torch.bfloat16, device="cuda")
        y_e = compat.moe_combine(dn_e.view(1, R_e, K_e), sof_e, tw_e, out=out_p[:M_e])
        torch.cuda.synchronize()
        if mode == "ref":
            ref_out[f"combine_ood_k{topk_e}"] = y_e.cpu()
            tr.record(f"combine_ood_k{topk_e}", True, "0.3.0 ref saved")
        else:
            guard_nan = int(torch.isnan(out_p[M_e:]).sum().item())
            guard_ok = guard_nan == 2 * K_e
            yc = y_e.cpu()
            # Row 0: 0 * 65504 == 0
            r0_ok = bool((yc[0] == 0).all().item())
            # Row 2, 3: finite small
            r2_ok = bool(torch.isfinite(yc[2]).all().item() and torch.isfinite(yc[3]).all().item())
            # Row 4: -0.0 * w -> 0.0
            r4_ok = bool((yc[4] == 0).all().item())
            # Row 5: NaN stays NaN, does NOT bleed into row 4 or row 8
            r5_ok = bool(torch.isnan(yc[5]).all().item())
            # Row 6, 7: +Inf / -Inf
            r6_ok = bool((torch.isinf(yc[6]) & (yc[6] > 0)).all().item())
            r7_ok = bool((torch.isinf(yc[7]) & (yc[7] < 0)).all().item())
            # Row 8: all -1 slots -> exact 0.0 (overwrote NaN poison!)
            r8_ok = bool((yc[8] == 0).all().item())
            ok_030 = True
            if f"combine_ood_k{topk_e}" in ref_in:
                r0_ref = ref_in[f"combine_ood_k{topk_e}"]
                m0 = _err_metrics(yc, r0_ref)
                ok_030 = m0["exact"]
            tr.record(
                f"combine_ood_k{topk_e}",
                r0_ok and r2_ok and r4_ok and r5_ok and r6_ok and r7_ok and r8_ok and guard_ok and ok_030,
                f"r0={r0_ok} r23={r2_ok} r4={r4_ok} r5_nan={r5_ok} r6_pinf={r6_ok} r7_ninf={r7_ok} r8_allm1={r8_ok} guard={guard_ok} vs030={ok_030}",
            )

    # -------------------------------------------------------------------------
    # 3. quantize_1x32_grouped_gather (wide & narrow, use_ue8m0 T/F, 0xFF poison)
    # -------------------------------------------------------------------------
    print("\n--- [1.3] quantize_1x32_grouped_gather (wide & narrow, 0xFF poison, FP64 + 0.3.0) ---", flush=True)
    g_q = torch.Generator(device="cuda").manual_seed(202612033)
    q_cases: list[tuple[str, int, int, int, int, bool, bool]] = []
    # (name, num_groups, topk, K, M, use_ue8m0, force_8b_narrow)
    for K in (128, 256, 384, 768, 1280, 2048, 2560):
        q_cases.append((f"wide_G1_k8_K{K}_M64", 1, 8, K, 64, True, False))
    for G in (1, 2, 8, 128):
        for topk in (1, 4, 8):
            if (G == 1 and topk == 8) or (G == 128 and topk == 4):
                continue
            q_cases.append((f"wide_G{G}_k{topk}_K768_M64", G, topk, 768, 64, True, False))
    for M in (0, 1, 7, 64, 512):
        q_cases.append((f"wide_G8_k8_K1280_M{M}", 8, 8, 1280, M, True, False))
        # Narrow path via use_ue8m0=False AND via 8B-only aligned x with use_ue8m0=True!
        q_cases.append((f"narrow_noue_G2_k4_K384_M{M}", 2, 4, 384, M, False, False))
        if M > 0:
            q_cases.append((f"narrow_8B_G1_k8_K1280_M{M}", 1, 8, 1280, M, True, True))

    for qname, G, topk, K, M, use_ue8m0, force_8b in q_cases:
        min_per_g = (M * topk + G - 1) // G if M > 0 else 4
        m_cap = max(4, ((M * topk + 127) // 128) * 128) if G == 1 else max(4, ((max(M, min_per_g) + 3) // 4) * 4)
        if M == 0:
            x = torch.empty((0, K), dtype=torch.bfloat16, device="cuda")
            sof = torch.empty((0,), dtype=torch.int32, device="cuda")
        else:
            if force_8b:
                # 8-byte aligned (ptr % 16 == 8) -> forces narrow kernel even with use_ue8m0=True!
                buf = torch.randn((M * K + 4,), dtype=torch.bfloat16, device="cuda", generator=g_q) * 5.0
                x = buf[4 : 4 + M * K].view(M, K)
                assert x.data_ptr() % 16 == 8
            else:
                x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=g_q) * 5.0
                if M >= 7:
                    x[0, :32] = 0.0
                    x[1, :32] = 65504.0
                    x[2, :32] = 1e-20
                    x[3, :32] = -0.0
            # Build collision-free slots in [0, G * m_cap), with some -1 invalid slots
            total_slots = G * m_cap
            perm = torch.randperm(total_slots, dtype=torch.int32, device="cuda", generator=g_q)
            sof = perm[: M * topk].contiguous()
            sof[:: max(1, topk + 2)] = -1

        kp = K // 128
        m_pad128 = ((m_cap + 127) // 128) * 128
        # Pre-fill out_fp8 and out_sf with 0xFF poison!
        xq_out = torch.empty((G, m_cap, K), dtype=torch.float8_e4m3fn, device="cuda")
        xq_out.view(torch.uint8).fill_(0xFF)
        sf_out = torch.full((G, m_pad128 * kp), -1, dtype=torch.int32, device="cuda")

        try:
            torch.ops.fish_scales_ops.quantize_1x32_grouped_gather_out(
                x, sof, topk, G, m_cap, use_ue8m0, xq_out, sf_out
            )
            # Also test allocating API for use_ue8m0=True (checks zeroed dead/padded scales!)
            xq_alloc, sf_alloc = (None, None)
            if use_ue8m0 and not force_8b:
                poison = torch.full((G * m_pad128 * kp,), -1, dtype=torch.int32, device="cuda")
                del poison
                xq_alloc, sf_alloc = torch.ops.fish_scales_ops.quantize_1x32_grouped_gather(
                    x, sof, topk, G, m_cap, True
                )
            torch.cuda.synchronize()
        except Exception as e:
            tr.record(f"qgather_{qname}", False, f"CRASH: {e}")
            continue

        if mode == "ref":
            # Save only active rows to keep ref file tiny
            sof_c = sof.cpu()
            act = sof_c >= 0
            act_slots = sof_c[act].to(torch.long)
            xq_flat = xq_out.cpu().view(G * m_cap, K).view(torch.uint8)
            ref_out[f"qgather_{qname}"] = {
                "act_q": xq_flat[act_slots] if act_slots.numel() > 0 else torch.empty((0, K), dtype=torch.uint8),
                "sf": sf_out.cpu(),
            }
            tr.record(f"qgather_{qname}", True, "0.3.0 ref saved")
            continue

        # Pure FP64 reference on active slots
        q_ref_u8, s_ref_u8, _ = _quantize_1x32_fp64_ref(x.cpu().to(torch.float64), use_ue8m0=use_ue8m0)
        sof_c = sof.cpu()
        xq_flat = xq_out.cpu().view(G * m_cap, K).view(torch.uint8)
        sf_cpu = sf_out.cpu()
        q_diffs = 0
        s_diffs = 0
        active_set: set[tuple[int, int]] = set()
        for p_i in range(int(sof_c.numel())):
            sl = int(sof_c[p_i].item())
            if sl < 0:
                continue
            tok = p_i // topk
            g_i = sl // m_cap
            r_i = sl - g_i * m_cap
            active_set.add((g_i, r_i))
            q_diffs += int((xq_flat[sl] != q_ref_u8[tok]).sum().item())
            # Unpack SM100 atom scale word for (g_i, r_i)
            for kp_i in range(kp):
                w_idx = int(_sm100_atom_word_index_cpu(torch.tensor(r_i), torch.tensor(kp_i), kp).item())
                got_w = int(sf_cpu[g_i, w_idx].item()) & 0xFFFFFFFF
                b0, b1, b2, b3 = (
                    int(s_ref_u8[tok, kp_i * 4 + 0].item()),
                    int(s_ref_u8[tok, kp_i * 4 + 1].item()),
                    int(s_ref_u8[tok, kp_i * 4 + 2].item()),
                    int(s_ref_u8[tok, kp_i * 4 + 3].item()),
                )
                exp_w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                if got_w != exp_w:
                    s_diffs += 1

        # Count dead/padded scale words in `_out` (expected to stay 0xFFFFFFFF) vs `alloc` (MUST be 0!)
        total_sf_words = G * m_pad128 * kp
        dead_out_dirty = int((sf_cpu == -1).sum().item())
        alloc_dead_nz = 0
        if sf_alloc is not None:
            sfa_c = sf_alloc.cpu()
            # Zero out active slots in a copy and check everything else is strictly 0!
            sfa_dead = sfa_c.clone()
            for g_i, r_i in active_set:
                for kp_i in range(kp):
                    w_idx = int(_sm100_atom_word_index_cpu(torch.tensor(r_i), torch.tensor(kp_i), kp).item())
                    sfa_dead[g_i, w_idx] = 0
            alloc_dead_nz = int((sfa_dead != 0).sum().item())

        ok_030 = True
        d030 = ""
        if f"qgather_{qname}" in ref_in:
            r0 = ref_in[f"qgather_{qname}"]
            act_slots = sof_c[sof_c >= 0].to(torch.long)
            got_act = xq_flat[act_slots] if act_slots.numel() > 0 else torch.empty((0, K), dtype=torch.uint8)
            qd0 = int((got_act != r0["act_q"]).sum().item())
            sd0 = int((sf_cpu != r0["sf"]).sum().item())
            ok_030 = (qd0 == 0 and sd0 == 0)
            if not ok_030:
                d030 = f" vs030(q={qd0},s={sd0})"

        ok = (q_diffs == 0 and s_diffs == 0 and alloc_dead_nz == 0 and ok_030)
        tr.record(
            f"qgather_{qname}",
            ok,
            f"q_diff={q_diffs} s_diff={s_diffs} alloc_dead_nz={alloc_dead_nz} out_poison_left={dead_out_dirty}/{total_sf_words}{d030}",
        )

    if mode == "ref" and ref_path:
        torch.save(ref_out, ref_path)
        print(f"Saved 0.3.0 ref -> {ref_path}", flush=True)
    return tr.summary()


# =============================================================================
# SUITE 2A: moe_gemm_edges (Fused FC1+FC2 lim/step=2/OOB/dup/OOD FP64)
# =============================================================================

def _build_routing_for_counts(counts: list[int], topk: int, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Construct topk_ids [M, topk] with EXACT counts and NO duplicate expert IDs on the same token."""
    total = sum(counts)
    max_c = max(counts) if counts else 0
    M = max(1, max_c, (total + topk - 1) // topk)
    grid = [[-1] * topk for _ in range(M)]
    order = sorted(range(len(counts)), key=lambda e: -counts[e])
    cursor = 0
    for e in order:
        c = counts[e]
        for _ in range(c):
            row = cursor % M
            col = cursor // M
            grid[row][col] = e
            cursor += 1
    ids = torch.tensor(grid, dtype=torch.int32, device=device)
    tw = torch.full((M, topk), 1.0 / max(1, topk), dtype=torch.float32, device=device)
    return ids, tw


def _run_suite_moe_gemm_edges(mode: str, ref_path: str | None) -> int:
    import fish_scales_ops as fso
    import fish_scales_ops.compat as compat

    tr = AuditTracker(f"moe_gemm_edges({mode})")
    ref_out: dict[str, Any] = {}
    ref_in: dict[str, Any] = torch.load(ref_path, map_location="cpu") if (mode == "check" and ref_path and os.path.exists(ref_path)) else {}

    # -------------------------------------------------------------------------
    # 2.1 Sm100MoEFusedFc1Fc2Gemm `lim` transition around sEpi STG.128 threshold 16
    # -------------------------------------------------------------------------
    print("\n--- [2.1] Fused FC1+FC2 lim=16 sEpi STG.128 transition (uniform + mixed skewed + bit-exact vs slot) ---", flush=True)
    g = torch.Generator(device="cuda").manual_seed(202612041)
    E_lim, H_lim, I_lim = 24, 512, 256
    w13_bf16 = torch.randn((E_lim, 2 * I_lim, H_lim), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    w2_bf16 = torch.randn((E_lim, H_lim, I_lim), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    experts_lim = fso.moe.prepare_experts(w13_bf16, w2_bf16, format="mxfp8")

    # (a) Mixed skewed in ONE launch: hits EVERY boundary cnt in {0,1,2,7,8,15,16,17,31,32,33,47,48,49,63,64,65,127,128,129}!
    skew_counts = [0, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128, 129, 0, 15, 16, 0]
    assert len(skew_counts) == E_lim
    # (b) List of (name, counts, topk, test_direct_fused)
    lim_tests: list[tuple[str, list[int], int]] = [
        ("mixed_skew_all_boundaries", skew_counts, 4),
        # Pure slot-mode (m_cap <= 64 -> list_mode=0) with mixed <16 and >=16 in SAME launch!
        ("slot_mode_mixed_1_15_16_17_32_48_64", [1, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64] + [0] * 10, 8),
    ]
    for cnt in (1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129):
        # 4 active experts each with exact count `cnt`
        c_arr = [0] * E_lim
        for e_i in (0, 5, 11, 23):
            c_arr[e_i] = cnt
        lim_tests.append((f"uniform_cnt{cnt}", c_arr, 8))

    for tname, counts, topk in lim_tests:
        ids, tw = _build_routing_for_counts(counts, topk, "cuda")
        M = int(ids.shape[0])
        x = torch.randn((M, H_lim), dtype=torch.bfloat16, device="cuda", generator=g) * 1.5
        try:
            y_layer = fso.moe.layer(x, experts_lim, ids, tw)
            torch.cuda.synchronize()
        except Exception as e:
            tr.record(f"lim_{tname}", False, f"fso.moe.layer CRASH: {e}")
            continue

        if mode == "ref":
            ref_out[f"lim_{tname}"] = y_layer.cpu()
            tr.record(f"lim_{tname}", True, f"0.3.0 ref saved (M={M})")
            continue

        # Also run DIRECT linear_mxfp8_grouped_compact_fc1_fc2 vs SEPARATE slot_swiglu + slot_plain
        # with 0xFF-poisoned dq/sd and 0x5A5A sentinel guard past R!
        nb = max(1, (M * topk + 127 * min(E_lim, M * topk)) // 128)
        R = 128 * (nb + 1)
        m_cap = ((M + 3) // 4) * 4
        expected_m = max(1, (M * topk + E_lim - 1) // E_lim)
        max_act = min(M * topk, E_lim)
        list_mode = m_cap > 64
        mm, b0, sof, s2e, _, _, _, _, sched, tiles = compat.moe_build_routing_compact(
            ids, E_lim, nb, with_slots=True, with_tiles=list_mode
        )
        # Poison hq/sh with 0xFF so dead rows contain UE8M0 NaN!
        hq = torch.empty((1, R, H_lim), dtype=torch.float8_e4m3fn, device="cuda")
        hq.view(torch.uint8).fill_(0xFF)
        sh = torch.full((1, R * (H_lim // 128)), -1, dtype=torch.int32, device="cuda")
        torch.ops.fish_scales_ops.quantize_1x32_grouped_gather_out(x, sof, topk, 1, R, True, hq, sh)

        # Oversized sentinel-guarded output buffers for fused FC1+FC2!
        guard_r = 4
        dq_buf = torch.empty((R + guard_r, I_lim), dtype=torch.float8_e4m3fn, device="cuda")
        dq_buf.view(torch.uint8).fill_(0xA5)
        sd_buf = torch.full(((R + guard_r) * (I_lim // 128),), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
        dn_buf = torch.empty((R + guard_r, H_lim), dtype=torch.bfloat16, device="cuda")
        dn_buf.view(torch.uint16).fill_(0x5A5A)

        torch.ops.fish_scales_ops.linear_mxfp8_grouped_compact_fc1_fc2(
            hq.view(R, H_lim), experts_lim.w13, sh, experts_lim.sw13,
            experts_lim.w2, experts_lim.sw2, mm, b0,
            m_cap, expected_m, max_act, s2e, sched,
            dq_buf[:R], sd_buf[: R * (I_lim // 128)], dn_buf[:R],
            tiles if list_mode else None,
        )
        # Separate Slot FC1_swiglu + Slot FC2_plain (must be BIT-FOR-BIT identical on live rows!)
        dq_sep = torch.empty((R, I_lim), dtype=torch.float8_e4m3fn, device="cuda")
        dq_sep.view(torch.uint8).fill_(0xA5)
        sd_sep = torch.full((R * (I_lim // 128),), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
        dn_sep = torch.empty((R, H_lim), dtype=torch.bfloat16, device="cuda")
        dn_sep.view(torch.uint16).fill_(0x5A5A)
        compat.linear_mxfp8_grouped_compact_swiglu(
            hq.view(R, H_lim), experts_lim.w13, sh, experts_lim.sw13, mm, b0,
            m_cap, expected_m, max_act, s2e, None, None,
            dq=dq_sep, sd=sd_sep, slot_sched=sched, slot_tiles=tiles if list_mode else None,
        )
        compat.linear_mxfp8_grouped_compact(
            dq_sep, experts_lim.w2, sd_sep, experts_lim.sw2, mm, b0,
            m_cap, expected_m, max_act, s2e, None, None,
            d=dn_sep, slot_sched=sched, slot_tiles=tiles if list_mode else None,
        )
        torch.cuda.synchronize()

        # Check OOB sentinel tail past R AND zero writes on dead rows within [0, R)!
        oob_dq = int((dq_buf[R:].view(torch.uint8) != 0xA5).sum().item())
        oob_sd = int((sd_buf[R * (I_lim // 128) :] != 0x5A5A5A5A).sum().item())
        oob_dn = int((dn_buf[R:].view(torch.uint16) != 0x5A5A).sum().item())

        # Verify live-row bit-exact parity: fused == separate_slot AND dead-row untouched!
        live_mask = torch.zeros((R,), dtype=torch.bool)
        mm_c, b0_c = mm.cpu().tolist(), b0.cpu().tolist()
        for e_i in range(E_lim):
            c_e = mm_c[e_i]
            if c_e > 0:
                r0 = b0_c[e_i] * 128
                live_mask[r0 : r0 + c_e] = True
        dead_dn_touched = int((dn_buf[:R].cpu()[~live_mask].view(torch.uint16) != 0x5A5A).sum().item())
        dead_dq_touched = int((dq_buf[:R].cpu()[~live_mask].view(torch.uint8) != 0xA5).sum().item())
        live_dn_diff = int((dn_buf[:R].cpu()[live_mask].view(torch.uint16) != dn_sep.cpu()[live_mask].view(torch.uint16)).sum().item())
        live_dq_diff = int((dq_buf[:R].cpu()[live_mask].view(torch.uint8) != dq_sep.cpu()[live_mask].view(torch.uint8)).sum().item())

        # Pure FP64 reference on fso.moe.layer (only run full FP64 on key shapes to keep fast)
        ok_f64 = True
        f64_msg = ""
        if tname in ("mixed_skew_all_boundaries", "slot_mode_mixed_1_15_16_17_32_48_64", "uniform_cnt15", "uniform_cnt16", "uniform_cnt17", "uniform_cnt64", "uniform_cnt65", "uniform_cnt129"):
            y_f64 = _fp64_moe_layer_ref(x, experts_lim.w13, experts_lim.sw13, experts_lim.w2, experts_lim.sw2, ids, tw, w13_interleaved=experts_lim.w13_interleaved)
            mf = _err_metrics(y_layer, y_f64)
            ok_f64 = (mf["nan_mis"] == 0 and mf["inf_mis"] == 0 and mf["rel_l2"] <= 0.02 and mf["cos"] >= 0.999)
            f64_msg = f" f64(rel={mf['rel_l2']:.3e},max={mf['max_abs']:.3e})"

        ok_030 = True
        d030 = ""
        if f"lim_{tname}" in ref_in:
            m0 = _err_metrics(y_layer, ref_in[f"lim_{tname}"])
            ok_030 = (m0["nan_mis"] == 0 and m0["inf_mis"] == 0 and m0["rel_l2"] <= 0.02)
            d030 = f" vs030(rel={m0['rel_l2']:.3e},max={m0['max_abs']:.3e})"

        ok = (
            oob_dq == 0 and oob_sd == 0 and oob_dn == 0
            and dead_dn_touched == 0 and dead_dq_touched == 0
            and live_dn_diff == 0 and live_dq_diff == 0
            and ok_f64 and ok_030
        )
        tr.record(
            f"lim_{tname}",
            ok,
            f"lm={int(list_mode)} M={M} oob=({oob_dq},{oob_sd},{oob_dn}) dead=({dead_dq_touched},{dead_dn_touched}) fused_vs_slot=({live_dq_diff},{live_dn_diff}){f64_msg}{d030}",
        )

    # 2.1b Test dn_ok16=False (2B-only aligned dn) in direct linear_mxfp8_grouped_compact_fc1_fc2 with lim >= 16!
    if mode == "check":
        g_21b = torch.Generator(device="cuda").manual_seed(202612049)
        ids, tw = _build_routing_for_counts([32, 16, 17, 48] + [0] * (E_lim - 4), 4, "cuda")
        M = int(ids.shape[0])
        x = torch.randn((M, H_lim), dtype=torch.bfloat16, device="cuda", generator=g_21b)
        nb = max(1, (M * 4 + 127 * min(E_lim, M * 4)) // 128)
        R = 128 * (nb + 1)
        mm, b0, sof, s2e, _, _, _, _, sched, tiles = compat.moe_build_routing_compact(ids, E_lim, nb, with_slots=True, with_tiles=False)
        hq = torch.empty((1, R, H_lim), dtype=torch.float8_e4m3fn, device="cuda")
        sh = torch.zeros((1, R * (H_lim // 128)), dtype=torch.int32, device="cuda")
        torch.ops.fish_scales_ops.quantize_1x32_grouped_gather_out(x, sof, 4, 1, R, True, hq, sh)
        dq_1 = torch.empty((R, I_lim), dtype=torch.float8_e4m3fn, device="cuda")
        sd_1 = torch.zeros((R * (I_lim // 128),), dtype=torch.int32, device="cuda")
        dn_aligned = torch.empty((R, H_lim), dtype=torch.bfloat16, device="cuda")
        dn_odd_buf = torch.empty((R * H_lim + 1,), dtype=torch.bfloat16, device="cuda")
        dn_odd = dn_odd_buf[1:].view(R, H_lim)
        assert dn_odd.data_ptr() % 16 == 2
        torch.ops.fish_scales_ops.linear_mxfp8_grouped_compact_fc1_fc2(
            hq.view(R, H_lim), experts_lim.w13, sh, experts_lim.sw13, experts_lim.w2, experts_lim.sw2,
            mm, b0, ((M + 3) // 4) * 4, max(1, M * 4 // E_lim), min(M * 4, E_lim),
            s2e, sched, dq_1, sd_1, dn_aligned, None,
        )
        # Re-run routing to reset sched counters!
        mm, b0, sof, s2e, _, _, _, _, sched, tiles = compat.moe_build_routing_compact(ids, E_lim, nb, with_slots=True, with_tiles=False)
        torch.ops.fish_scales_ops.linear_mxfp8_grouped_compact_fc1_fc2(
            hq.view(R, H_lim), experts_lim.w13, sh, experts_lim.sw13, experts_lim.w2, experts_lim.sw2,
            mm, b0, ((M + 3) // 4) * 4, max(1, M * 4 // E_lim), min(M * 4, E_lim),
            s2e, sched, dq_1, sd_1, dn_odd, None,
        )
        torch.cuda.synchronize()
        live_rows = torch.zeros((R,), dtype=torch.bool)
        for e_i in range(4):
            live_rows[int(b0[e_i].item()) * 128 : int(b0[e_i].item()) * 128 + int(mm[e_i].item())] = True
        diff_odd = int((dn_odd.cpu()[live_rows].view(torch.uint16) != dn_aligned.cpu()[live_rows].view(torch.uint16)).sum().item())
        tr.record("fused_dn_2B_unaligned_scalar_fallback", diff_odd == 0, f"ptr%16=2 live_bit_diff={diff_odd}")

    # -------------------------------------------------------------------------
    # 2.2 step=2 paired-draw boundary (d_total around 14*148=2072, odd/even t1 & t2)
    # -------------------------------------------------------------------------
    print("\n--- [2.2] Fused FC1+FC2 step=2 paired-draw boundary (around 2072, odd/even t1/t2, M=128..2560) ---", flush=True)
    g = torch.Generator(device="cuda").manual_seed(202612042)
    # Exact d_total around 2072: H=512 (t2=4), I=256 (t1=4) => t1+t2 = 8 per live tile!
    # 258 tiles -> d_total=2064 (<2072, step=1); 259 -> 2072 (==2072, step=2!); 260 -> 2080 (>2072, step=2!)
    E_p = 256
    w13_p = torch.randn((E_p, 512, 512), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    w2_p = torch.randn((E_p, 512, 256), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    exp_p = fso.moe.prepare_experts(w13_p, w2_p, format="mxfp8")
    for n_tiles_target, tag in [(258, "below2072_2064"), (259, "exact2072"), (260, "above2072_2080")]:
        # Make exact `n_tiles_target` 64-row live tiles: e.g. first 256 experts get 1 tile each (count=17),
        # and extra (n_tiles_target - 256) experts get 2 tiles (count=80)!
        counts = [17] * E_p
        for e_i in range(n_tiles_target - E_p):
            counts[e_i] = 80
        ids, tw = _build_routing_for_counts(counts, 8, "cuda")
        M = int(ids.shape[0])
        x = torch.randn((M, 512), dtype=torch.bfloat16, device="cuda", generator=g)
        y_fused = fso.moe.layer(x, exp_p, ids, tw)
        torch.cuda.synchronize()
        if mode == "ref":
            ref_out[f"step2_{tag}"] = y_fused.cpu()
            tr.record(f"step2_{tag}", True, f"0.3.0 ref saved (M={M}, d_total={n_tiles_target*8})")
        else:
            # Compare against separate slot path (via FSO_MOE_SLOT_FUSED=0 is read once via cached config,
            # so call direct separate slot ops + moe_combine for exact bit parity!)
            nb = max(1, (M * 8 + 127 * min(E_p, M * 8)) // 128)
            R = 128 * (nb + 1)
            m_cap = ((M + 3) // 4) * 4
            em = max(1, (M * 8 + E_p - 1) // E_p)
            mm, b0, sof, s2e, _, _, _, _, sched, tiles = compat.moe_build_routing_compact(ids, E_p, nb, with_slots=True, with_tiles=True)
            hq = torch.empty((1, R, 512), dtype=torch.float8_e4m3fn, device="cuda")
            sh = torch.zeros((1, R * 4), dtype=torch.int32, device="cuda")
            torch.ops.fish_scales_ops.quantize_1x32_grouped_gather_out(x, sof, 8, 1, R, True, hq, sh)
            dq = torch.empty((R, 256), dtype=torch.float8_e4m3fn, device="cuda")
            sd = torch.zeros((R * 2,), dtype=torch.int32, device="cuda")
            dn = torch.empty((R, 512), dtype=torch.bfloat16, device="cuda")
            compat.linear_mxfp8_grouped_compact_swiglu(hq.view(R, 512), exp_p.w13, sh, exp_p.sw13, mm, b0, m_cap, em, min(M * 8, E_p), s2e, None, None, dq=dq, sd=sd, slot_sched=sched, slot_tiles=tiles)
            compat.linear_mxfp8_grouped_compact(dq, exp_p.w2, sd, exp_p.sw2, mm, b0, m_cap, em, min(M * 8, E_p), s2e, None, None, d=dn, slot_sched=sched, slot_tiles=tiles)
            y_sep = compat.moe_combine(dn.view(1, R, 512), sof, tw)
            torch.cuda.synchronize()
            bit_diff = int((y_fused.cpu().view(torch.uint16) != y_sep.cpu().view(torch.uint16)).sum().item())
            ok_030 = True
            d030 = ""
            if f"step2_{tag}" in ref_in:
                m0 = _err_metrics(y_fused, ref_in[f"step2_{tag}"])
                ok_030 = (m0["nan_mis"] == 0 and m0["inf_mis"] == 0 and m0["rel_l2"] <= 0.02)
                d030 = f" vs030(rel={m0['rel_l2']:.3e})"
            tr.record(f"step2_{tag}", bit_diff == 0 and ok_030, f"d_total={n_tiles_target*8} fused_vs_sep_bits={bit_diff}{d030}")
    del w13_p, w2_p, exp_p

    # Shape sweep across M in {128..2560}, I in {256..1536}, H in {384, 512, 640, 1024, 2048, 2560} (odd & even t2, k2 <= 8 & k2 > 8!)
    shape_sweep = [
        # (M, E, topk, H, I) -> checks t2 odd (3, 5), fast-divmod (8, 12, 16), general (20), k2=2,4,6,8,12!
        (128, 64, 8, 384, 256),    # odd t2=3 -> step=1
        (256, 64, 8, 640, 512),    # odd t2=5 -> step=1
        (512, 128, 8, 1024, 768),  # t1=12, t2=8 (both fast_divmod!), k2=6 <= 8 (WF!)
        (1024, 128, 8, 2048, 1024),# t1=16, t2=16, k2=8 == num_ab_stage (WF boundary!)
        (1536, 128, 8, 2560, 1536),# t1=24, t2=20, k2=12 > 8 (non-WF path!)
        (2048, 128, 8, 2048, 512), # large M fused
        (2560, 128, 8, 512, 256),  # very high tile count
    ]
    for M, E, topk, H, I in shape_sweep:
        sname = f"shape_M{M}_E{E}_H{H}_I{I}"
        w13_s = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2
        w2_s = torch.randn((E, H, I), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2
        exp_s = fso.moe.prepare_experts(w13_s, w2_s, format="mxfp8")
        x = torch.randn((M, H), dtype=torch.bfloat16, device="cuda", generator=g)
        # Distinct expert IDs per token
        ids = torch.stack([torch.randperm(E, dtype=torch.int32, device="cuda", generator=g)[:topk] for _ in range(min(M, 32))])
        if M > 32:
            ids = ids.repeat((M + 31) // 32, 1)[:M].contiguous()
        tw = torch.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda", generator=g), dim=-1)
        try:
            y = fso.moe.layer(x, exp_s, ids, tw)
            torch.cuda.synchronize()
        except Exception as e:
            tr.record(sname, False, f"CRASH: {e}")
            del w13_s, w2_s, exp_s
            continue
        if mode == "ref":
            ref_out[sname] = y.cpu()
            tr.record(sname, True, "0.3.0 ref saved")
        else:
            # Verify bit-exact vs separate slot/prefill + check vs 0.3.0 + FP64 on M<=512
            ok_f64 = True
            f64_s = ""
            if M <= 512:
                y_f64 = _fp64_moe_layer_ref(x, exp_s.w13, exp_s.sw13, exp_s.w2, exp_s.sw2, ids, tw, w13_interleaved=exp_s.w13_interleaved)
                mf = _err_metrics(y, y_f64)
                ok_f64 = (mf["nan_mis"] == 0 and mf["inf_mis"] == 0 and mf["rel_l2"] <= 0.02)
                f64_s = f" f64_rel={mf['rel_l2']:.3e}"
            ok_030 = True
            d030 = ""
            if sname in ref_in:
                m0 = _err_metrics(y, ref_in[sname])
                ok_030 = (m0["nan_mis"] == 0 and m0["inf_mis"] == 0 and m0["rel_l2"] <= 0.02)
                d030 = f" vs030(rel={m0['rel_l2']:.3e},max={m0['max_abs']:.3e})"
            tr.record(sname, ok_f64 and ok_030, f"t1={2*I//128} t2={H//128} k2={I//128}{f64_s}{d030}")
        del w13_s, w2_s, exp_s

    # -------------------------------------------------------------------------
    # 2.3 OOD / Extreme FP64 Reference Check on fso.moe.layer (M=1, 8, 64, 256, 1024, 4096)
    # -------------------------------------------------------------------------
    print("\n--- [2.3] OOD / Extreme FP64 reference on fso.moe.layer (M=1, 8, 64, 256, 1024, 4096) ---", flush=True)
    g = torch.Generator(device="cuda").manual_seed(202612044)
    E_o, H_o, I_o, topk_o = 32, 512, 256, 4
    w13_base = torch.randn((E_o, 2 * I_o, H_o), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    w2_base = torch.randn((E_o, H_o, I_o), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    exp_base = fso.moe.prepare_experts(w13_base, w2_base, format="mxfp8")

    # Special scale_2m30_x_2p30 MXFP8 checkpoint experts!
    w13_u8 = torch.ones((E_o, 2 * I_o, H_o), dtype=torch.float8_e4m3fn, device="cuda")
    w2_u8 = torch.ones((E_o, H_o, I_o), dtype=torch.float8_e4m3fn, device="cuda")
    sw13_p30 = torch.full((E_o, 2 * I_o, H_o // 32), 127 + 30, dtype=torch.uint8, device="cuda")  # 2^+30
    sw2_m3 = torch.full((E_o, H_o, I_o // 32), 127 - 3, dtype=torch.uint8, device="cuda")         # 2^-3
    exp_scale = fso.moe.prepare_experts(w13_u8, w2_u8, format="mxfp8", sw13=sw13_p30, sw2=sw2_m3)

    # Constant +-1 experts
    w13_pm1 = torch.where(torch.randn((E_o, 2 * I_o, H_o), device="cuda", generator=g) > 0, 1.0, -1.0).to(torch.bfloat16) * (1.0 / 32.0)
    w2_pm1 = torch.where(torch.randn((E_o, H_o, I_o), device="cuda", generator=g) > 0, 1.0, -1.0).to(torch.bfloat16) * (1.0 / 32.0)
    exp_pm1 = fso.moe.prepare_experts(w13_pm1, w2_pm1, format="mxfp8")

    # Alt +448 / -448 cancellation experts (every pair of K cols cancels: +1, -1, +1, -1...)
    w13_alt = torch.ones((E_o, 2 * I_o, H_o), dtype=torch.bfloat16, device="cuda")
    w13_alt[:, :, 1::2] = -1.0
    exp_alt = fso.moe.prepare_experts(w13_alt, w2_base, format="mxfp8")

    for M_o in (1, 8, 64, 256, 1024, 4096):
        tok_idx = torch.arange(M_o, dtype=torch.int32, device="cuda")
        ids_std = torch.stack([(tok_idx + j * 7) % E_o for j in range(topk_o)], dim=1).contiguous()
        tw_std = torch.full((M_o, topk_o), 0.25, dtype=torch.float32, device="cuda")

        ood_specs: list[tuple[str, torch.Tensor, Any, torch.Tensor, torch.Tensor]] = []
        x_oh = torch.zeros((M_o, H_o), dtype=torch.bfloat16, device="cuda")
        x_oh[torch.arange(M_o, device="cuda"), (torch.arange(M_o, device="cuda") * 13) % H_o] = 1.0
        ood_specs.append(("one_hot", x_oh, exp_base, ids_std, tw_std))
        x_pm1 = torch.where(torch.arange(H_o, device="cuda")[None, :] % 2 == 0, 1.0, -1.0).expand(M_o, H_o).to(torch.bfloat16).contiguous()
        ood_specs.append(("const_pm1", x_pm1, exp_pm1, ids_std, tw_std))
        x_448 = torch.full((M_o, H_o), 448.0, dtype=torch.bfloat16, device="cuda")
        ood_specs.append(("alt_448_cancel", x_448, exp_alt, ids_std, tw_std))
        x_m30 = torch.full((M_o, H_o), math.ldexp(1.0, -39), dtype=torch.bfloat16, device="cuda")
        ood_specs.append(("scale_2m30_x_2p30", x_m30, exp_scale, ids_std, tw_std))
        x_huge = torch.where(torch.randn((M_o, H_o), device="cuda", generator=g) > 0, 1000.0, -1000.0).to(torch.bfloat16)
        ood_specs.append(("huge_pm1000", x_huge, exp_base, ids_std, tw_std))
        x_sub = torch.full((M_o, H_o), 1e-38, dtype=torch.bfloat16, device="cuda")
        x_sub[:, 1::2] = -0.0
        ood_specs.append(("subnormals_neg0", x_sub, exp_base, ids_std, tw_std))
        if M_o >= 8:
            x_nan = torch.randn((M_o, H_o), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
            nan_tok = 0 if M_o == 8 else 15
            x_nan[nan_tok, 17] = float("nan")
            ood_specs.append((f"nan_iso_tok{nan_tok}", x_nan, exp_base, ids_std, tw_std))
        ids_m1 = torch.full((M_o, topk_o), -1, dtype=torch.int32, device="cuda")
        x_rnd = torch.randn((M_o, H_o), dtype=torch.bfloat16, device="cuda", generator=g)
        ood_specs.append(("all_neg1_routing", x_rnd, exp_base, ids_m1, tw_std))
        ids_hot = torch.full((M_o, topk_o), -1, dtype=torch.int32, device="cuda")
        ids_hot[:, 0] = 0
        ood_specs.append(("single_hot_expert", x_rnd, exp_base, ids_hot, tw_std))

        if M_o == 4096:
            ood_specs = [s for s in ood_specs if s[0] in ("alt_448_cancel", "scale_2m30_x_2p30", "huge_pm1000", "nan_iso_tok15", "all_neg1_routing", "single_hot_expert")]

        for oname, x_in, exp_in, ids_in, tw_in in ood_specs:
            tag = f"ood_M{M_o}_{oname}"
            pbuf = torch.full((max(4096, M_o * H_o),), 0x7F, dtype=torch.uint8, device="cuda")
            del pbuf
            try:
                y = fso.moe.layer(x_in, exp_in, ids_in, tw_in)
                torch.cuda.synchronize()
            except Exception as e:
                tr.record(tag, False, f"CRASH: {e}")
                continue
            if mode == "ref":
                ref_out[tag] = y.cpu()
                tr.record(tag, True, "0.3.0 ref saved")
                continue

            if oname == "all_neg1_routing":
                nz = int((y.cpu().view(torch.uint16) != 0).sum().item())
                tr.record(tag, nz == 0, f"nonzero_bf16={nz} (must be exact 0)")
                continue
            if oname == "alt_448_cancel":
                max_v = float(y.cpu().float().abs().max().item())
                has_nan = bool(torch.isnan(y).any().item())
                tr.record(tag, (not has_nan) and max_v == 0.0, f"max_abs={max_v} has_nan={has_nan}")
                continue
            if oname.startswith("nan_iso_tok"):
                nan_tok = int(oname.split("tok")[1])
                yc = y.cpu()
                non_nan_mask = torch.ones((M_o,), dtype=torch.bool)
                non_nan_mask[nan_tok] = False
                bleed = int(torch.isnan(yc[non_nan_mask]).sum().item())
                bleed_inf = int(torch.isinf(yc[non_nan_mask]).sum().item())
                x_clean = x_in.clone()
                x_clean[nan_tok] = 0.0
                y_clean = fso.moe.layer(x_clean, exp_in, ids_in, tw_in).cpu()
                bit_diff_other = int((yc[non_nan_mask].view(torch.uint16) != y_clean[non_nan_mask].view(torch.uint16)).sum().item())
                tr.record(tag, bleed == 0 and bleed_inf == 0 and bit_diff_other == 0, f"nan_bleed={bleed} inf_bleed={bleed_inf} other_row_bit_diff={bit_diff_other}")
                continue

            if M_o <= 1024:
                y_f64 = _fp64_moe_layer_ref(x_in, exp_in.w13, exp_in.sw13, exp_in.w2, exp_in.sw2, ids_in, tw_in, w13_interleaved=exp_in.w13_interleaved)
                mf = _err_metrics(y, y_f64)
                ok_f64 = (mf["nan_mis"] == 0 and mf["inf_mis"] == 0 and (mf["rel_l2"] <= 0.03 or mf["max_abs"] <= 1e-4))
                f64_str = f"f64(rel={mf['rel_l2']:.3e},max={mf['max_abs']:.3e},nanM={mf['nan_mis']},infM={mf['inf_mis']})"
            else:
                ok_f64 = (not bool(torch.isnan(y).any().item()))
                f64_str = f"finite={not bool(torch.isnan(y).any().item())}"
            ok_030 = True
            d030 = ""
            if tag in ref_in:
                m0 = _err_metrics(y, ref_in[tag])
                ok_030 = (m0["nan_mis"] == 0 and m0["inf_mis"] == 0 and (m0["rel_l2"] <= 0.02 or m0["max_abs"] <= 1e-4))
                d030 = f" vs030(rel={m0['rel_l2']:.3e},max={m0['max_abs']:.3e})"
            tr.record(tag, ok_f64 and ok_030, f"{f64_str}{d030}")

    # -------------------------------------------------------------------------
    # 2.4 Duplicate Expert IDs on Same Token in fso.moe.layer (RUN LAST — M=17 crashes CUDA context!)
    # -------------------------------------------------------------------------
    print("\n--- [2.4] Duplicate Expert IDs on Same Token in fso.moe.layer (M=8, 9, 128, 17 [last]) ---", flush=True)
    g = torch.Generator(device="cuda").manual_seed(202612043)
    E_dup, H_dup, I_dup = 16, 512, 256
    w13_d = torch.randn((E_dup, 2 * I_dup, H_dup), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    w2_d = torch.randn((E_dup, H_dup, I_dup), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    exp_d = fso.moe.prepare_experts(w13_d, w2_d, format="mxfp8")
    for M_d in (8, 9, 128, 17):
        x = torch.randn((M_d, H_dup), dtype=torch.bfloat16, device="cuda", generator=g)
        ids = torch.zeros((M_d, 8), dtype=torch.int32, device="cuda")
        tw = torch.full((M_d, 8), 0.125, dtype=torch.float32, device="cuda")
        try:
            y = fso.moe.layer(x, exp_d, ids, tw)
            torch.cuda.synchronize()
        except Exception as e:
            tr.record(f"dup_ids_all_e0_M{M_d}", False, f"CRASH: {e}")
            break
        y_f64 = _fp64_moe_layer_ref(x, exp_d.w13, exp_d.sw13, exp_d.w2, exp_d.sw2, ids, tw, w13_interleaved=exp_d.w13_interleaved)
        mf = _err_metrics(y, y_f64)
        row_err = (y.cpu().float() - y_f64.float()).abs().max(dim=-1).values
        bad_rows = int((row_err > 0.5).sum().item())
        if mode == "ref":
            ref_out[f"dup_ids_all_e0_M{M_d}"] = y.cpu()
            tr.record(
                f"dup_ids_all_e0_M{M_d}",
                True,
                f"0.3.0 ref saved (0.3.0_vs_f64: rel={mf['rel_l2']:.3e}, max={mf['max_abs']:.3e}, bad_rows={bad_rows}/{M_d})",
            )
        else:
            ok_f64 = (mf["nan_mis"] == 0 and mf["inf_mis"] == 0 and mf["rel_l2"] <= 0.02)
            d030 = ""
            ok_030 = True
            if f"dup_ids_all_e0_M{M_d}" in ref_in:
                m0 = _err_metrics(y, ref_in[f"dup_ids_all_e0_M{M_d}"])
                ok_030 = (m0["nan_mis"] == 0 and m0["inf_mis"] == 0 and m0["rel_l2"] <= 0.02)
                d030 = f" vs030(rel={m0['rel_l2']:.3e},max={m0['max_abs']:.3e})"
            tr.record(
                f"dup_ids_all_e0_M{M_d}",
                ok_f64 and ok_030,
                f"cnt={M_d*8} f64(rel={mf['rel_l2']:.3e},max={mf['max_abs']:.3e}) bad_rows={bad_rows}/{M_d}{d030}",
            )
    del w13_d, w2_d, exp_d

    if mode == "ref" and ref_path:
        torch.save(ref_out, ref_path)
        print(f"Saved 0.3.0 ref -> {ref_path}", flush=True)
    return tr.summary()


# =============================================================================
# SUITE 2B: moe_prefill_graph (Prefill 128x{128,192,256} + CUDA Graph 50x + 1000-call stress)
# =============================================================================

def _run_suite_moe_prefill_graph(mode: str, ref_path: str | None) -> int:
    import fish_scales_ops as fso
    import fish_scales_ops.compat as compat
    import tvm_ffi

    tr = AuditTracker(f"moe_prefill_graph({mode})")
    ref_out: dict[str, Any] = {}
    ref_in: dict[str, Any] = torch.load(ref_path, map_location="cpu") if (mode == "check" and ref_path and os.path.exists(ref_path)) else {}
    g = torch.Generator(device="cuda").manual_seed(202612051)

    # -------------------------------------------------------------------------
    # 2.5 Sm100MoEPrefillGemm (128x128, 128x192, 128x256, plain + swiglu, compact + masked)
    # -------------------------------------------------------------------------
    print("\n--- [2.5] Sm100MoEPrefillGemm (128x128, 128x192, 128x256; plain+swiglu; N%192!=0 & N%256!=0; odd counts) ---", flush=True)
    odd_counts = [0, 1, 7, 63, 64, 65, 127, 128, 129, 257, 0, 15]
    E_pf = len(odd_counts)  # 12
    ids_pf, tw_pf = _build_routing_for_counts(odd_counts, 4, "cuda")
    M_pf = int(ids_pf.shape[0])

    # Shapes covering N % 192 != 0, N % 256 != 0, AND N % 192 == 0, N % 256 == 0!
    pf_shapes = [
        # (H, I) -> FC1 N_w = 2*I, FC2 N_w = H
        (384, 256),    # FC1 N_w=512 (div256, !192), FC2 N_w=384 (div192, !256)
        (640, 512),    # FC1 N_w=1024 (div256, !192), FC2 N_w=640 (!192, !256 -> 128 only!)
        (768, 768),    # FC1 N_w=1536 (div192 & div256!), FC2 N_w=768 (div192 & div256!)
        (1280, 1024),  # FC1 N_w=2048 (div256, !192), FC2 N_w=1280 (!192, div256)
        (1536, 1280),  # FC1 N_w=2560 (!192, div256), FC2 N_w=1536 (div192 & div256)
        (1024, 1536),  # FC1 N_w=3072 (div192 & div256), FC2 N_w=1024 (div256, !192)
        (2048, 2048),  # FC1 N_w=4096, FC2 N_w=2048
    ]
    mod = tvm_ffi.load_module(str(PROD_SO)) if mode == "check" else None

    for H_pf, I_pf in pf_shapes:
        w13_bf = torch.randn((E_pf, 2 * I_pf, H_pf), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2
        w2_bf = torch.randn((E_pf, H_pf, I_pf), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2
        exp_pf = fso.moe.prepare_experts(w13_bf, w2_bf, format="mxfp8")
        x_pf = torch.randn((M_pf, H_pf), dtype=torch.bfloat16, device="cuda", generator=g)

        # Build compact routing & quantized input
        nb = max(1, (M_pf * 4 + 127 * min(E_pf, M_pf * 4)) // 128)
        R = 128 * (nb + 1)
        m_cap = ((M_pf + 3) // 4) * 4
        mm, b0, sof, s2e, _, _, _, _, sched, tiles = compat.moe_build_routing_compact(ids_pf, E_pf, nb, with_slots=True, with_tiles=True)
        hq = torch.empty((1, R, H_pf), dtype=torch.float8_e4m3fn, device="cuda")
        sh = torch.zeros((1, R * (H_pf // 128)), dtype=torch.int32, device="cuda")
        torch.ops.fish_scales_ops.quantize_1x32_grouped_gather_out(x_pf, sof, 4, 1, R, True, hq, sh)

        if mode == "ref":
            # Force prefill/cascade route via expected_m=128 > 64!
            dq_r = torch.empty((R, I_pf), dtype=torch.float8_e4m3fn, device="cuda")
            sd_r = torch.zeros((R * (I_pf // 128),), dtype=torch.int32, device="cuda")
            dn_r = torch.empty((R, H_pf), dtype=torch.bfloat16, device="cuda")
            compat.linear_mxfp8_grouped_compact_swiglu(hq.view(R, H_pf), exp_pf.w13, sh, exp_pf.sw13, mm, b0, m_cap, 128, E_pf, s2e, None, None, dq=dq_r, sd=sd_r, slot_sched=sched, slot_tiles=tiles)
            compat.linear_mxfp8_grouped_compact(dq_r, exp_pf.w2, sd_r, exp_pf.sw2, mm, b0, m_cap, 128, E_pf, s2e, None, None, d=dn_r, slot_sched=sched, slot_tiles=tiles)
            y_r = compat.moe_combine(dn_r.view(1, R, H_pf), sof, tw_pf)
            torch.cuda.synchronize()
            ref_out[f"pf_H{H_pf}_I{I_pf}"] = y_r.cpu()
            tr.record(f"pf_H{H_pf}_I{I_pf}", True, "0.3.0 ref saved")
            del w13_bf, w2_bf, exp_pf
            continue

        # 1. Test wrapper compact prefill (expected_m=128 forces cascade -> _sm100_prefill_tile_n)
        dq_w = torch.empty((R, I_pf), dtype=torch.float8_e4m3fn, device="cuda")
        sd_w = torch.zeros((R * (I_pf // 128),), dtype=torch.int32, device="cuda")
        dn_w = torch.empty((R, H_pf), dtype=torch.bfloat16, device="cuda")
        compat.linear_mxfp8_grouped_compact_swiglu(hq.view(R, H_pf), exp_pf.w13, sh, exp_pf.sw13, mm, b0, m_cap, 128, E_pf, s2e, None, None, dq=dq_w, sd=sd_w, slot_sched=sched, slot_tiles=tiles)
        compat.linear_mxfp8_grouped_compact(dq_w, exp_pf.w2, sd_w, exp_pf.sw2, mm, b0, m_cap, 128, E_pf, s2e, None, None, d=dn_w, slot_sched=sched, slot_tiles=tiles)
        y_w = compat.moe_combine(dn_w.view(1, R, H_pf), sof, tw_pf)

        # Reference from Sm100MoESlotGemm (expected_m=32 forces slot!) for BIT-FOR-BIT check!
        dq_sl = torch.empty((R, I_pf), dtype=torch.float8_e4m3fn, device="cuda")
        sd_sl = torch.zeros((R * (I_pf // 128),), dtype=torch.int32, device="cuda")
        dn_sl = torch.empty((R, H_pf), dtype=torch.bfloat16, device="cuda")
        compat.linear_mxfp8_grouped_compact_swiglu(hq.view(R, H_pf), exp_pf.w13, sh, exp_pf.sw13, mm, b0, m_cap, 32, E_pf, s2e, None, None, dq=dq_sl, sd=sd_sl, slot_sched=sched, slot_tiles=tiles)
        compat.linear_mxfp8_grouped_compact(dq_sl, exp_pf.w2, sd_sl, exp_pf.sw2, mm, b0, m_cap, 32, E_pf, s2e, None, None, d=dn_sl, slot_sched=sched, slot_tiles=tiles)
        y_sl = compat.moe_combine(dn_sl.view(1, R, H_pf), sof, tw_pf)
        torch.cuda.synchronize()

        bits_vs_slot = int((y_w.cpu().view(torch.uint16) != y_sl.cpu().view(torch.uint16)).sum().item())

        # Direct test of EVERY legal prefill tile_n in (128, 192, 256) on BOTH swiglu & plain!
        tile_details = []
        tiles_ok = True
        live_mask = torch.zeros((R,), dtype=torch.bool)
        mm_c, b0_c = mm.cpu().tolist(), b0.cpu().tolist()
        for e_i in range(E_pf):
            if mm_c[e_i] > 0:
                live_mask[b0_c[e_i] * 128 : b0_c[e_i] * 128 + mm_c[e_i]] = True
        b_alloc = R // 128

        for tn in (128, 192, 256):
            if (2 * I_pf) % tn == 0:
                dq_t = torch.empty((R, I_pf), dtype=torch.float8_e4m3fn, device="cuda")
                dq_t.view(torch.uint8).fill_(0xA5)
                sd_t = torch.full((R * (I_pf // 128),), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
                sd_v = sd_t.view(-1).view(torch.uint8) if tn == 192 else sd_t.view(-1).view(torch.uint16)
                gx = min(148, max(1, b_alloc * ((2 * I_pf) // tn)))
                mod[f"sm100_moe_prefill_128x{tn}_swiglu"](
                    hq.view(-1), exp_pf.w13.view(-1), sh.view(-1).view(torch.uint8), exp_pf.sw13.view(-1).view(torch.uint8),
                    dq_t.view(-1).view(torch.uint32), sd_v, mm, b0,
                    2 * I_pf, H_pf, E_pf, R, 1, b_alloc, m_cap, 1, gx,
                )
                torch.cuda.synchronize()
                dq_d = int((dq_t.cpu()[live_mask].view(torch.uint8) != dq_sl.cpu()[live_mask].view(torch.uint8)).sum().item())
                dead_dq = int((dq_t.cpu()[~live_mask].view(torch.uint8) != 0xA5).sum().item())
                if dq_d != 0 or dead_dq != 0:
                    tiles_ok = False
                tile_details.append(f"sw{tn}:(d={dq_d},dead={dead_dq})")
            if H_pf % tn == 0:
                dn_t = torch.empty((R, H_pf), dtype=torch.bfloat16, device="cuda")
                dn_t.view(torch.uint16).fill_(0x5A5A)
                gx = min(148, max(1, b_alloc * (H_pf // tn)))
                mod[f"sm100_moe_prefill_128x{tn}_plain"](
                    dq_sl.view(-1), exp_pf.w2.view(-1), sd_sl.view(-1).view(torch.uint8), exp_pf.sw2.view(-1).view(torch.uint8),
                    dn_t.view(-1).view(torch.uint32), mm[:1].view(torch.uint16), mm, b0,
                    H_pf, I_pf, E_pf, R, 1, b_alloc, m_cap, 1, gx,
                )
                torch.cuda.synchronize()
                dn_d = int((dn_t.cpu()[live_mask].view(torch.uint16) != dn_sl.cpu()[live_mask].view(torch.uint16)).sum().item())
                dead_dn = int((dn_t.cpu()[~live_mask].view(torch.uint16) != 0x5A5A).sum().item())
                if dn_d != 0 or dead_dn != 0:
                    tiles_ok = False
                tile_details.append(f"pl{tn}:(d={dn_d},dead={dead_dn})")

        # FP64 reference on first 3 shapes (and vs 0.3.0 on ALL!)
        ok_f64 = True
        f64_s = ""
        if H_pf <= 768:
            y_f64 = _fp64_moe_layer_ref(x_pf, exp_pf.w13, exp_pf.sw13, exp_pf.w2, exp_pf.sw2, ids_pf, tw_pf, w13_interleaved=exp_pf.w13_interleaved)
            mf = _err_metrics(y_w, y_f64)
            ok_f64 = (mf["nan_mis"] == 0 and mf["inf_mis"] == 0 and mf["rel_l2"] <= 0.02)
            f64_s = f" f64_rel={mf['rel_l2']:.3e}"
        ok_030 = True
        d030 = ""
        if f"pf_H{H_pf}_I{I_pf}" in ref_in:
            m0 = _err_metrics(y_w, ref_in[f"pf_H{H_pf}_I{I_pf}"])
            ok_030 = (m0["nan_mis"] == 0 and m0["inf_mis"] == 0 and m0["rel_l2"] <= 0.02)
            d030 = f" vs030_rel={m0['rel_l2']:.3e}"

        tr.record(
            f"pf_H{H_pf}_I{I_pf}",
            bits_vs_slot == 0 and tiles_ok and ok_f64 and ok_030,
            f"vs_slot_bits={bits_vs_slot} {' '.join(tile_details)}{f64_s}{d030}",
        )
        del w13_bf, w2_bf, exp_pf

    # Also test MASKED layout prefill (`linear_mxfp8_grouped_masked{,_swiglu}` at expected_m=128 -> prefill 128x192 & 128x128!)
    if mode == "check":
        H_mk, I_mk, E_mk = 768, 768, 8
        m_cap_mk = 132  # non-multiple of 128 (tests masked sf_m=2 & clamping!)
        w13_mk = torch.randn((E_mk, 2 * I_mk, H_mk), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2
        w2_mk = torch.randn((E_mk, H_mk, I_mk), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2
        exp_mk = fso.moe.prepare_experts(w13_mk, w2_mk, format="mxfp8")
        ids_mk, tw_mk = _build_routing_for_counts([0, 1, 7, 63, 64, 65, 127, 130], 4, "cuda")
        M_mk = int(ids_mk.shape[0])
        x_mk = torch.randn((M_mk, H_mk), dtype=torch.bfloat16, device="cuda", generator=g)
        mm_mk, _, sof_mk, s2e_mk = compat.moe_build_routing(ids_mk, E_mk, m_cap_mk, with_slots=True)
        hq_mk, sh_mk = compat.quantize_1x32_grouped_gather_fp8(x_mk, sof_mk, 4, E_mk, m_cap_mk)
        dq_mk, sd_mk = compat.linear_mxfp8_grouped_masked_swiglu(hq_mk, exp_mk.w13, sh_mk, exp_mk.sw13, mm_mk, 128, E_mk, s2e_mk)
        dn_mk = compat.linear_mxfp8_grouped_masked(dq_mk, exp_mk.w2, sd_mk, exp_mk.sw2, mm_mk, 128, E_mk, s2e_mk)
        y_mk = compat.moe_combine(dn_mk, sof_mk, tw_mk)
        y_ref_mk = fso.moe.layer(x_mk, exp_mk, ids_mk, tw_mk)
        torch.cuda.synchronize()
        mk_bits = int((y_mk.cpu().view(torch.uint16) != y_ref_mk.cpu().view(torch.uint16)).sum().item())
        tr.record("pf_masked_layout_128x192_vs_compact", mk_bits == 0, f"bit_diff={mk_bits} (m_cap={m_cap_mk}, counts=0..130)")
        del w13_mk, w2_mk, exp_mk

    if mode == "ref":
        if ref_path:
            torch.save(ref_out, ref_path)
            print(f"Saved 0.3.0 ref -> {ref_path}", flush=True)
        return tr.summary()

    # -------------------------------------------------------------------------
    # 2.6 Post-timing CUDA Graph In-Place Mutation Replay (50x across M=1..4096!)
    #     Specifically stresses fence.proxy.async.global & FC1->FC2 TMA visibility!
    # -------------------------------------------------------------------------
    print("\n--- [2.6] Post-timing CUDA Graph In-Place Mutation Replay (50x, M=1,16,64,256,1024,4096) ---", flush=True)
    E_cg, H_cg, I_cg, topk_cg = 32, 512, 256, 4
    w13_a = torch.randn((E_cg, 2 * I_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    w2_a = torch.randn((E_cg, H_cg, I_cg), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
    w13_b = torch.randn((E_cg, 2 * I_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) * 1.25  # 5x different scale!
    w2_b = torch.randn((E_cg, H_cg, I_cg), dtype=torch.bfloat16, device="cuda", generator=g) * -0.75      # flipped sign!
    exp_a = fso.moe.prepare_experts(w13_a, w2_a, format="mxfp8")
    exp_b = fso.moe.prepare_experts(w13_b, w2_b, format="mxfp8")

    for M_cg in (1, 16, 64, 256, 1024, 4096):
        # Fresh mutable copies of experts tensors for in-place mutation!
        w13_m = exp_a.w13.clone()
        sw13_m = exp_a.sw13.clone()
        w2_m = exp_a.w2.clone()
        sw2_m = exp_a.sw2.clone()
        exp_m = fso.moe.MoeExperts(
            exp_a.kind, exp_a.arch, exp_a.num_experts, exp_a.hidden, exp_a.inter,
            w13_m, sw13_m, w2_m, sw2_m, exp_a.w13_interleaved,
        )
        x_m = torch.randn((M_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g)
        tok_idx = torch.arange(M_cg, dtype=torch.int32, device="cuda")
        ids_m = torch.stack([(tok_idx + j * 3) % E_cg for j in range(topk_cg)], dim=1).contiguous()
        tw_m = torch.full((M_cg, topk_cg), 0.25, dtype=torch.float32, device="cuda")
        bias_m = torch.randn((M_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) * 0.1
        bscale_m = torch.rand((M_cg,), dtype=torch.float32, device="cuda", generator=g)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = fso.moe.layer(x_m, exp_m, ids_m, tw_m, bias=bias_m, bias_scale=bscale_m)
        torch.cuda.current_stream().wait_stream(s)

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            y_cg = fso.moe.layer(x_m, exp_m, ids_m, tw_m, bias=bias_m, bias_scale=bscale_m)

        # Warmup / simulated timing phase (10 replays on original inputs)
        with torch.cuda.stream(s):
            for _ in range(10):
                cg.replay()
        s.synchronize()

        # Post-timing in-place mutation of ALL inputs (x, ids, tw, w13/sw13, w2/sw2, bias, bias_scale) + 50 replays!
        # Alternate wildly between different OOD regimes on EVERY replay to hammer FC1->FC2 TMA visibility!
        total_bit_diffs = 0
        worst_f64_rel = 0.0
        f64_checked = 0
        for rep in range(50):
            # Mutate weights in place every few replays
            if rep % 2 == 0:
                w13_m.copy_(exp_b.w13)
                sw13_m.copy_(exp_b.sw13)
                w2_m.copy_(exp_b.w2)
                sw2_m.copy_(exp_b.sw2)
            else:
                w13_m.copy_(exp_a.w13)
                sw13_m.copy_(exp_a.sw13)
                w2_m.copy_(exp_a.w2)
                sw2_m.copy_(exp_a.sw2)

            # Mutate x, ids, tw, bias, bias_scale in place with wildly different values/routing!
            if rep % 5 == 0:
                # Large scale + flipped sign + shifted experts
                x_m.copy_(torch.randn((M_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) * (-17.5))
                ids_m.copy_(torch.stack([(tok_idx * 5 + j * 9 + rep) % E_cg for j in range(topk_cg)], dim=1))
                tw_m.copy_(torch.rand((M_cg, topk_cg), dtype=torch.float32, device="cuda", generator=g) * 2.0)
            elif rep % 5 == 1:
                # Single hot expert (different expert each time!)
                x_m.copy_(torch.randn((M_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05)
                ids_m.fill_(-1)
                ids_m[:, 0] = (rep * 7) % E_cg
                tw_m.fill_(1.0)
            elif rep % 5 == 2:
                # All -1 routing -> output MUST equal bias * bias_scale!
                x_m.fill_(100.0)
                ids_m.fill_(-1)
                tw_m.fill_(0.5)
            elif rep % 5 == 3:
                # Skewed mixture: half tokens to expert (rep%E), rest spread
                x_m.copy_(torch.randn((M_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) * 3.0)
                ids_m.copy_(torch.stack([(tok_idx + j * 11 + rep) % E_cg for j in range(topk_cg)], dim=1))
                if M_cg >= 4:
                    ids_m[: M_cg // 2, 0] = rep % E_cg
                    ids_m[: M_cg // 2, 1:] = -1
                tw_m.copy_(torch.rand((M_cg, topk_cg), dtype=torch.float32, device="cuda", generator=g))
            else:
                # Tiny subnormal / alternating sign
                x_m.copy_(torch.randn((M_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) * 1e-3)
                ids_m.copy_(torch.stack([(tok_idx * 3 + j + rep) % E_cg for j in range(topk_cg)], dim=1))
                tw_m.fill_(-0.25)

            bias_m.copy_(torch.randn((M_cg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) * (0.5 if rep % 2 == 0 else -2.0))
            bscale_m.copy_(torch.randn((M_cg,), dtype=torch.float32, device="cuda", generator=g))

            with torch.cuda.stream(s):
                cg.replay()
            s.synchronize()
            got_rep = y_cg.clone()

            # Fresh eager call on the EXACT mutated inputs -> MUST be 100% bit-exact!
            eager_rep = fso.moe.layer(x_m, exp_m, ids_m, tw_m, bias=bias_m, bias_scale=bscale_m)
            torch.cuda.synchronize()
            bdiff = int((got_rep.view(torch.uint16) != eager_rep.view(torch.uint16)).sum().item())
            total_bit_diffs += bdiff

            # FP64 reference spot-checks on 3 distinct mutated replays (rep=0, 1, 2) for M<=1024
            if rep in (0, 1, 2) and M_cg <= 1024:
                y_f64 = _fp64_moe_layer_ref(
                    x_m, w13_m, sw13_m, w2_m, sw2_m, ids_m, tw_m,
                    w13_interleaved=exp_m.w13_interleaved, bias=bias_m, bias_scale=bscale_m,
                )
                mf = _err_metrics(got_rep, y_f64)
                worst_f64_rel = max(worst_f64_rel, mf["rel_l2"])
                f64_checked += 1

        ok = (total_bit_diffs == 0) and (worst_f64_rel <= 0.025)
        tr.record(
            f"cudagraph_mut50_M{M_cg}",
            ok,
            f"50x_mut_vs_eager_bit_diffs={total_bit_diffs} worst_f64_rel={worst_f64_rel:.3e}(n={f64_checked})",
        )
        del cg, y_cg, x_m, ids_m, tw_m, bias_m, bscale_m, w13_m, sw13_m, w2_m, sw2_m, exp_m

    # -------------------------------------------------------------------------
    # 2.7 1,000-call stress + alternating shapes + eager/graph interleaving + leak check
    # -------------------------------------------------------------------------
    print("\n--- [2.7] 1,000-call stress + alternating shapes + eager/graph interleaving + VRAM leak check ---", flush=True)
    # Pre-capture graphs for M=16, 256, 1024 on exp_a
    s_st = torch.cuda.Stream()
    s_st.wait_stream(torch.cuda.current_stream())
    graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for Mg in (16, 256, 1024):
        xg = torch.randn((Mg, H_cg), dtype=torch.bfloat16, device="cuda", generator=g)
        tidx = torch.arange(Mg, dtype=torch.int32, device="cuda")
        idg = torch.stack([(tidx + j * 5) % E_cg for j in range(topk_cg)], dim=1).contiguous()
        twg = torch.full((Mg, topk_cg), 0.25, dtype=torch.float32, device="cuda")
        with torch.cuda.stream(s_st):
            _ = fso.moe.layer(xg, exp_a, idg, twg)
        torch.cuda.current_stream().wait_stream(s_st)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s_st):
            yg = fso.moe.layer(xg, exp_a, idg, twg)
        graphs[Mg] = (cg, xg, idg, twg, yg)

    # Pre-allocate inputs for eager shape cycle [1, 4096, 64, 0, 17, 1024] so allocator baseline is exact!
    cycle_M = [1, 4096, 64, 0, 17, 1024]
    eager_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    eager_refs: dict[int, torch.Tensor] = {}
    for Me in cycle_M:
        xe = torch.randn((Me, H_cg), dtype=torch.bfloat16, device="cuda", generator=g) if Me > 0 else torch.empty((0, H_cg), dtype=torch.bfloat16, device="cuda")
        tidx = torch.arange(Me, dtype=torch.int32, device="cuda")
        ide = torch.stack([(tidx + j * 3) % E_cg for j in range(topk_cg)], dim=1).contiguous() if Me > 0 else torch.empty((0, topk_cg), dtype=torch.int32, device="cuda")
        twe = torch.full((Me, topk_cg), 0.25, dtype=torch.float32, device="cuda") if Me > 0 else torch.empty((0, topk_cg), dtype=torch.float32, device="cuda")
        eager_inputs[Me] = (xe, ide, twe)
        # Warmup once so caching allocator pool reaches steady state BEFORE baseline snapshot
        eager_refs[Me] = fso.moe.layer(xe, exp_a, ide, twe).cpu()
    torch.cuda.synchronize()
    gc.collect()
    mem_alloc_0 = torch.cuda.memory_allocated()
    mem_res_0 = torch.cuda.memory_reserved()

    stress_err = 0
    for it in range(1000):
        Me = cycle_M[it % len(cycle_M)]
        if it % 4 == 3 and Me in graphs:
            cg, xg, idg, twg, yg = graphs[Me]
            with torch.cuda.stream(s_st):
                cg.replay()
            if it >= 990:
                s_st.synchronize()
                y_chk = fso.moe.layer(xg, exp_a, idg, twg)
                torch.cuda.synchronize()
                if not torch.equal(yg.view(torch.uint16), y_chk.view(torch.uint16)):
                    stress_err += 1
                del y_chk
        else:
            xe, ide, twe = eager_inputs[Me]
            yo = fso.moe.layer(xe, exp_a, ide, twe)
            if it % 200 == 0 or it >= 994:
                torch.cuda.synchronize()
                if Me > 0 and not torch.equal(yo.cpu().view(torch.uint16), eager_refs[Me].view(torch.uint16)):
                    stress_err += 1
            del yo

    torch.cuda.synchronize()
    gc.collect()
    mem_alloc_1 = torch.cuda.memory_allocated()
    mem_res_1 = torch.cuda.memory_reserved()
    alloc_delta = mem_alloc_1 - mem_alloc_0
    res_delta = mem_res_1 - mem_res_0
    tr.record(
        "stress_1000_alt_shapes_eager_graph_leak",
        stress_err == 0 and alloc_delta == 0 and res_delta == 0,
        f"errs={stress_err} alloc_delta={alloc_delta}B res_delta={res_delta}B",
    )

    return tr.summary()


# =============================================================================
# SUITE 3: b2_regression (Closure Verification of ALL Stage B2 Confirmed Findings)
# =============================================================================

def _run_suite_b2_regression(mode: str, ref_path: str | None) -> int:
    import fish_scales_ops as fso
    import fish_scales_ops.compat as compat
    import tvm_ffi

    tr = AuditTracker(f"b2_regression({mode})")
    ref_out: dict[str, Any] = {}
    ref_in: dict[str, Any] = torch.load(ref_path, map_location="cpu") if (mode == "check" and ref_path and os.path.exists(ref_path)) else {}
    g = torch.Generator(device="cuda").manual_seed(202612061)
    mod = tvm_ffi.load_module(str(PROD_SO)) if mode == "check" else None

    # -------------------------------------------------------------------------
    # 3.1 QOut (`fso.dense.linear_quantized` + direct all 4 qout kernels)
    # -------------------------------------------------------------------------
    print("\n--- [3.1] QOut Closure (N in {128, 256, 1280, 5120}, bias+gelu_erf, 0xFF poison, WAR 50x, graph) ---", flush=True)
    for M, N, K in [(17, 128, 256), (65, 256, 512), (129, 1280, 1280), (512, 5120, 1280), (4096, 1280, 512)]:
        x_bf = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=g) * 1.5
        w_bf = torch.randn((N, K), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
        xq, sx = compat.quantize_1x32_fp8(x_bf)
        wq, sw = compat.quantize_1x32_fp8(w_bf)
        dw = fso.dense.prepare_weight(w_bf, format="mxfp8")
        # Odd-offset 2B aligned bias!
        b_buf = torch.randn((N + 1,), dtype=torch.bfloat16, device="cuda", generator=g)
        bias_odd = b_buf[1 : 1 + N]
        assert bias_odd.data_ptr() % 4 == 2
        bias_c = bias_odd.contiguous().clone()

        # Poison allocator before linear_quantized!
        m_pad = ((M + 127) // 128) * 128
        p_q = torch.full((M * N + m_pad * (N // 128) * 4,), 0xFF, dtype=torch.uint8, device="cuda")
        del p_q
        try:
            oq, os_ = fso.dense.linear_quantized(xq, dw, x_scale=sx, bias=bias_odd if mode == "check" else bias_c, activation="gelu_erf")
            torch.cuda.synchronize()
        except Exception as e:
            tr.record(f"qout_api_M{M}_N{N}_K{K}", False, f"CRASH: {e}")
            continue

        if mode == "ref":
            ref_out[f"qout_M{M}_N{N}_K{K}"] = (oq.cpu().view(torch.uint8), os_.cpu())
            tr.record(f"qout_api_M{M}_N{N}_K{K}", True, "0.3.0 ref saved")
            continue

        # Check padded scale rows == 0 and FP64 reference!
        got_s_u8, pad_w = _unpack_sm100_scales_u8(os_, M, N)
        pad_nz = int((pad_w != 0).sum().item())
        ok_f64 = True
        f64_msg = ""
        if M <= 512:
            rq_u8, rs_u8 = _fp64_qout_ref(xq, dw.weight, sx, dw.scale, bias=bias_c, act_kind=1)
            s_diff = int((got_s_u8 != rs_u8).sum().item())
            # Dequantized comparison (handles <=1 ULP gelu_erf/FP8 tie-break transparently)
            deq_got = _dequant_mxfp8_2d_fp64(oq, os_)
            deq_ref = _dequant_mxfp8_2d_fp64(rq_u8.view(torch.float8_e4m3fn), _pack_sm100_scales_from_u8(rs_u8))
            mf = _err_metrics(deq_got, deq_ref)
            ok_f64 = (s_diff <= max(2, int(0.001 * rs_u8.numel())) and mf["rel_l2"] <= 1e-2 and mf["nan_mis"] == 0)
            f64_msg = f" f64(s_diff={s_diff},deq_rel={mf['rel_l2']:.3e})"
        ok_030 = True
        d030 = ""
        if f"qout_M{M}_N{N}_K{K}" in ref_in:
            rq0, rs0 = ref_in[f"qout_M{M}_N{N}_K{K}"]
            qd0 = int((oq.cpu().view(torch.uint8) != rq0).sum().item())
            sd0 = int((os_.cpu().reshape(-1) != rs0.reshape(-1)).sum().item())
            # Allow tiny FP32 erff ULP tie-breaks if any, but verify dequantized parity < 1e-3
            if qd0 > 0 or sd0 > 0:
                d_g = _dequant_mxfp8_2d_fp64(oq, os_)
                d_0 = _dequant_mxfp8_2d_fp64(rq0.view(torch.float8_e4m3fn), rs0)
                m0 = _err_metrics(d_g, d_0)
                ok_030 = m0["rel_l2"] <= 5e-3 and m0["nan_mis"] == 0
                d030 = f" vs030(qd={qd0},sd={sd0},rel={m0['rel_l2']:.3e})"
            else:
                d030 = " vs030=BIT_EXACT"

        tr.record(f"qout_api_M{M}_N{N}_K{K}", pad_nz == 0 and ok_f64 and ok_030, f"pad_nz={pad_nz}{f64_msg}{d030}")

        # Direct call ALL applicable QOut kernels (incl. 2-SM & k256!) with 0xFF-poisoned out_q & out_sf!
        sx_u8 = sx.view(torch.uint8).reshape(-1)
        sw_u8 = dw.scale.view(torch.uint8).reshape(-1)
        for kn in ("sm100_qout_128x128_c1x1", "sm100_qout_256x128_c2x1", "sm100_qout_128x128_k256_c1x1", "sm100_qout_256x128_k256_c2x1"):
            if "_k256_" in kn and K % 256 != 0:
                continue
            mac = 74 if "_c2x1" in kn else 148
            oq_d = torch.empty((M, N), dtype=torch.float8_e4m3fn, device="cuda")
            oq_d.view(torch.uint8).fill_(0xFF)
            os_d = torch.full((m_pad * (N // 128),), -1, dtype=torch.int32, device="cuda")
            mod[kn](xq, dw.weight, oq_d.view(torch.uint32).reshape(-1), os_d, sx_u8, sw_u8, bias_odd, 1, 1, mac)
            torch.cuda.synchronize()
            _, pad_d = _unpack_sm100_scales_u8(os_d, M, N)
            pnz = int((pad_d != 0).sum().item())
            qd_vs = int((oq_d.view(torch.uint8) != oq.view(torch.uint8)).sum().item())
            sd_vs = int((os_d != os_.reshape(-1)).sum().item())
            # Note: k256 vs k128 has identical K-accumulation in FP32 (tcgen05 MMA), check exact or near-exact!
            if "_k256_" in kn and (qd_vs > 0 or sd_vs > 0):
                d_g = _dequant_mxfp8_2d_fp64(oq_d, os_d)
                d_r = _dequant_mxfp8_2d_fp64(oq, os_)
                mk = _err_metrics(d_g, d_r)
                ok_d = (pnz == 0 and mk["rel_l2"] <= 1e-3)
                msg_d = f"pad_nz={pnz} vs_api(qd={qd_vs},sd={sd_vs},rel={mk['rel_l2']:.3e})"
            else:
                ok_d = (pnz == 0 and qd_vs == 0 and sd_vs == 0)
                msg_d = f"pad_nz={pnz} vs_api(qd={qd_vs},sd={sd_vs})"
            tr.record(f"qout_direct_{kn}_M{M}_N{N}_K{K}", ok_d, msg_d)

    # 3.1b QOut multi-tile alternating 1e-3 / 1e+3 scales (50x WAR race stress!) + CUDA Graph mutation at N=256, 1280!
    if mode == "check":
        for M_w, N_w, K_w in [(512, 1280, 256), (1024, 5120, 256)]:
            x_w = torch.randn((M_w, K_w), dtype=torch.bfloat16, device="cuda", generator=g)
            # Alternating 128-row blocks: 1e-3 vs 1e+3 scale contrast!
            for r0 in range(0, M_w, 128):
                x_w[r0 : r0 + 128] *= 1e-3 if ((r0 // 128) % 2 == 0) else 1e3
            w_w = torch.randn((N_w, K_w), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
            for c0 in range(0, N_w, 128):
                w_w[c0 : c0 + 128] *= 1e3 if ((c0 // 128) % 2 == 0) else 1e-3
            xq_w, sx_w = compat.quantize_1x32_fp8(x_w)
            dw_w = fso.dense.prepare_weight(w_w, format="mxfp8")
            bias_w = torch.randn((N_w,), dtype=torch.bfloat16, device="cuda", generator=g)
            m_pad = ((M_w + 127) // 128) * 128
            for kn in ("sm100_qout_128x128_c1x1", "sm100_qout_256x128_c2x1"):
                mac = 74 if "_c2x1" in kn else 148
                oq0 = torch.empty((M_w, N_w), dtype=torch.float8_e4m3fn, device="cuda")
                os0 = torch.full((m_pad * (N_w // 128),), -1, dtype=torch.int32, device="cuda")
                mod[kn](xq_w, dw_w.weight, oq0.view(torch.uint32).reshape(-1), os0, sx_w.view(torch.uint8).reshape(-1), dw_w.scale.view(torch.uint8).reshape(-1), bias_w, 1, 1, mac)
                torch.cuda.synchronize()
                mismatches = 0
                for _ in range(50):
                    oq_r = torch.empty((M_w, N_w), dtype=torch.float8_e4m3fn, device="cuda")
                    os_r = torch.full((m_pad * (N_w // 128),), -1, dtype=torch.int32, device="cuda")
                    mod[kn](xq_w, dw_w.weight, oq_r.view(torch.uint32).reshape(-1), os_r, sx_w.view(torch.uint8).reshape(-1), dw_w.scale.view(torch.uint8).reshape(-1), bias_w, 1, 1, mac)
                    torch.cuda.synchronize()
                    if (not torch.equal(oq_r.view(torch.uint8), oq0.view(torch.uint8))) or (not torch.equal(os_r, os0)):
                        mismatches += 1
                tr.record(f"qout_war50_{kn}_M{M_w}_N{N_w}", mismatches == 0, f"50x_alt_1e-3_1e3_mismatches={mismatches}")

        # QOut CUDA Graph in-place mutation at N=256 and N=1280!
        for N_g in (256, 1280):
            M_g, K_g = 129, 256
            x1 = torch.randn((M_g, K_g), dtype=torch.bfloat16, device="cuda", generator=g)
            w1 = torch.randn((N_g, K_g), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
            xq1, sx1 = compat.quantize_1x32_fp8(x1)
            dw1 = fso.dense.prepare_weight(w1, format="mxfp8")
            b1 = torch.randn((N_g,), dtype=torch.bfloat16, device="cuda", generator=g)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _ = fso.dense.linear_quantized(xq1, dw1, x_scale=sx1, bias=b1, activation="gelu_erf")
            torch.cuda.current_stream().wait_stream(s)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=s):
                oq_g, os_g = fso.dense.linear_quantized(xq1, dw1, x_scale=sx1, bias=b1, activation="gelu_erf")
            # Mutate ALL inputs in place
            x2 = torch.randn((M_g, K_g), dtype=torch.bfloat16, device="cuda", generator=g) * -5.0
            xq2, sx2 = compat.quantize_1x32_fp8(x2)
            xq1.copy_(xq2)
            sx1.copy_(sx2)
            b1.copy_(torch.randn((N_g,), dtype=torch.bfloat16, device="cuda", generator=g) * 3.0)
            with torch.cuda.stream(s):
                cg.replay()
            s.synchronize()
            oq_e, os_e = fso.dense.linear_quantized(xq1, dw1, x_scale=sx1, bias=b1, activation="gelu_erf")
            torch.cuda.synchronize()
            ok_g = torch.equal(oq_g.view(torch.uint8), oq_e.view(torch.uint8)) and torch.equal(os_g, os_e)
            tr.record(f"qout_cudagraph_mut_N{N_g}", ok_g, f"q_eq={torch.equal(oq_g.view(torch.uint8), oq_e.view(torch.uint8))} s_eq={torch.equal(os_g, os_e)}")

    # -------------------------------------------------------------------------
    # 3.2 PeakGemm NoSmem at N % 32 == 16 (N=144, 240, 272) with 0x5A5A guard sentinel!
    # -------------------------------------------------------------------------
    if mode == "check":
        print("\n--- [3.2] PeakGemm NoSmem N%32==16 OOB guard (N=144, 240, 272) + K256 + _epi ---", flush=True)
        for N_ns in (144, 240, 272):
            M_ns, K_ns = 256, 512
            x_bf = torch.randn((M_ns, K_ns), dtype=torch.bfloat16, device="cuda", generator=g)
            w_bf = torch.randn((N_ns, K_ns), dtype=torch.bfloat16, device="cuda", generator=g)
            xq, sx = compat.quantize_1x32_fp8(x_bf)
            wq, sw = compat.quantize_1x32_fp8(w_bf)
            guard_elems = 256
            out_buf = torch.empty((M_ns * N_ns + guard_elems,), dtype=torch.bfloat16, device="cuda")
            out_buf.view(torch.uint16).fill_(0x5A5A)
            out_v = out_buf[: M_ns * N_ns].view(M_ns, N_ns)
            dummy_b = torch.zeros((1,), dtype=torch.bfloat16, device="cuda")
            dummy_r = torch.zeros((1, 1), dtype=torch.bfloat16, device="cuda")
            mod["sm100_peak_256x256_c2x1_ns_clc_sw8_id"](
                xq, wq, out_v, sx.view(torch.uint8).reshape(-1), sw.view(torch.uint8).reshape(-1),
                dummy_b, dummy_r, 0, 0, 0, 74,
            )
            torch.cuda.synchronize()
            guard_corrupted = int((out_buf[M_ns * N_ns :].view(torch.uint16) != 0x5A5A).sum().item())
            ref_f64 = _fp64_dense_ref(xq, wq, sx, sw)
            mf = _err_metrics(out_v, ref_f64)
            tr.record(
                f"peak_nosmem_N{N_ns}_oob_guard",
                guard_corrupted == 0 and mf["rel_l2"] <= 1e-3 and mf["nan_mis"] == 0,
                f"guard_corrupted={guard_corrupted}/{guard_elems} f64(max={mf['max_abs']:.3e},rel={mf['rel_l2']:.3e})",
            )

        # Also test PeakGemm K256 + _epi with odd-offset bias on N=1280, 5120
        for kn in ("sm100_peak_256x192_k256_c2x1_epi", "sm100_peak_256x192_c2x1_epi", "sm100_peak_256x256_c2x1_clc_sw4_epi", "sm100_peak_128x192_c1x1_epi"):
            M_pk, N_pk, K_pk = 257, 1280, 512
            x_bf = torch.randn((M_pk, K_pk), dtype=torch.bfloat16, device="cuda", generator=g)
            w_bf = torch.randn((N_pk, K_pk), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
            xq, sx = compat.quantize_1x32_fp8(x_bf)
            wq, sw = compat.quantize_1x32_fp8(w_bf)
            b_buf = torch.arange(N_pk + 1, dtype=torch.bfloat16, device="cuda") * 0.0625
            b_odd = b_buf[1 : 1 + N_pk]
            res = torch.randn((M_pk, N_pk), dtype=torch.bfloat16, device="cuda", generator=g)
            out_pk = torch.empty((M_pk, N_pk), dtype=torch.bfloat16, device="cuda")
            mac = 148 if "_c1x1_" in kn else 74
            mod[kn](xq, wq, out_pk, sx.view(torch.uint8).reshape(-1), sw.view(torch.uint8).reshape(-1), b_odd, res, 1, 1, 1, mac)
            torch.cuda.synchronize()
            ref_f64 = _fp64_dense_ref(xq, wq, sx, sw, bias=b_odd.contiguous().clone(), res=res, act_kind=1)
            mf = _err_metrics(out_pk, ref_f64)
            tr.record(f"peak_epi_odd_{kn}", mf["rel_l2"] <= 2e-3 and mf["nan_mis"] == 0, f"f64(max={mf['max_abs']:.3e},rel={mf['rel_l2']:.3e})")

    # -------------------------------------------------------------------------
    # 3.3 Swap-AB `_epi` ALL 14 kernels: hoisted bias + narrow-tile SFB (M > tile_n) + Split-K K-tails + odd-offset bias!
    # -------------------------------------------------------------------------
    if mode == "check":
        print("\n--- [3.3] Swap-AB _epi Closure (ALL 14 kernels: distinct bias, residual, odd-offset, M=1..128, K=128..640) ---", flush=True)
        sk_epi_kernels = [
            "sm100_sk_128x8_s2_epi", "sm100_sk_128x8_s4_epi",
            "sm100_sk_128x16_s2_epi", "sm100_sk_128x16_s4_epi",
            "sm100_sk_128x32_s2_epi", "sm100_sk_128x32_s4_epi",
            "sm100_sk_128x64_s2_epi", "sm100_sk_128x64_s4_epi",
        ]
        sp_epi_kernels = [
            "sm100_sp_128x8_epi", "sm100_sp_128x16_epi",
            "sm100_sp_128x32_epi", "sm100_sp_128x64_epi",
            "sm100_sp_256x64_c2x1_epi", "sm100_sp_256x128_c2x1_epi",
        ]
        N_sw = 256
        # Distinct bias = arange(N) + odd-element-offset!
        b_buf = torch.arange(N_sw + 1, dtype=torch.bfloat16, device="cuda") * 0.25
        b_odd = b_buf[1 : 1 + N_sw]
        assert b_odd.data_ptr() % 4 == 2

        # (a) M sweep across {1, 8, 16, 32, 64, 128} on ALL 14 Swap-AB _epi kernels (hits narrow-tile SFB M > tile_n!)
        for M_sw in (1, 8, 16, 32, 64, 128):
            K_sw = 512
            x_bf = torch.randn((M_sw, K_sw), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
            w_bf = torch.randn((N_sw, K_sw), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
            xq, sx = compat.quantize_1x32_fp8(x_bf)
            wq, sw = compat.quantize_1x32_fp8(w_bf)
            res = torch.randn((M_sw, N_sw), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
            ref_f64 = _fp64_dense_ref(xq, wq, sx, sw, bias=b_odd.contiguous().clone(), res=res, act_kind=1)
            sx_u8 = sx.view(torch.uint8).reshape(-1)
            sw_u8 = sw.view(torch.uint8).reshape(-1)

            fails_m = []
            worst_rel = 0.0
            for kn in sk_epi_kernels + sp_epi_kernels:
                out_sw = torch.empty((M_sw, N_sw), dtype=torch.bfloat16, device="cuda")
                if kn.startswith("sm100_sk_"):
                    mod[kn](wq, xq, out_sw, sw_u8, sx_u8, b_odd, res, 1, 1, 1, 0)
                else:
                    mac = 74 if "_c2x1_" in kn else 148
                    mod[kn](wq, xq, out_sw, sw_u8, sx_u8, b_odd, res, 1, 1, 1, 0, mac)
                torch.cuda.synchronize()
                mf = _err_metrics(out_sw, ref_f64)
                worst_rel = max(worst_rel, mf["rel_l2"])
                if mf["rel_l2"] > 2e-3 or mf["nan_mis"] > 0 or mf["inf_mis"] > 0:
                    fails_m.append(f"{kn}(rel={mf['rel_l2']:.3e},max={mf['max_abs']:.2f})")
            tr.record(
                f"swapab_all14_epi_M{M_sw}_K{K_sw}",
                len(fails_m) == 0,
                f"14/14 pass worst_rel={worst_rel:.3e}" if not fails_m else f"FAIL {len(fails_m)}/14: {'; '.join(fails_m[:4])}",
            )

        # (b) Split-K K-tail & K_tiles < S check: K in {128, 256, 384, 640} on ALL 8 Split-K _epi kernels!
        for K_sk in (128, 256, 384, 640):
            M_sk = 33  # > 8, 16, 32 AND non-multiple of 16!
            x_bf = torch.randn((M_sk, K_sk), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
            w_bf = torch.randn((N_sw, K_sk), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
            xq, sx = compat.quantize_1x32_fp8(x_bf)
            wq, sw = compat.quantize_1x32_fp8(w_bf)
            res = torch.randn((M_sk, N_sw), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
            ref_f64 = _fp64_dense_ref(xq, wq, sx, sw, bias=b_odd.contiguous().clone(), res=res, act_kind=1)
            sx_u8 = sx.view(torch.uint8).reshape(-1)
            sw_u8 = sw.view(torch.uint8).reshape(-1)
            fails_k = []
            worst_rel = 0.0
            for kn in sk_epi_kernels:
                out_sw = torch.empty((M_sk, N_sw), dtype=torch.bfloat16, device="cuda")
                mod[kn](wq, xq, out_sw, sw_u8, sx_u8, b_odd, res, 1, 1, 1, 0)
                torch.cuda.synchronize()
                mf = _err_metrics(out_sw, ref_f64)
                worst_rel = max(worst_rel, mf["rel_l2"])
                if mf["rel_l2"] > 2e-3 or mf["nan_mis"] > 0 or mf["inf_mis"] > 0:
                    fails_k.append(f"{kn}(rel={mf['rel_l2']:.3e},max={mf['max_abs']:.2f})")
            tr.record(
                f"swapab_splitk_K{K_sk}_M{M_sk}",
                len(fails_k) == 0,
                f"8/8 pass worst_rel={worst_rel:.3e}" if not fails_k else f"FAIL {len(fails_k)}/8: {'; '.join(fails_k[:4])}",
            )

        # (c) End-to-end fso.dense.linear with odd-offset bias + residual + gelu_erf across M=1..128, K=128..640
        for M_dl, K_dl in [(1, 128), (8, 384), (16, 640), (32, 256), (64, 384), (128, 640)]:
            x_bf = torch.randn((M_dl, K_dl), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
            w_bf = torch.randn((N_sw, K_dl), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
            xq, sx = compat.quantize_1x32_fp8(x_bf)
            dw = fso.dense.prepare_weight(w_bf, format="mxfp8")
            res = torch.randn((M_dl, N_sw), dtype=torch.bfloat16, device="cuda", generator=g)
            y_dl = fso.dense.linear(xq, dw, x_scale=sx, bias=b_odd, residual=res, activation="gelu_erf")
            torch.cuda.synchronize()
            ref_f64 = _fp64_dense_ref(xq, dw.weight, sx, dw.scale, bias=b_odd.contiguous().clone(), res=res, act_kind=1)
            mf = _err_metrics(y_dl, ref_f64)
            tr.record(
                f"dense_linear_api_M{M_dl}_N{N_sw}_K{K_dl}",
                mf["rel_l2"] <= 2e-3 and mf["nan_mis"] == 0,
                f"f64(max={mf['max_abs']:.3e},rel={mf['rel_l2']:.3e})",
            )

    # -------------------------------------------------------------------------
    # 3.4 Router moe_router_topk & moe_topk_from_logits on all-NaN & all--Inf logits (INT32_MAX parity!)
    # -------------------------------------------------------------------------
    print("\n--- [3.4] Router moe_router_topk / moe_topk_from_logits all-NaN & all--Inf (INT32_MAX parity vs 0.3.0) ---", flush=True)
    E_rt, topk_rt = 64, 4
    for dt_name, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16), ("f32", torch.float32)]:
        logits = torch.randn((8, E_rt), dtype=dt, device="cuda", generator=g)
        logits[0].fill_(float("nan"))        # all NaN
        logits[1].fill_(float("-inf"))       # all -Inf
        logits[2].fill_(float("nan"))
        logits[2, 13] = 2.0                  # 1 finite + rest NaN (slots 1..3 must be INT32_MAX!)
        logits[3].fill_(float("-inf"))
        logits[3, 5] = -3.0                  # 1 finite + rest -Inf (slots 1..3 must be INT32_MAX!)
        logits[4].fill_(0.0)                 # exact ties -> [0, 1, 2, 3]
        logits[5, 7] = float("inf")          # single +Inf
        logits[6] = torch.linspace(-500.0, 500.0, E_rt, dtype=dt, device="cuda")
        emap = torch.arange(E_rt + 1, dtype=torch.int32, device="cuda")
        emap[E_rt] = -1

        for renorm in (True, False):
            for use_emap in (False, True):
                rname = f"router_{dt_name}_ren{int(renorm)}_em{int(use_emap)}"
                ids_r, w_r, _ = compat.moe_topk_from_logits(
                    logits, topk_rt, renormalize=renorm, expert_map=(emap if use_emap else None)
                )
                torch.cuda.synchronize()
                if mode == "ref":
                    ref_out[rname] = (ids_r.cpu(), w_r.cpu())
                    tr.record(rname, True, "0.3.0 ref saved")
                    continue

                ic = ids_r.cpu()
                # Row 0 (all-NaN) & Row 1 (all--Inf): ALL 4 slots MUST be INT32_MAX!
                ok_nan = bool((ic[0] == INT32_MAX).all().item())
                ok_ninf = bool((ic[1] == INT32_MAX).all().item())
                # Row 2 (1 finite=13 + rest NaN) & Row 3 (1 finite=5 + rest -Inf)
                ok_r2 = (int(ic[2, 0].item()) == 13) and bool((ic[2, 1:] == INT32_MAX).all().item())
                ok_r3 = (int(ic[3, 0].item()) == 5) and bool((ic[3, 1:] == INT32_MAX).all().item())
                # Row 4 (ties): [0, 1, 2, 3]
                ok_ties = ic[4].tolist() == [0, 1, 2, 3]
                ok_030 = True
                d030 = ""
                if rname in ref_in:
                    r_ids, r_w = ref_in[rname]
                    id_eq = torch.equal(ic, r_ids)
                    wm = _err_metrics(w_r, r_w)
                    ok_030 = id_eq and (wm["nan_mis"] == 0 and wm["inf_mis"] == 0 and wm["max_abs"] <= 1e-5)
                    if not ok_030:
                        d030 = f" vs030(id_eq={id_eq},w_max={wm['max_abs']:.3e},got0={ic[0].tolist()},ref0={r_ids[0].tolist()})"
                tr.record(
                    rname,
                    ok_nan and ok_ninf and ok_r2 and ok_r3 and ok_ties and ok_030,
                    f"nan={ic[0].tolist()} ninf={ic[1].tolist()} r2={ic[2].tolist()} r3={ic[3].tolist()}{d030}",
                )

    # Also test `compat.moe_router_topk(hidden, router_weight, ...)` -> `fso.moe.layer` end-to-end with NaN hidden rows!
    if mode == "check":
        H_rt, I_rt = 256, 128
        h_rt = torch.randn((8, H_rt), dtype=torch.bfloat16, device="cuda", generator=g)
        h_rt[0].fill_(float("nan"))  # produces all-NaN logits via linear!
        rw_rt = torch.randn((E_rt, H_rt), dtype=torch.bfloat16, device="cuda", generator=g)
        ids_e2e, w_e2e, _ = compat.moe_router_topk(h_rt, rw_rt, topk_rt)
        w13_rt = torch.randn((E_rt, 2 * I_rt, H_rt), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
        w2_rt = torch.randn((E_rt, H_rt, I_rt), dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
        exp_rt = fso.moe.prepare_experts(w13_rt, w2_rt, format="mxfp8")
        y_e2e = fso.moe.layer(h_rt, exp_rt, ids_e2e, w_e2e)
        torch.cuda.synchronize()
        # Token 0 got INT32_MAX -> safely dropped -> output row 0 MUST be exact 0.0, and tokens 1..7 MUST be finite!
        ok_ids = bool((ids_e2e[0].cpu() == INT32_MAX).all().item())
        ok_row0 = bool((y_e2e[0].cpu().view(torch.uint16) == 0).all().item())
        ok_rest = bool(torch.isfinite(y_e2e[1:].cpu()).all().item())
        tr.record(
            "router_topk_e2e_nan_drop_to_zero",
            ok_ids and ok_row0 and ok_rest,
            f"row0_ids={ids_e2e[0].cpu().tolist()} row0_exact_zero={ok_row0} rows1..7_finite={ok_rest}",
        )

    if mode == "ref" and ref_path:
        torch.save(ref_out, ref_path)
        print(f"Saved 0.3.0 ref -> {ref_path}", flush=True)
    return tr.summary()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["moe_glue", "moe_gemm_edges", "moe_prefill_graph", "b2_regression"])
    ap.add_argument("--mode", default="check", choices=["ref", "check"])
    ap.add_argument("--ref", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"=== probe_b3_moe_adversarial.py suite={args.suite} mode={args.mode} device={torch.cuda.get_device_name(0)} ===", flush=True)
    if args.suite == "moe_glue":
        rc = _run_suite_moe_glue(args.mode, args.ref)
    elif args.suite == "moe_gemm_edges":
        rc = _run_suite_moe_gemm_edges(args.mode, args.ref)
    elif args.suite == "moe_prefill_graph":
        rc = _run_suite_moe_prefill_graph(args.mode, args.ref)
    else:
        rc = _run_suite_b2_regression(args.mode, args.ref)
    dt = time.perf_counter() - t0
    print(f"Elapsed: {dt:.2f}s", flush=True)
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
