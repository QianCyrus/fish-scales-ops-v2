"""Correctness, OOD, CUDA-Graph, and 0.3.0 bit-exact parity tests for quantization & repack ops."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import fish_scales_ops as fso
from tests.utils import arch as arch_utils
from tests.utils.check import assert_bit_exact, assert_close
from tests.utils.inputs import make_quant_inputs
from tests.utils.subproc_030 import Fso030Session

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _dequant_1x32_fp32_scales(q: torch.Tensor, scales_f32: torch.Tensor) -> torch.Tensor:
    """Dequantize 1x32 FP8 + K-major FP32 scales (stored as [k_blocks, m_pad] flat inside [m_pad, k_blocks])."""
    m, k = int(q.shape[0]), int(q.shape[1])
    m_pad = int(scales_f32.shape[0])
    kb = k // 32
    qf = q.to(torch.float64).reshape(m, kb, 32)
    sf = scales_f32.reshape(kb, m_pad).t()[:m].to(torch.float64).unsqueeze(-1)
    return (qf * sf).reshape(m, k)


def _unpack_1x32_packed_i32_u8(packed_i32: torch.Tensor, m: int, k: int, sm_major: int) -> torch.Tensor:
    """Unpack packed int32 UE8M0 scales into ``[m, k // 32]`` uint8 exponent bytes."""
    from tests.utils.refs import _unpack_sm100_scales_u8

    dev = packed_i32.device
    if sm_major == 12:
        # packed_i32 is [m_pad, kp] view of [kp, m_pad]; copy into fresh [m, kp] so stride(-1) == 1 even when m==1, kp==1.
        buf = torch.empty((m, k // 128), dtype=torch.int32, device=dev)
        buf.copy_(packed_i32[:m])
        return buf.view(torch.uint8).reshape(m, k // 32)
    return _unpack_sm100_scales_u8(packed_i32, 1, m, k).squeeze(0).to(dev)


def _dequant_1x32_packed_i32(q: torch.Tensor, packed_i32: torch.Tensor, sm_major: int) -> torch.Tensor:
    """Dequantize 1x32 FP8 + packed int32 UE8M0 scales (SM120 2D [m_pad, kp] or SM100 1D atom layout)."""
    m, k = int(q.shape[0]), int(q.shape[1])
    dev = q.device
    sw_u8 = _unpack_1x32_packed_i32_u8(packed_i32, m, k, sm_major)
    exps = sw_u8.to(torch.int64) - 127
    sf = torch.ldexp(torch.ones((m, k // 32), dtype=torch.float64, device=dev), exps)
    sf = torch.where(sw_u8 == 255, torch.full_like(sf, float("nan")), sf)
    qf = q.to(torch.float64).reshape(m, k // 32, 32)
    return (qf * sf.unsqueeze(-1)).reshape(m, k)


def _dequant_1x128_fp32_scales(q: torch.Tensor, scales_f32: torch.Tensor) -> torch.Tensor:
    """Dequantize 1x128 FP8 + K-major FP32 scales."""
    m, k = int(q.shape[0]), int(q.shape[1])
    m_pad = int(scales_f32.shape[0])
    kb = (k + 127) // 128
    k_pad = kb * 128
    qf = F.pad(q.to(torch.float64), (0, k_pad - k)).reshape(m, kb, 128)
    sf = scales_f32.reshape(kb, m_pad).t()[:m].to(torch.float64).unsqueeze(-1)
    return (qf * sf).reshape(m, k_pad)[:, :k]


def _dequant_128x128_fp32_scales(wq: torch.Tensor, sw_f32: torch.Tensor) -> torch.Tensor:
    """Dequantize 128x128 block-FP8 weight tensor + FP32 block scales."""
    n, k = int(wq.shape[0]), int(wq.shape[1])
    nb, kb = (n + 127) // 128, (k + 127) // 128
    n_pad, k_pad = nb * 128, kb * 128
    wf = F.pad(wq.to(torch.float64), (0, k_pad - k, 0, n_pad - n)).reshape(nb, 128, kb, 128)
    sf = sw_f32.to(torch.float64).reshape(nb, 1, kb, 1)
    return (wf * sf).reshape(n_pad, k_pad)[:n, :k]


@pytest.mark.sm100
@pytest.mark.sm120
def test_quantize_1x32_and_packed_blackwell() -> None:
    """Verify quantize_1x32, quantize_1x32_packed, dense.quantize_activation, and repack_mxfp8_scales."""
    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()

    for m, k, ood in (
        (0, 128, False),
        (1, 128, True),
        (3, 256, True),
        (4, 384, False),
        (7, 512, True),
        (16, 640, False),
        (127, 1280, True),
        (256, 4096, False),
    ):
        inp = make_quant_inputs(m, k, device=dev, seed=m * 31 + k, ood=ood)
        x = inp.x
        for ue in (False, True):
            q, s = ops.quantize_1x32(x, ue)
            assert q.dtype == torch.float8_e4m3fn and tuple(q.shape) == (m, k)
            m_pad = (m + 3) & ~3
            assert s.dtype == torch.float32 and tuple(s.shape) == (m_pad, k // 32)
            if m > 0:
                deq = _dequant_1x32_fp32_scales(q, s)
                assert_close(
                    deq.to(torch.bfloat16),
                    x,
                    dtype="mxfp8",
                    min_cos=0.995 if not ood else 0.99,
                    max_rel_l2=0.10 if not ood else 0.12,
                    msg=f"q1x32 m={m} k={k} ue={ue} ood={ood}",
                )

        qp, sp = fso.compat.quantize_1x32_fp8(x)
        qa, sa = fso.dense.quantize_activation(x)
        assert_bit_exact(qa.view(torch.uint8), qp.view(torch.uint8), msg=f"qa!=qp m={m} k={k}")
        assert_bit_exact(sa, sp, check_stride=(m > 0), msg=f"sa!=sp m={m} k={k}")

        if m > 0:
            deq_p = _dequant_1x32_packed_i32(qp, sp, sm)
            assert_close(
                deq_p.to(torch.bfloat16),
                x,
                dtype="mxfp8",
                min_cos=0.995 if not ood else 0.99,
                max_rel_l2=0.10 if not ood else 0.12,
                msg=f"q1x32_packed m={m} k={k} ood={ood}",
            )

            q32, s32 = ops.quantize_1x32(x, True)
            sr = ops.repack_mxfp8_scales(s32)
            assert_bit_exact(q32.view(torch.uint8), qp.view(torch.uint8), msg=f"q32!=qp m={m} k={k}")
            assert_bit_exact(sr, sp, check_stride=True, msg=f"repack!=sp sm{sm} m={m} k={k}")

            # Feed repacked scales directly into linear_mxfp8_raw on BOTH SM120 and SM100.
            w_chk = (torch.randn((128, k), device=dev, dtype=torch.float32) / (k ** 0.5)).to(torch.bfloat16)
            dw_chk = fso.dense.prepare_weight(w_chk, format="mxfp8")
            y_repack = ops.linear_mxfp8_raw(q32, dw_chk.weight, sr, dw_chk.scale)
            y_packed = ops.linear_mxfp8_raw(qp, dw_chk.weight, sp, dw_chk.scale)
            assert_bit_exact(y_repack, y_packed, msg=f"linear_mxfp8_raw(repack)!=packed sm{sm} m={m} k={k}")


@pytest.mark.sm100
@pytest.mark.sm120
def test_silu_chunk_mul_quantize_1x32_blackwell() -> None:
    """Verify fused SiLU*up + 1x32 MXFP8 quantization (ue=True and ue=False, normal and OOD) against FP64."""
    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")

    sm = arch_utils.current_sm_major()
    for m, inter, ood in ((1, 128, False), (37, 512, True), (128, 2048, False)):
        inp = make_quant_inputs(m, inter, device=dev, seed=m * 17 + inter, ood=ood)
        gu = inp.gu
        gate = gu[:, :inter].to(torch.float64)
        up = gu[:, inter:].to(torch.float64)
        ref = F.silu(gate) * up

        qp, sp = ops.silu_chunk_mul_quantize_1x32(gu, True)
        assert qp.dtype == torch.float8_e4m3fn and tuple(qp.shape) == (m, inter)
        assert sp.dtype == torch.int32
        deq = _dequant_1x32_packed_i32(qp, sp, sm)
        assert_close(
            deq,
            ref,
            dtype="mxfp8",
            min_cos=0.995 if not ood else 0.99,
            max_rel_l2=0.10 if not ood else 0.12,
            msg=f"silu_1x32 ue=True m={m} inter={inter} ood={ood}",
        )

        # ue=False quantizes qu with exact FP32 scale d_raw = max(amax, 1e-10) / 448 and stores
        # truncated IEEE-754 exponent bytes exp_f(d_raw) in packed su. Verify BOTH numerically!
        qu, su = ops.silu_chunk_mul_quantize_1x32(gu, False)
        assert qu.dtype == torch.float8_e4m3fn and tuple(qu.shape) == (m, inter)
        assert su.dtype == torch.int32
        assert bool(torch.isfinite(qu.float()).all())
        ref_amax = ref.reshape(m, inter // 32, 32).abs().amax(dim=-1).clamp_min(1e-10)
        d_raw = ref_amax / 448.0
        deq_u = (qu.to(torch.float64).reshape(m, inter // 32, 32) * d_raw.unsqueeze(-1)).reshape(m, inter)
        assert_close(
            deq_u,
            ref,
            dtype="mxfp8",
            min_cos=0.995 if not ood else 0.99,
            max_rel_l2=0.08 if not ood else 0.10,
            msg=f"silu_1x32 ue=False qu round-trip m={m} inter={inter} ood={ood}",
        )
        su_u8 = _unpack_1x32_packed_i32_u8(su, m, inter, sm).to(torch.int32)
        exp_ref = (d_raw.to(torch.float32).contiguous().view(torch.int32) >> 23) & 0xFF
        max_exp_diff = int((su_u8 - exp_ref).abs().max().item())
        exact_frac = float((su_u8 == exp_ref).float().mean().item())
        assert max_exp_diff <= 1 and exact_frac >= 0.98, (
            f"silu_1x32 ue=False su exponent mismatch m={m} inter={inter}: "
            f"max_exp_diff={max_exp_diff}, exact_frac={exact_frac:.4f}"
        )


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_quantize_1x128_and_128x128_multi_arch() -> None:
    """Verify BSFP8 1x128 and 128x128 quantizers (normal + OOD round-trip) across sm_90, sm_100, and sm_120."""
    ops = torch.ops.fish_scales_ops
    dev = torch.device("cuda:0")
    sm = arch_utils.current_sm_major()

    for m, k, ood in ((3, 256, False), (4, 384, True), (7, 512, False), (16, 640, True), (127, 1280, False)):
        inp = make_quant_inputs(m, k, device=dev, seed=m * 19 + k, ood=ood)
        q_ue_true = None
        for ue in (False, True):
            q, s = ops.quantize_1x128(inp.x, ue)
            assert q.dtype == torch.float8_e4m3fn and tuple(q.shape) == (m, k)
            deq = _dequant_1x128_fp32_scales(q, s)
            assert_close(
                deq.to(torch.bfloat16),
                inp.x,
                dtype="fp8",
                min_cos=0.99,
                max_rel_l2=0.12,
                msg=f"q1x128 m={m} k={k} ue={ue} ood={ood}",
            )
            if ue:
                q_ue_true = q

        if sm == 9:
            qc, sc = ops.quantize_1x128_contract(inp.x)
            assert qc.dtype == torch.float8_e4m3fn and sc.dtype == torch.float32
            deq_c = _dequant_1x128_fp32_scales(qc, sc)
            assert_close(
                deq_c.to(torch.bfloat16),
                inp.x,
                dtype="fp8",
                min_cos=0.99,
                max_rel_l2=0.12,
                msg=f"q1x128_contract m={m} k={k} ood={ood}",
            )
        else:
            qp, sp = fso.compat.quantize_1x128_fp8_packed(inp.x)
            assert qp.dtype == torch.float8_e4m3fn and sp.dtype == torch.int32
            assert q_ue_true is not None
            assert_bit_exact(qp.view(torch.uint8), q_ue_true.view(torch.uint8), msg=f"q1x128p!=q1x128 m={m} k={k}")
            if k % 512 == 0 and sm == 12:
                _, sx_f32 = ops.quantize_1x128(inp.x, True)
                sr = fso.compat.repack_fp8_act_scales(sx_f32)
                assert_bit_exact(sr, sp, msg=f"repack_fp8_act m={m} k={k}")

    for n, k, ood in ((128, 128, False), (256, 512, False), (192, 384, False), (128, 256, True)):
        w_inp = make_quant_inputs(n, k, device=dev, seed=n + k, ood=ood)
        for ue in (False, True):
            wq, sw = ops.quantize_128x128(w_inp.w, ue)
            assert wq.dtype == torch.float8_e4m3fn and tuple(wq.shape) == (n, k)
            assert sw.dtype == torch.float32 and tuple(sw.shape) == ((n + 127) // 128, (k + 127) // 128)
            deq_w = _dequant_128x128_fp32_scales(wq, sw)
            assert_close(
                deq_w.to(torch.bfloat16),
                w_inp.w,
                dtype="fp8",
                min_cos=0.99,
                max_rel_l2=0.14,
                msg=f"q128x128 n={n} k={k} ue={ue} ood={ood}",
            )


@pytest.mark.sm100
@pytest.mark.sm120
def test_grouped_gather_and_silu_quantize_blackwell() -> None:
    """Verify grouped gather quant and grouped SiLU quant + _out variants preserve unwritten slots."""
    dev = torch.device("cuda:0")
    M, K, topk, G, m_cap = 64, 2048, 8, 16, 64
    inp = make_quant_inputs(M, K, device=dev, seed=909, with_grouped=True, topk=topk, num_groups=G, m_cap=m_cap)
    slot = inp.slot_of_flat
    valid_slots = slot[slot >= 0].long()

    gq, gs = fso.compat.quantize_1x32_grouped_gather_fp8(inp.x, slot, topk, G, m_cap)
    gq_out = torch.empty_like(gq)
    gq_out.view(torch.uint8).fill_(0x7F)
    gs_out = torch.empty_like(gs)
    fso.compat.quantize_1x32_grouped_gather_out_fp8(inp.x, slot, topk, G, m_cap, gq_out, gs_out)
    assert_bit_exact(
        gq_out.view(-1, K)[valid_slots].view(torch.uint8),
        gq.view(-1, K)[valid_slots].view(torch.uint8),
        msg="grouped_gather vs _out",
    )
    dead = torch.ones((G * m_cap,), dtype=torch.bool, device=dev)
    dead[valid_slots] = False
    assert bool((gq_out.view(-1, K).view(torch.uint8)[dead] == 0x7F).all())

    ggu = torch.randn((G, m_cap, 1024), device=dev, dtype=torch.bfloat16) * 1.1
    for pw in (False, True):
        sq, ss = fso.compat.silu_chunk_mul_quantize_1x32_grouped_fp8(ggu, slot, pairwise=pw)
        sq_out = torch.empty_like(sq)
        sq_out.view(torch.uint8).fill_(0x7F)
        ss_out = torch.empty_like(ss)
        fso.compat.silu_chunk_mul_quantize_1x32_grouped_out_fp8(ggu, slot, sq_out, ss_out, pairwise=pw)
        assert_bit_exact(
            sq_out.view(-1, 512)[valid_slots].view(torch.uint8),
            sq.view(-1, 512)[valid_slots].view(torch.uint8),
            msg=f"grouped_silu pw={pw} vs _out",
        )
        assert bool((sq_out.view(-1, 512).view(torch.uint8)[dead] == 0x7F).all())


@pytest.mark.sm90
def test_grouped_gather_and_silu_quantize_sm90() -> None:
    """Verify sm_90 1x128 grouped and sorted gather quantizers."""
    dev = torch.device("cuda:0")
    M, K, topk, G, m_cap = 32, 1024, 4, 8, 32
    inp = make_quant_inputs(M, K, device=dev, seed=404, with_grouped=True, topk=topk, num_groups=G, m_cap=m_cap)
    gq, gs = fso.compat.quantize_1x128_grouped_gather_sm90(inp.x, inp.slot_of_flat, topk, G, m_cap)
    assert gq.shape == (G, m_cap, K) and gs.dtype == torch.float32

    ids = torch.randint(0, G, (M, topk), device=dev, dtype=torch.int32)
    seids, fts, _npad = fso.compat.moe_build_sorted(ids, G, 64)
    sq, ss = fso.compat.quantize_1x128_sorted_gather_sm90(inp.x, fts, seids.numel(), topk)
    assert sq.shape == (seids.numel(), K) and ss.dtype == torch.float32


@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_quant_cudagraph_first_call_and_mutation_replay() -> None:
    """Verify direct first-call CUDA Graph capture in fresh process and in-place OOD replay."""
    sm = arch_utils.current_sm_major()
    code = f"""
import sys, torch
import fish_scales_ops as fso
assert "cutlass" not in sys.modules
dev = torch.device("cuda:0")
x = torch.randn(128, 2048, device=dev, dtype=torch.bfloat16)
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(device=dev)
s.wait_stream(torch.cuda.current_stream(dev))
with torch.cuda.stream(s):
    with torch.cuda.graph(g):
        if {sm} == 9:
            q_cap, s_cap = fso.dense.quantize_activation(x)
        else:
            q_cap, s_cap = fso.compat.quantize_1x32_fp8(x)
    g.replay()
    s.synchronize()
torch.cuda.current_stream(dev).wait_stream(s)
q_ref, s_ref = fso.dense.quantize_activation(x) if {sm} == 9 else fso.compat.quantize_1x32_fp8(x)
assert torch.equal(q_cap.view(torch.uint8), q_ref.view(torch.uint8))
assert torch.equal(s_cap, s_ref)

# In-place OOD input mutation + replay
x.zero_()
x[0, :32] = 1e4
x[1, :64] = -1e-12
with torch.cuda.stream(s):
    g.replay()
    s.synchronize()
q_ref2, s_ref2 = fso.dense.quantize_activation(x) if {sm} == 9 else fso.compat.quantize_1x32_fp8(x)
assert torch.equal(q_cap.view(torch.uint8), q_ref2.view(torch.uint8))
assert torch.equal(s_cap, s_ref2)
assert "cutlass" not in sys.modules
print("QUANT_CUDAGRAPH_OK")
"""
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    py_dir = str(_REPO_ROOT / "python")
    if py_dir not in pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{py_dir}{os.pathsep}{pp}" if pp else py_dir
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Quant CUDA graph child failed:\n{proc.stdout}\n{proc.stderr}"
    assert "QUANT_CUDAGRAPH_OK" in proc.stdout


@pytest.mark.ref_030
@pytest.mark.sm90
@pytest.mark.sm100
@pytest.mark.sm120
def test_quant_parity_vs_030(fso_030_session: Fso030Session) -> None:
    """Bit-exact differential parity against fish-scales-ops 0.3.0 across quant ops."""
    sm = arch_utils.current_sm_major()
    use_excl = fso_030_session.exclusive_mode
    dev = torch.device("cpu") if use_excl else torch.device("cuda:0")

    def _run_quant_suite(fso_mod, payload):
        ops_m = torch.ops.fish_scales_ops
        out = {}
        sm_m = int(payload["sm"])
        for key, x in payload["xs"].items():
            q128_0, s128_0 = ops_m.quantize_1x128(x, False)
            q128_1, s128_1 = ops_m.quantize_1x128(x, True)
            out[f"q128_0_{key}"] = (q128_0.view(torch.uint8), s128_0)
            out[f"q128_1_{key}"] = (q128_1.view(torch.uint8), s128_1)
            if sm_m in (10, 12):
                q32, s32 = ops_m.quantize_1x32(x, True)
                qp, sp = fso_mod.compat.quantize_1x32_fp8(x)
                qp128, sp128 = fso_mod.compat.quantize_1x128_fp8_packed(x)
                out[f"q32_{key}"] = (q32.view(torch.uint8), s32)
                out[f"q32p_{key}"] = (qp.view(torch.uint8), sp.t().contiguous() if sp.dim() == 2 else sp)
                out[f"q128p_{key}"] = (qp128.view(torch.uint8), sp128)
        w = payload["w"]
        wq0, sw0 = ops_m.quantize_128x128(w, False)
        wq1, sw1 = ops_m.quantize_128x128(w, True)
        out["w128_0"] = (wq0.view(torch.uint8), sw0)
        out["w128_1"] = (wq1.view(torch.uint8), sw1)
        if sm_m in (10, 12):
            gu = payload["gu"]
            sq, ss = ops_m.silu_chunk_mul_quantize_1x32(gu, True)
            out["silu"] = (sq.view(torch.uint8), ss.t().contiguous() if ss.dim() == 2 else ss)
            gq, gs = fso_mod.compat.quantize_1x32_grouped_gather_fp8(
                payload["gx"], payload["slot"], 8, 16, 64
            )
            out["gq"] = (gq.view(torch.uint8), gs)
        return out

    xs = {}
    for m, k, ood in ((1, 128, True), (3, 256, True), (7, 512, False), (127, 1280, True)):
        xs[f"{m}_{k}"] = make_quant_inputs(m, k, device=dev, seed=m * 31 + k, ood=ood).x
    w = make_quant_inputs(256, 512, device=dev, seed=888).w
    gu = make_quant_inputs(37, 512, device=dev, seed=777, ood=True).gu
    g_inp = make_quant_inputs(64, 2048, device=dev, seed=909, with_grouped=True, topk=8, num_groups=16, m_cap=64)
    payload = {"sm": sm, "xs": xs, "w": w, "gu": gu, "gx": g_inp.x, "slot": g_inp.slot_of_flat}

    ref = fso_030_session.run(_run_quant_suite, payload, auto_cuda=use_excl)
    v2 = fso_030_session.run_v2(_run_quant_suite, payload, auto_cuda=True) if use_excl else _run_quant_suite(fso, payload)

    for key in xs:
        m_val, k_val = (int(v) for v in key.split("_"))
        m_pad = (m_val + 3) & ~3
        kb = (k_val + 127) // 128
        for tag in ("q128_0", "q128_1"):
            assert_bit_exact(v2[f"{tag}_{key}"][0], ref[f"{tag}_{key}"][0], msg=f"{tag} q {key}")
            sv = v2[f"{tag}_{key}"][1].cpu().reshape(kb, m_pad).t()
            sr = ref[f"{tag}_{key}"][1].cpu().reshape(kb, m_pad).t()
            if k_val % 512 == 0:
                assert_bit_exact(sv, sr, msg=f"{tag} s {key}")
            else:
                # 0.3.0 leaves rows [M, m_pad) uninitialized when K % 512 != 0; V2 zeroes them cleanly.
                assert_bit_exact(sv[:m_val], sr[:m_val], msg=f"{tag} s[:M] {key}")
                assert bool((sv[m_val:] == 0).all()), f"{tag} V2 pad rows non-zero {key}"

        if sm in (10, 12):
            assert_bit_exact(v2[f"q32_{key}"][0], ref[f"q32_{key}"][0], msg=f"q32 q {key}")
            assert_bit_exact(v2[f"q32_{key}"][1], ref[f"q32_{key}"][1], msg=f"q32 s {key}")
            assert_bit_exact(v2[f"q32p_{key}"][0], ref[f"q32p_{key}"][0], msg=f"q32p q {key}")
            assert_bit_exact(v2[f"q32p_{key}"][1], ref[f"q32p_{key}"][1], msg=f"q32p s {key}")
            assert_bit_exact(v2[f"q128p_{key}"][0], ref[f"q128p_{key}"][0], msg=f"q128p q {key}")
            if sm == 12:
                k_words = (kb + 3) // 4
                sp128_km = v2[f"q128p_{key}"][1].cpu().reshape(k_words, m_pad)
                ref128_km = ref[f"q128p_{key}"][1].cpu().reshape(k_words, m_pad)
                if k_val % 512 == 0:
                    assert_bit_exact(sp128_km, ref128_km, msg=f"q128p s {key}")
                else:
                    # 0.3.0 leaves trailing padding bytes in the last int32 word & rows [M, m_pad) uninitialized.
                    rem_b = kb % 4
                    full_w = kb // 4
                    if full_w > 0:
                        assert_bit_exact(sp128_km[:full_w, :m_val], ref128_km[:full_w, :m_val], msg=f"q128p s[:M] {key}")
                    if rem_b > 0:
                        mask = (1 << (8 * rem_b)) - 1
                        assert_bit_exact(
                            sp128_km[full_w, :m_val] & mask,
                            ref128_km[full_w, :m_val] & mask,
                            msg=f"q128p s_tail[:M] {key}",
                        )
                        assert bool(((sp128_km[full_w, :m_val] & ~mask) == 0).all())
                    assert bool((sp128_km[:, m_val:] == 0).all())

    assert_bit_exact(v2["w128_0"][0], ref["w128_0"][0], msg="w128_0 q")
    assert_bit_exact(v2["w128_0"][1], ref["w128_0"][1], msg="w128_0 s")
    assert_bit_exact(v2["w128_1"][0], ref["w128_1"][0], msg="w128_1 q")
    assert_bit_exact(v2["w128_1"][1], ref["w128_1"][1], msg="w128_1 s")

    if sm in (10, 12):
        assert_bit_exact(v2["silu"][0], ref["silu"][0], msg="silu q")
        assert_bit_exact(v2["silu"][1], ref["silu"][1], msg="silu s")
        valid_slots = g_inp.slot_of_flat.cpu()[g_inp.slot_of_flat.cpu() >= 0].long()
        assert_bit_exact(
            v2["gq"][0].cpu().view(-1, 2048)[valid_slots],
            ref["gq"][0].cpu().view(-1, 2048)[valid_slots],
            msg="gq q valid slots",
        )
        if sm == 12:
            gs_v2 = v2["gq"][1].cpu().permute(0, 2, 1).reshape(-1, 2048 // 128)[valid_slots]
            gs_030 = ref["gq"][1].cpu().permute(0, 2, 1).reshape(-1, 2048 // 128)[valid_slots]
            assert_bit_exact(gs_v2, gs_030, msg="gq s valid slots")
