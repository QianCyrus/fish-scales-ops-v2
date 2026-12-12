"""Gate 3 strict correctness, safety, boundary, OOD, CUDA Graph replay, and
torch.compile suite for SM100 Track #2:
  - Part A: Tight single-expert capacity m_cap = align_up(M, 4) under row-unique routing
  - Part B: Padded-token skip in compact routing + Fused TopK + Compact Routing
            (both routed-only and S7 fused SE, MXFP8 and MXFP4)
"""
from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

import fish_scales_ops as fso
from fish_scales_ops._ops.moe import get_moe_backend
from fish_scales_ops._ops.moe.shared import (
    _sm100_shared_layer_plan,
    resolve_from_logits_row_unique,
    verify_expert_map_injective,
)
from fish_scales_ops.gemm.mxfp8 import _mxfp8_layer_plan

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float64,
)


def _require_sm100() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    maj, _ = torch.cuda.get_device_capability()
    if maj != 10:
        pytest.skip(f"SM100/SM103 required, got sm_{maj}x")


def _seed() -> int:
    return int(os.environ.get("FSO_TEST_SEED", "20261212"))


def _cos_and_rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.to(torch.float64).reshape(-1)
    r = ref.to(torch.float64).reshape(-1)
    assert torch.isfinite(a).all(), "actual contains non-finite values"
    assert torch.isfinite(r).all(), "ref contains non-finite values"
    rn = torch.linalg.vector_norm(r).item()
    an = torch.linalg.vector_norm(a).item()
    if rn == 0.0 and an == 0.0:
        return 1.0, 0.0
    if rn == 0.0 or an == 0.0:
        return 0.0, float("inf") if rn > 0.0 else float(an)
    diff = torch.linalg.vector_norm(a - r).item()
    cos = float(torch.dot(a / an, r / rn).item())
    rel = float(diff / rn)
    return cos, rel


def _dequant_mxfp4_f64(w_u8: torch.Tensor, sw_u8: torch.Tensor) -> torch.Tensor:
    lut = _FP4_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0x0F).to(torch.int64)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.int64)]
    w = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    sc = torch.pow(2.0, sw_u8.to(torch.float64) - 127.0)
    return (w.view(*w.shape[:-1], -1, 32) * sc.unsqueeze(-1)).reshape(w.shape)


def _router_ref_f64(
    logits: torch.Tensor,
    topk: int,
    *,
    renormalize: bool = True,
    with_shared_gate: bool = False,
    num_token_non_padded: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    m = int(logits.shape[0])
    e = int(logits.shape[1]) - (1 if with_shared_gate else 0)
    nv = m
    if num_token_non_padded is not None:
        nv = max(0, min(m, int(num_token_non_padded.reshape(-1)[0].item())))
    raw = logits[:, :e].to(torch.float64)
    # Match CUDA tie-breaking (lowest index wins) on logits before softmax
    probs = torch.softmax(raw, dim=-1)
    ids = torch.argsort(-raw, dim=-1, stable=True)[:, :topk]
    vals = torch.gather(probs, 1, ids)
    if renormalize:
        vals = vals / vals.sum(dim=-1, keepdim=True)
    ids = ids.to(torch.int32)
    if expert_map is not None:
        em = expert_map.to(torch.int64)
        ids = em[ids.to(torch.int64)].to(torch.int32)
    if nv < m:
        sid = int(expert_map[e].item()) if expert_map is not None else e
        ids[nv:] = sid
        vals[nv:] = 0.0
    sg = None
    if with_shared_gate:
        sg = torch.sigmoid(logits[:, e].to(torch.float64))
        if nv < m:
            sg[nv:] = 0.0
    return ids, vals, sg


def _moe_ref_f64(
    x: torch.Tensor,
    w13_f64: torch.Tensor,
    w2_f64: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    se_w13_f64: torch.Tensor | None = None,
    se_w2_f64: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    num_token_non_padded: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    m, h = x.shape
    e = w13_f64.shape[0]
    inter = w13_f64.shape[1] // 2
    xf = x.to(torch.float64)
    out = torch.zeros((m, h), dtype=torch.float64, device=x.device)

    n_live = m
    if num_token_non_padded is not None:
        n_live = max(0, min(m, int(num_token_non_padded.reshape(-1)[0].item())))

    if n_live > 0:
        ids_i64 = topk_ids[:n_live].to(torch.int64)
        wts_f64 = topk_w[:n_live].to(torch.float64)
        flat_ids = ids_i64.reshape(-1)
        flat_tok = torch.arange(n_live, device=x.device).unsqueeze(1).expand_as(ids_i64).reshape(-1)
        flat_w = wts_f64.reshape(-1)
        valid = (flat_ids >= 0) & (flat_ids < e)
        v_ids = flat_ids[valid]
        v_tok = flat_tok[valid]
        v_w = flat_w[valid]
        for eid in v_ids.unique().tolist():
            mask = v_ids == eid
            toks = v_tok[mask]
            ws = v_w[mask].unsqueeze(1)
            gu = xf[toks] @ w13_f64[eid].t()
            act = F.silu(gu[:, :inter]) * gu[:, inter:]
            y_e = (act @ w2_f64[eid].t()) * ws
            out.index_add_(0, toks, y_e)

        if se_w13_f64 is not None and se_w2_f64 is not None:
            ise = se_w13_f64.shape[0] // 2
            gu_se = xf[:n_live] @ se_w13_f64.t()
            act_se = F.silu(gu_se[:, :ise]) * gu_se[:, ise:]
            y_se = act_se @ se_w2_f64.t()
            if shared_gate is not None:
                y_se = y_se * shared_gate.reshape(-1)[:n_live].to(torch.float64).unsqueeze(1)
            out[:n_live] = out[:n_live] + y_se

    if bias is not None:
        bf = bias.to(torch.float64)
        if bias_scale is not None:
            bf = bf * bias_scale.reshape(-1).to(torch.float64).unsqueeze(1)
        out = out + bf
    return out


def _make_mxfp8_experts(e: int, h: int, inter: int, s: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13 = (torch.randn((e, 2 * inter, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous()
    w2 = (torch.randn((e, h, inter), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous()
    if s > 0:
        se13 = (torch.randn((2 * s * inter, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous()
        se2 = (torch.randn((h, s * inter), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous()
        exp = fso.moe_shared.prepare_experts(w13, w2, format="mxfp8", shared_w13=se13, shared_w2=se2)
        return exp, w13.to(torch.float64), w2.to(torch.float64), se13.to(torch.float64), se2.to(torch.float64)
    exp = fso.moe.prepare_experts(w13, w2, format="mxfp8")
    return exp, w13.to(torch.float64), w2.to(torch.float64), None, None


def _make_mxfp4_experts(e: int, h: int, inter: int, s: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.randint(0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    sw13 = torch.randint(120, 125, (e, 2 * inter, h // 32), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    w2 = torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    sw2 = torch.randint(120, 125, (e, h, inter // 32), dtype=torch.uint8, device="cuda", generator=g).contiguous()
    w13f = _dequant_mxfp4_f64(w13, sw13)
    w2f = _dequant_mxfp4_f64(w2, sw2)
    if s > 0:
        se13 = torch.randint(0, 256, (2 * s * inter, h // 2), dtype=torch.uint8, device="cuda", generator=g).contiguous()
        sse13 = torch.randint(120, 125, (2 * s * inter, h // 32), dtype=torch.uint8, device="cuda", generator=g).contiguous()
        se2 = torch.randint(0, 256, (h, (s * inter) // 2), dtype=torch.uint8, device="cuda", generator=g).contiguous()
        sse2 = torch.randint(120, 125, (h, (s * inter) // 32), dtype=torch.uint8, device="cuda", generator=g).contiguous()
        exp = fso.moe_shared.prepare_experts(
            w13, w2, format="mxfp4", sw13=sw13, sw2=sw2,
            shared_w13=se13, shared_w2=se2, shared_sw13=sse13, shared_sw2=sse2,
        )
        return exp, w13f, w2f, _dequant_mxfp4_f64(se13, sse13), _dequant_mxfp4_f64(se2, sse2)
    exp = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    return exp, w13f, w2f, None, None


def _validate_slot_of_flat_bijection(
    slot_of_flat: torch.Tensor,
    topk_ids: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    num_groups: int,
    n_live_tok: int,
):
    m, topk = topk_ids.shape
    sof = slot_of_flat.cpu().tolist()
    ids = topk_ids.cpu().tolist()
    mm = masked_m.cpu().tolist()
    b0 = blk0.cpu().tolist()
    seen_per_e: dict[int, set[int]] = {e: set() for e in range(num_groups)}
    for t in range(m):
        for j in range(topk):
            idx = t * topk + j
            s = sof[idx]
            if t >= n_live_tok:
                assert s == -1, f"padded pair ({t},{j}) got slot={s} != -1"
                continue
            eid = ids[t][j]
            if eid < 0 or eid >= num_groups:
                assert s == -1, f"invalid eid={eid} got slot={s} != -1"
            else:
                lo = b0[eid] * 128
                hi = lo + mm[eid]
                assert lo <= s < hi, f"pair ({t},{j}) eid={eid} slot={s} not in [{lo},{hi})"
                assert s not in seen_per_e[eid], f"duplicate slot {s} for eid={eid}"
                seen_per_e[eid].add(s)
    for eid in range(num_groups):
        assert len(seen_per_e[eid]) == mm[eid], f"eid={eid}: count {len(seen_per_e[eid])} != masked_m {mm[eid]}"


# =============================================================================
# 1. Part A: Tight m_cap Plan Separation & Transient Bytes
# =============================================================================
def test_tight_mcap_plan_separation_and_transient_bytes():
    _require_sm100()
    sm_cnt = torch.cuda.get_device_properties(0).multi_processor_count
    e, topk, h, inter = 256, 8, 2048, 512

    for m in (1, 4, 8, 16, 32, 64, 128, 256):
        p_cons = _mxfp8_layer_plan(m, topk, e, 2 * inter, h, inter, True, False, arch_major=10, unique_experts_per_token=False)
        p_tight = _mxfp8_layer_plan(m, topk, e, 2 * inter, h, inter, True, False, arch_major=10, unique_experts_per_token=True)
        assert p_cons.m_cap == ((m * topk + 3) // 4 * 4)
        assert p_tight.m_cap == ((m + 3) // 4 * 4)
        assert p_tight.max_active_groups == min(m * topk, e) == p_cons.max_active_groups
        assert p_tight.expected_m == p_cons.expected_m
        assert p_tight.num_blocks == p_cons.num_blocks
        if m in (16, 32, 64):
            assert p_cons.want_tiles is True
            assert p_tight.want_tiles is False, f"M={m}: tight m_cap={p_tight.m_cap} must keep with_tiles=False"
        if m >= 128:
            assert p_tight.want_tiles is True

        s_cons = _sm100_shared_layer_plan(m, topk, e, 1, h, inter, w13_interleaved=True, fp4_weights=False, sm_count=sm_cnt, unique_experts_per_token=False)
        s_tight = _sm100_shared_layer_plan(m, topk, e, 1, h, inter, w13_interleaved=True, fp4_weights=False, sm_count=sm_cnt, unique_experts_per_token=True)
        assert s_cons.m_cap == ((m * topk + 3) // 4 * 4)
        assert s_tight.m_cap == ((m + 3) // 4 * 4)
        assert s_tight.max_active_groups == min(m * topk, e) + 1
        if m in (16, 32, 64):
            assert s_cons.want_tiles is True
            assert s_tight.want_tiles is False


# =============================================================================
# 2. Part A Negative Safety: Untrusted Duplicate External topk_ids
# =============================================================================
@pytest.mark.parametrize("m", [16, 32, 64])
def test_duplicate_external_topk_ids_negative_safety(m: int):
    """External untrusted duplicate topk_ids routing ALL M*topk pairs (>64!) to expert 0
    MUST NOT truncate under default fso.moe.layer or fso.moe_shared.layer(unique=False)."""
    _require_sm100()
    seed = _seed() + 100 + m
    e, topk, h, inter = 16, 8, 2048, 512
    exp_s7, w13f, w2f, se13f, se2f = _make_mxfp8_experts(e, h, inter, 1, seed)
    exp_r = fso.moe.MoeExperts(
        exp_s7.kind, exp_s7.arch, e, h, inter,
        exp_s7.w13[:e], exp_s7.sw13[:e], exp_s7.w2[:e], exp_s7.sw2[:e], exp_s7.w13_interleaved,
    )
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
    # Every token routes all 8 slots to expert 0 -> expert 0 gets 8*M in {128, 256, 512} > 64 rows!
    dup_ids = torch.zeros((m, topk), dtype=torch.int32, device="cuda")
    dup_w = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device="cuda")
    sg = torch.sigmoid(torch.randn((m,), dtype=torch.float32, device="cuda", generator=g)).contiguous()

    y_r = fso.moe.layer(x, exp_r, dup_ids, dup_w)
    ref_r = _moe_ref_f64(x, w13f, w2f, dup_ids, dup_w)
    cos_r, rel_r = _cos_and_rel_l2(y_r, ref_r)
    assert cos_r >= 0.996 and rel_r <= 0.08, f"routed dup M={m}: cos={cos_r:.6f} rel={rel_r:.6f}"

    y_s7 = fso.moe_shared.layer(x, exp_s7, dup_ids, dup_w, shared_gate=sg, unique_experts_per_token=False)
    ref_s7 = _moe_ref_f64(x, w13f, w2f, dup_ids, dup_w, se_w13_f64=se13f, se_w2_f64=se2f, shared_gate=sg)
    cos_s, rel_s = _cos_and_rel_l2(y_s7, ref_s7)
    assert cos_s >= 0.996 and rel_s <= 0.08, f"s7 dup M={m}: cos={cos_s:.6f} rel={rel_s:.6f}"


# =============================================================================
# 3. Part A + B: Injective vs Many-to-One expert_map Safety (Eager & Graph)
# =============================================================================
@pytest.mark.parametrize("with_se", [False, True])
def test_expert_map_injective_vs_many_to_one(with_se: bool):
    _require_sm100()
    seed = _seed() + 200 + int(with_se)
    e_global, e_local, topk, h, inter = 64, 16, 8, 2048, 512
    exp, w13f, w2f, se13f, se2f = _make_mxfp8_experts(e_local, h, inter, 1 if with_se else 0, seed)

    # Injective map: global 0..15 -> local 0..15, global 16..63 -> -1, sentinel 64 -> -1
    em_inj = torch.full((e_global + 1,), -1, dtype=torch.int32, device="cuda")
    em_inj[:e_local] = torch.arange(e_local, dtype=torch.int32, device="cuda")
    assert verify_expert_map_injective(em_inj, e_global, e_local) is True
    assert resolve_from_logits_row_unique(em_inj, e_global, e_local, None) is True

    # Many-to-one map: global 0..7 ALL map to local 0!
    em_m2o = torch.full((e_global + 1,), -1, dtype=torch.int32, device="cuda")
    em_m2o[:8] = 0
    em_m2o[8:16] = 1
    assert verify_expert_map_injective(em_m2o, e_global, e_local) is False
    assert resolve_from_logits_row_unique(em_m2o, e_global, e_local, None) is False

    m = 16
    g = torch.Generator(device="cuda").manual_seed(seed + 7)
    x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
    cols = e_global + (1 if with_se else 0)
    # Bias logits strongly onto global 0..7 so many-to-one routes 16*8 = 128 > 64 rows to local expert 0!
    logits = (torch.randn((m, cols), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5).contiguous()
    logits[:, :8] += 8.0

    for label, em in (("injective", em_inj), ("many_to_one", em_m2o)):
        y = fso.moe_shared.layer_from_logits(
            x, exp, logits, topk, renormalize=True, with_shared_gate=with_se, expert_map=em,
        )
        ids_r, w_r, sg_r = _router_ref_f64(logits, topk, renormalize=True, with_shared_gate=with_se, expert_map=em)
        ref = _moe_ref_f64(x, w13f, w2f, ids_r, w_r, se_w13_f64=se13f, se_w2_f64=se2f, shared_gate=sg_r)
        cos, rel = _cos_and_rel_l2(y, ref)
        assert cos >= 0.996 and rel <= 0.08, f"{label} with_se={with_se}: cos={cos:.6f} rel={rel:.6f}"

    # CUDA Graph safety: capture with injective em (expert_map_injective=None -> conservative!),
    # then mutate em IN-PLACE to many-to-one -> MUST NOT truncate on replay!
    em_live = em_inj.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = fso.moe_shared.layer_from_logits(x, exp, logits, topk, with_shared_gate=with_se, expert_map=em_live)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=s):
        y_g = fso.moe_shared.layer_from_logits(x, exp, logits, topk, with_shared_gate=with_se, expert_map=em_live)
    torch.cuda.synchronize()

    em_live.copy_(em_m2o)
    y_g.fill_(float("nan"))
    with torch.cuda.stream(s):
        cg.replay()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    ids_r, w_r, sg_r = _router_ref_f64(logits, topk, with_shared_gate=with_se, expert_map=em_m2o)
    ref = _moe_ref_f64(x, w13f, w2f, ids_r, w_r, se_w13_f64=se13f, se_w2_f64=se2f, shared_gate=sg_r)
    cos, rel = _cos_and_rel_l2(y_g, ref)
    assert cos >= 0.996 and rel <= 0.08, f"graph mutated m2o with_se={with_se}: cos={cos:.6f} rel={rel:.6f}"


# =============================================================================
# 4. Part B: Standalone Fused TopK + Compact Routing Parity vs Unfused
# =============================================================================
@pytest.mark.parametrize(
    "m,e,topk,dtype,renorm,num_se,with_sg,with_tiles,live,force_mode",
    [
        (1, 256, 8, torch.bfloat16, True, 0, False, False, None, "cta"),
        (1, 256, 8, torch.bfloat16, True, 1, True, False, None, "cta"),
        (7, 128, 8, torch.bfloat16, False, 0, False, False, None, "cta"),
        (8, 256, 8, torch.float16, True, 1, True, False, None, "cta"),
        (16, 256, 8, torch.float32, True, 1, True, False, None, "cta"),
        (16, 256, 8, torch.bfloat16, True, 1, True, True, None, "cta"),
        (17, 256, 8, torch.bfloat16, True, 1, True, True, None, "cluster8"),
        (32, 128, 8, torch.bfloat16, True, 0, False, False, None, "cluster8"),
        (64, 256, 8, torch.float32, False, 2, True, False, None, "cluster8"),
        (128, 256, 8, torch.bfloat16, True, 1, True, True, None, "cluster8"),
        (256, 256, 8, torch.bfloat16, True, 1, True, True, None, "cluster8"),
        (256, 256, 8, torch.bfloat16, True, 1, True, True, 1, "cta"),
        (256, 256, 8, torch.bfloat16, True, 1, True, True, 1, "cluster8"),
        (256, 256, 8, torch.bfloat16, True, 1, True, True, 0, "cluster8"),
        (256, 256, 8, torch.bfloat16, True, 1, True, True, 7, "cluster8"),
        (256, 256, 8, torch.bfloat16, True, 0, False, True, 64, "cluster8"),
        (1024, 256, 8, torch.bfloat16, True, 1, True, True, None, "cluster8"),
        (17, 1, 1, torch.bfloat16, True, 0, False, False, None, "cta"),
        (33, 256, 16, torch.bfloat16, True, 1, True, True, 19, "cluster8"),
        (33, 512, 8, torch.bfloat16, True, 1, True, True, 11, ""),
    ],
)
def test_standalone_fused_topk_routing_parity(
    m, e, topk, dtype, renorm, num_se, with_sg, with_tiles, live, force_mode
):
    _require_sm100()
    seed = _seed() + 300 + m * 13 + e + topk
    g = torch.Generator(device="cuda").manual_seed(seed)
    cols = e + (1 if with_sg else 0)
    logits = (torch.randn((m, cols), dtype=torch.float32, device="cuda", generator=g) * 2.5).to(dtype).contiguous()
    nv = torch.tensor([live], dtype=torch.int32, device="cuda") if live is not None else None
    n_live = max(0, min(m, live)) if live is not None else m

    pairs = m * topk
    nb = max(1, (pairs + 127 * min(e, pairs)) // 128) + num_se * ((m + 127) // 128)

    backend = get_moe_backend(logits.device)
    ids_f, w_f, sg_f, mm_f, b0_f, sof_f, ste_f, sched_f, tiles_f = backend.topk_build_routing_compact(
        logits, e, nb, topk,
        renormalize=renorm, with_slots=True, with_tiles=with_tiles,
        with_shared_gate=with_sg, num_se=num_se, n_valid=nv,
        return_topk_ids=True, force_mode=force_mode,
    )

    if topk <= 8:
        ids_u, w_u, sg_u = backend.topk_from_logits(
            logits, topk, renormalize=renorm, with_shared_gate=with_sg, num_token_non_padded=nv,
        )
    else:
        ids_r, w_r, sg_r = _router_ref_f64(
            logits, topk, renormalize=renorm, with_shared_gate=with_sg, num_token_non_padded=nv,
        )
        ids_u = ids_r.to(torch.int32)
        w_u = w_r.to(torch.float32)
        sg_u = sg_r.to(torch.float32) if sg_r is not None else None
    mm_u, b0_u, sof_u, ste_u, _, _, _, _, sched_u, tiles_u = backend.build_routing_compact(
        ids_u, e, nb, True, False, None, (), None, (), with_tiles, num_se=num_se, n_valid=nv,
    )

    assert torch.equal(ids_f, ids_u), f"topk_ids mismatch (live={live})"
    assert (w_f - w_u).abs().max().item() <= 1e-5, f"topk_w max diff={(w_f - w_u).abs().max().item()}"
    is_fused = (e <= 256) and (m <= 1024) and (topk <= 16) and (force_mode != "fallback")
    if with_sg:
        if n_live > 0:
            assert (sg_f[:n_live] - sg_u[:n_live]).abs().max().item() <= 1e-5
        if n_live < m:
            if is_fused:
                assert (sg_f[n_live:] == 0.0).all(), "padded shared_gate must be exact 0.0 on fused path"
            else:
                assert torch.isfinite(sg_f[n_live:]).all()
                assert (sg_f[n_live:] - sg_u[n_live:]).abs().max().item() <= 1e-5

    assert torch.equal(mm_f, mm_u), f"masked_m mismatch: {mm_f[:8]} vs {mm_u[:8]}"
    assert torch.equal(b0_f, b0_u), f"blk0 mismatch"
    assert torch.equal(ste_f, ste_u), f"slot_to_expert mismatch"
    if with_tiles:
        assert torch.equal(tiles_f, tiles_u), "slot_tiles mismatch"
        # Compare active prefix of slot_sched (slot_sched[2+2*G_eff : 2+2*G_eff+blocks_all] is written for live blocks)
        g_eff = e + num_se
        b_live = int(b0_u[g_eff].item())
        assert torch.equal(sched_f[: 2 + 2 * g_eff + b_live], sched_u[: 2 + 2 * g_eff + b_live])
    else:
        assert torch.equal(sched_f, sched_u), "slot_sched mismatch"
    _validate_slot_of_flat_bijection(sof_f, ids_f, mm_f, b0_f, e, n_live)


# =============================================================================
# 5. End-to-End layer_from_logits & unique_experts_per_token vs FP64 (M=1..1024)
# =============================================================================
@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("shared_splits", [0, 1])
def test_e2e_from_logits_and_tight_mcap_vs_fp64(fmt: str, shared_splits: int):
    _require_sm100()
    seed = _seed() + 400 + (10 if fmt == "mxfp4" else 0) + shared_splits
    e, topk, h, inter = 256, 8, 2048, 512
    if fmt == "mxfp8":
        exp, w13f, w2f, se13f, se2f = _make_mxfp8_experts(e, h, inter, shared_splits, seed)
        cos_min, rel_max = 0.996, 0.08
    else:
        exp, w13f, w2f, se13f, se2f = _make_mxfp4_experts(e, h, inter, shared_splits, seed)
        cos_min, rel_max = 0.990, 0.15

    with_sg = shared_splits > 0
    for m in (1, 4, 7, 8, 16, 17, 32, 64, 65, 128, 256, 512, 1024):
        g = torch.Generator(device="cuda").manual_seed(seed + m * 31)
        x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
        logits = (torch.randn((m, e + (1 if with_sg else 0)), dtype=torch.bfloat16, device="cuda", generator=g) * 2.0).contiguous()
        bias = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05).contiguous() if m in (16, 256) else None
        bscale = torch.randn((m,), dtype=torch.float32, device="cuda", generator=g).contiguous() if bias is not None else None

        y_fused = fso.moe_shared.layer_from_logits(
            x, exp, logits, topk, renormalize=True, with_shared_gate=with_sg, bias=bias, bias_scale=bscale,
        )
        ids_r, w_r, sg_r = _router_ref_f64(logits, topk, renormalize=True, with_shared_gate=with_sg)
        ref = _moe_ref_f64(
            x, w13f, w2f, ids_r, w_r,
            se_w13_f64=se13f, se_w2_f64=se2f, shared_gate=sg_r, bias=bias, bias_scale=bscale,
        )
        cos, rel = _cos_and_rel_l2(y_fused, ref)
        assert cos >= cos_min and rel <= rel_max, f"{fmt} S={shared_splits} M={m} fused vs FP64: cos={cos:.6f} rel={rel:.6f}"

        # Cross-check pre-routed tight-m_cap (unique_experts_per_token=True) vs fused
        ids_k, w_k, sg_k = fso.compat.moe_topk_from_logits(logits, topk, renormalize=True, with_shared_gate=with_sg)
        y_pre_tight = fso.moe_shared.layer(
            x, exp, ids_k, w_k,
            shared_gate=(sg_k if with_sg else None),
            bias=bias, bias_scale=bscale,
            unique_experts_per_token=True,
        )
        cos_p, rel_p = _cos_and_rel_l2(y_fused, y_pre_tight)
        assert cos_p >= 0.9999 and rel_p <= 5e-3, f"{fmt} S={shared_splits} M={m} fused vs pre_tight: cos={cos_p:.6f} rel={rel_p:.6f}"


# =============================================================================
# 6. Padded-Token Skip + NaN-Poisoned Padded Rows + OOD n_valid
# =============================================================================
@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("shared_splits", [0, 1])
def test_padded_token_skip_and_nan_isolation(fmt: str, shared_splits: int):
    _require_sm100()
    seed = _seed() + 500 + (10 if fmt == "mxfp4" else 0) + shared_splits
    e, topk, h, inter = 256, 8, 2048, 512
    if fmt == "mxfp8":
        exp, w13f, w2f, se13f, se2f = _make_mxfp8_experts(e, h, inter, shared_splits, seed)
        cos_min, rel_max = 0.996, 0.08
    else:
        exp, w13f, w2f, se13f, se2f = _make_mxfp4_experts(e, h, inter, shared_splits, seed)
        cos_min, rel_max = 0.990, 0.15

    with_sg = shared_splits > 0
    for m, nvs in ((256, (0, 1, 7, 64, 256, -5, 999)), (16, (0, 1, 16)), (1024, (0, 1, 17))):
        g = torch.Generator(device="cuda").manual_seed(seed + m)
        x_base = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
        l_base = (torch.randn((m, e + (1 if with_sg else 0)), dtype=torch.bfloat16, device="cuda", generator=g) * 2.0).contiguous()

        for nv_raw in nvs:
            nv_eff = max(0, min(m, nv_raw))
            x = x_base.clone()
            logits = l_base.clone()
            if nv_eff < m:
                # Adversarially poison padded rows with NaN in BOTH hidden and router_logits!
                x[nv_eff:].fill_(float("nan"))
                logits[nv_eff:].fill_(float("nan"))
            nv_t = torch.tensor([nv_raw], dtype=torch.int32, device="cuda")

            y = fso.moe_shared.layer_from_logits(
                x, exp, logits, topk, renormalize=True, with_shared_gate=with_sg, num_token_non_padded=nv_t,
            )
            assert torch.isfinite(y).all(), f"{fmt} S={shared_splits} M={m} nv={nv_raw}: NaN leaked!"
            if nv_eff < m:
                assert (y[nv_eff:] == 0).all(), f"{fmt} S={shared_splits} M={m} nv={nv_raw}: padded rows non-zero!"
            if nv_eff > 0:
                ids_r, w_r, sg_r = _router_ref_f64(
                    l_base, topk, renormalize=True, with_shared_gate=with_sg,
                    num_token_non_padded=torch.tensor([nv_eff], dtype=torch.int32, device="cuda"),
                )
                ref = _moe_ref_f64(
                    x_base, w13f, w2f, ids_r, w_r,
                    se_w13_f64=se13f, se_w2_f64=se2f, shared_gate=sg_r,
                    num_token_non_padded=torch.tensor([nv_eff], dtype=torch.int32, device="cuda"),
                )
                cos, rel = _cos_and_rel_l2(y[:nv_eff], ref[:nv_eff])
                assert cos >= cos_min and rel <= rel_max, f"{fmt} S={shared_splits} M={m} nv={nv_raw}: cos={cos:.6f} rel={rel:.6f}"


# =============================================================================
# 7. OOD / NaN / All--1 / Exact-Tie Logits Edge Cases
# =============================================================================
def test_ood_nan_ties_and_all_neg1():
    _require_sm100()
    seed = _seed() + 600
    e, topk, h, inter = 256, 8, 2048, 512
    exp, w13f, w2f, se13f, se2f = _make_mxfp8_experts(e, h, inter, 1, seed)

    m = 32
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
    logits = (torch.randn((m, e + 1), dtype=torch.bfloat16, device="cuda", generator=g) * 2.0).contiguous()

    # Row 0: exact tie across all experts -> must pick 0..7 deterministically
    logits[0, :e] = 1.5
    # Row 1: all -inf -> routed skipped, SE still runs cleanly!
    logits[1, :e] = float("-inf")
    logits[1, e] = 0.5
    # Row 2: all NaN in routed logits -> routed skipped (no crash/NaN leak!), SE still runs cleanly!
    logits[2, :e] = float("nan")
    logits[2, e] = 0.0
    # Row 3: extreme OOD magnitudes
    logits[3, :e] = -1e4
    logits[3, 5] = 1e4
    logits[3, 19] = 1e4

    y = fso.moe_shared.layer_from_logits(x, exp, logits, topk, renormalize=True, with_shared_gate=True)
    assert torch.isfinite(y).all(), "OOD/NaN/tie logits produced non-finite output!"

    # Verify standalone fused topk exact tie picks 0..7 and all-NaN yields INT32_MAX / slot=-1
    nb = max(1, (m * topk + 127 * min(e, m * topk)) // 128) + ((m + 127) // 128)
    ids_f, _, _, _, _, sof_f, _, _, _ = fso.moe_shared.topk_build_routing_compact(
        logits, e, nb, topk, with_slots=True, with_shared_gate=True, num_se=1, return_topk_ids=True,
    )
    assert ids_f[0].cpu().tolist() == list(range(topk)), f"exact tie row 0 picked {ids_f[0].tolist()}"
    assert (sof_f[topk : 2 * topk] == -1).all(), "all--inf row 1 must have slot_of_flat == -1"
    assert (sof_f[2 * topk : 3 * topk] == -1).all(), "all-NaN row 2 must have slot_of_flat == -1"

    # All--1 EP expert_map with n_valid=None: routed all skipped, SE still computes live tokens!
    em_all_remote = torch.full((e + 1,), -1, dtype=torch.int32, device="cuda")
    y_ep = fso.moe_shared.layer_from_logits(
        x, exp, logits, topk, renormalize=True, with_shared_gate=True, expert_map=em_all_remote,
    )
    sg_ref = torch.sigmoid(logits[:, e].to(torch.float64))
    ref_ep = _moe_ref_f64(
        x, w13f, w2f, torch.full((m, topk), -1, dtype=torch.int32, device="cuda"),
        torch.zeros((m, topk), dtype=torch.float32, device="cuda"),
        se_w13_f64=se13f, se_w2_f64=se2f, shared_gate=sg_ref,
    )
    cos, rel = _cos_and_rel_l2(y_ep, ref_ep)
    assert cos >= 0.996 and rel <= 0.08, f"all--1 EP SE mismatch: cos={cos:.6f} rel={rel:.6f}"


# =============================================================================
# 8. CUDA Graph In-Place Mutation + NaN-Poison Replay + torch.compile + Leak
# =============================================================================
@pytest.mark.parametrize("shared_splits", [0, 1])
def test_cuda_graph_inplace_mutation_replay_and_compile(shared_splits: int):
    _require_sm100()
    seed = _seed() + 700 + shared_splits
    e, topk, h, inter = 256, 8, 2048, 512
    exp, _, _, _, _ = _make_mxfp8_experts(e, h, inter, shared_splits, seed)
    with_sg = shared_splits > 0

    for m, nv_seq in ((1, [1, 0, 1]), (16, [16, 1, 0, 16]), (64, [64, 7, 0, 64]), (256, [1, 7, 64, 0, 256])):
        g = torch.Generator(device="cuda").manual_seed(seed + m)
        x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2).contiguous()
        logits = (torch.randn((m, e + (1 if with_sg else 0)), dtype=torch.bfloat16, device="cuda", generator=g) * 2.0).contiguous()
        nv_t = torch.tensor([nv_seq[0]], dtype=torch.int32, device="cuda")
        bias = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g) * 0.1).contiguous()
        bscale = torch.randn((m,), dtype=torch.float32, device="cuda", generator=g).contiguous()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = fso.moe_shared.layer_from_logits(
                x, exp, logits, topk, with_shared_gate=with_sg,
                num_token_non_padded=nv_t, bias=bias, bias_scale=bscale,
            )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            y_g = fso.moe_shared.layer_from_logits(
                x, exp, logits, topk, with_shared_gate=with_sg,
                num_token_non_padded=nv_t, bias=bias, bias_scale=bscale,
            )
        torch.cuda.synchronize()

        for step_i, nv in enumerate(nv_seq):
            gs = torch.Generator(device="cuda").manual_seed(seed + m * 100 + step_i * 17 + 3)
            x.copy_(torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=gs) * 0.25)
            logits.copy_(torch.randn((m, e + (1 if with_sg else 0)), dtype=torch.bfloat16, device="cuda", generator=gs) * 2.5)
            nv_t.fill_(nv)
            bias.copy_(torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=gs) * 0.1)
            bscale.copy_(torch.randn((m,), dtype=torch.float32, device="cuda", generator=gs))
            y_g.fill_(float("nan"))

            with torch.cuda.stream(s):
                cg.replay()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            y_e = fso.moe_shared.layer_from_logits(
                x, exp, logits, topk, with_shared_gate=with_sg,
                num_token_non_padded=nv_t, bias=bias, bias_scale=bscale,
            )
            assert torch.isfinite(y_g).all(), f"S={shared_splits} M={m} nv={nv}: non-finite graph output"
            cos, rel = _cos_and_rel_l2(y_g, y_e)
            assert cos >= 0.99999 and rel <= 1e-3, f"S={shared_splits} M={m} nv={nv} graph vs eager: cos={cos:.7f} rel={rel:.6f}"

    # torch.compile(fullgraph=True) + 500-call zero device memory leak check
    m = 32
    x = (torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    logits = (torch.randn((m, e + (1 if with_sg else 0)), dtype=torch.bfloat16, device="cuda") * 2.0).contiguous()
    nv_t = torch.tensor([17], dtype=torch.int32, device="cuda")

    def fn(h_in, l_in, nv_in):
        return fso.moe_shared.layer_from_logits(
            h_in, exp, l_in, topk, with_shared_gate=with_sg, num_token_non_padded=nv_in,
        )

    y_eager = fn(x, logits, nv_t)
    compiled = torch.compile(fn, fullgraph=True)
    y_comp = compiled(x, logits, nv_t)
    cos, rel = _cos_and_rel_l2(y_comp, y_eager)
    assert cos >= 0.99999 and rel <= 1e-4, f"torch.compile mismatch: cos={cos} rel={rel}"

    for _ in range(10):
        _ = fn(x, logits, nv_t)
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info()
    for _ in range(500):
        _ = fn(x, logits, nv_t)
    torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info()
    leak_mb = abs(free0 - free1) / (1024.0 * 1024.0)
    assert leak_mb < 8.0, f"500-call leak check failed: delta={leak_mb:.2f} MiB"
