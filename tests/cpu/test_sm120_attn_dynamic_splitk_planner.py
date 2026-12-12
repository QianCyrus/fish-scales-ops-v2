"""CPU unit tests for SM120 dynamic KV Split-K planner and Step 1 GQA split accounting."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk


def _assert_valid_plan(
    plan: dict,
    seq_lens: list[int],
    *,
    H_q: int,
    H_kv: int,
    D: int,
    num_sms: int,
    max_ctas: int | None = None,
) -> None:
    B = len(seq_lens)
    gqa = H_q // H_kv
    q_groups = (gqa + 15) >> 4
    h_wu = H_kv * q_groups
    min_ctas = B * h_wu
    eff_max_ctas = max(min_ctas, 2 * max(1, num_sms)) if (max_ctas is None and B > 0) else (max_ctas or 0)
    partial_stride = max(1, eff_max_ctas // h_wu) if B > 0 else 1

    wt = plan["work_table"]
    assert plan["total_ctas"] == len(wt)
    assert plan["partial_stride"] == partial_stride
    assert len(plan["splits_per_req"]) == B

    if B == 0:
        assert wt == []
        assert plan["total_split_slots"] == 0
        return

    assert plan["total_ctas"] <= eff_max_ctas
    assert plan["total_split_slots"] <= partial_stride

    s_cap = 32 if D >= 128 else 64
    seen_unsplit = False
    # Map (b, h_kv, q_grp) -> list of (split_id, active_splits, k_st, k_en, split_base)
    by_wu: dict[tuple[int, int, int], list[tuple[int, int, int, int, int]]] = {}
    req_split_ranges: dict[int, tuple[int, int]] = {}

    for w0, w1, w2, w3 in wt:
        b = w0 & 0xFFFF
        h_kv = (w0 >> 16) & 0xFF
        q_grp = (w0 >> 24) & 0xFF
        k_st = w1 & 0xFFFF
        k_en = (w1 >> 16) & 0xFFFF
        sp = w2 & 0xFFFF
        sb = (w2 >> 16) & 0xFFFF
        split_base = w3

        assert 0 <= b < B
        assert 0 <= h_kv < H_kv
        assert 0 <= q_grp < q_groups
        assert 1 <= sb <= s_cap
        assert 0 <= sp < sb
        assert sb == plan["splits_per_req"][b]

        if sb > 1:
            assert not seen_unsplit, "Split CTAs must precede unsplit CTAs"
            assert k_en > k_st, f"Split CTA must never be empty: b={b} sp={sp} [{k_st}, {k_en})"
            assert 0 <= split_base and split_base + sb <= partial_stride
            prev = req_split_ranges.get(b)
            if prev is None:
                req_split_ranges[b] = (split_base, sb)
            else:
                assert prev == (split_base, sb)
        else:
            seen_unsplit = True
            assert sp == 0 and split_base == 0

        by_wu.setdefault((b, h_kv, q_grp), []).append((sp, sb, k_st, k_en, split_base))

    # Every (b, h_kv, q_grp) must be covered exactly once with contiguous tile partition [0, nb)
    assert len(by_wu) == B * H_kv * q_groups
    for b, sl in enumerate(seq_lens):
        nb = ((sl + 31) >> 5) if sl > 0 else 0
        sb = plan["splits_per_req"][b]
        if nb == 0:
            assert sb == 1, f"seq_len={sl} must never split (got sb={sb})"
        for h_kv in range(H_kv):
            for q_grp in range(q_groups):
                entries = sorted(by_wu[(b, h_kv, q_grp)], key=lambda t: t[0])
                assert len(entries) == sb
                assert [e[0] for e in entries] == list(range(sb))
                if sb == 1:
                    assert entries[0][2] == 0 and entries[0][3] == nb
                else:
                    cursor = 0
                    lens = []
                    for _, _, k_st, k_en, _ in entries:
                        assert k_st == cursor
                        assert k_en > k_st
                        lens.append(k_en - k_st)
                        cursor = k_en
                    assert cursor == nb
                    assert max(lens) - min(lens) <= 1, f"Uneven tile split: {lens}"

    # Verify all split requests have mutually disjoint partial slot ranges
    occupied: set[int] = set()
    for b, (base, sb) in req_split_ranges.items():
        slots = set(range(base, base + sb))
        assert occupied.isdisjoint(slots), f"Overlapping partial slots for req {b}: {base}..{base+sb}"
        occupied.update(slots)
    assert len(occupied) == plan["total_split_slots"]


@pytest.mark.cpu
@pytest.mark.parametrize("kv_len", [0, 1, 31, 32, 33, 128, 32768])
@pytest.mark.parametrize("D", [32, 64, 128, 256])
def test_planner_boundary_kv_lengths_and_head_dims(kv_len: int, D: int) -> None:
    plan = dec_bk.compute_dynamic_split_plan_cpu(
        [kv_len], H_q=16, H_kv=2, D=D, num_sms=170,
    )
    _assert_valid_plan(plan, [kv_len], H_q=16, H_kv=2, D=D, num_sms=170)
    if kv_len <= 128:
        assert plan["splits_per_req"] == [1]
    else:
        assert plan["splits_per_req"][0] > 1
        assert plan["splits_per_req"][0] <= (32 if D >= 128 else 64)


@pytest.mark.cpu
@pytest.mark.parametrize("gqa", [1, 4, 8, 16, 32, 33, 64])
def test_planner_gqa_ratios_and_q_groups(gqa: int) -> None:
    H_kv = 2
    H_q = H_kv * gqa
    sls = [0, 1, 31, 32, 33, 128, 4096, 32768]
    plan = dec_bk.compute_dynamic_split_plan_cpu(
        sls, H_q=H_q, H_kv=H_kv, D=128, num_sms=170,
    )
    _assert_valid_plan(plan, sls, H_q=H_q, H_kv=H_kv, D=128, num_sms=170)
    # 32K request must get more splits than 128-token requests
    assert plan["splits_per_req"][-1] > plan["splits_per_req"][5]
    assert plan["splits_per_req"][0] == 1


@pytest.mark.cpu
def test_planner_extreme_skew_and_zipf_distributions() -> None:
    zipf32 = [max(64, min(32768, int(round(32768 / ((i + 1) ** 1.35))))) for i in range(32)]
    cases = [
        ("7x128_1x32k", [128] * 7 + [32768], 16, 2, 128),
        ("1x32k_7x128", [32768] + [128] * 7, 16, 2, 128),
        ("7x128_1x32k_d256", [128] * 7 + [32768], 16, 2, 256),
        ("14x256_2x16k", [256] * 14 + [16384] * 2, 16, 2, 128),
        ("zipf32", zipf32, 16, 2, 128),
        ("padded_12x0_4x8k", [0] * 12 + [8192] * 4, 32, 4, 128),
        ("all_zero", [0] * 16, 16, 2, 128),
        ("all_short", [128] * 8, 16, 2, 128),
        ("mixed_odd_edges", [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 224, 225, 256, 4096, 32768], 32, 4, 128),
        ("gqa32_skew", [128] * 3 + [16384], 64, 2, 128),
        ("neg_clamped", [-5, 0, 1, 32768], 16, 2, 128),
    ]
    for name, sls, H_q, H_kv, D in cases:
        plan = dec_bk.compute_dynamic_split_plan_cpu(
            torch.tensor(sls, dtype=torch.int32), H_q=H_q, H_kv=H_kv, D=D, num_sms=170,
        )
        _assert_valid_plan(plan, sls, H_q=H_q, H_kv=H_kv, D=D, num_sms=170)
        if name in ("7x128_1x32k", "1x32k_7x128", "7x128_1x32k_d256"):
            long_idx = sls.index(32768)
            assert plan["splits_per_req"][long_idx] >= 16, f"{name}: expected >=16 splits for 32K, got {plan}"
            for i, sl in enumerate(sls):
                if sl == 128:
                    assert plan["splits_per_req"][i] == 1, f"{name}: 128-token req should stay unsplit"
        if name == "zipf32":
            assert plan["splits_per_req"][0] > plan["splits_per_req"][-1]
        if name in ("all_zero", "all_short"):
            assert plan["splits_per_req"] == [1] * len(sls)
            assert plan["total_split_slots"] == 0


@pytest.mark.cpu
def test_planner_edge_cases_and_validation() -> None:
    # B == 0
    p0 = dec_bk.compute_dynamic_split_plan_cpu([], H_q=16, H_kv=2, D=128, num_sms=170)
    _assert_valid_plan(p0, [], H_q=16, H_kv=2, D=128, num_sms=170)
    assert p0["total_ctas"] == 0

    # force_unsplit=True
    pf = dec_bk.compute_dynamic_split_plan_cpu(
        [128] * 7 + [32768], H_q=16, H_kv=2, D=128, num_sms=170, force_unsplit=True,
    )
    _assert_valid_plan(pf, [128] * 7 + [32768], H_q=16, H_kv=2, D=128, num_sms=170)
    assert pf["splits_per_req"] == [1] * 8 and pf["best_chunk"] == -1

    # B > 4096 fast unsplit fallback
    big_sls = [64] * 4097
    pbig = dec_bk.compute_dynamic_split_plan_cpu(big_sls, H_q=8, H_kv=1, D=128, num_sms=170)
    assert pbig["best_chunk"] == -1
    assert pbig["splits_per_req"] == [1] * 4097
    assert pbig["total_ctas"] == 4097

    # Error handling
    with pytest.raises(ValueError):
        dec_bk.compute_dynamic_split_plan_cpu([128], H_q=15, H_kv=2, D=128)
    with pytest.raises(NotImplementedError):
        dec_bk.compute_dynamic_split_plan_cpu([128], H_q=128, H_kv=1, D=128)
    with pytest.raises(ValueError):
        dec_bk.compute_dynamic_split_plan_cpu([128, 128], H_q=16, H_kv=2, D=128, max_ctas=3)


@pytest.mark.cpu
def test_step1_auto_kv_split_gqa_accounting_and_d128_cap() -> None:
    fake_ctx = SimpleNamespace(sm_major=12, device_index=0, sm_count=170)
    dec_bk._SPLIT_CACHE.clear()
    with patch.object(dec_bk, "current_device_ctx", return_value=fake_ctx):
        # GQA=32 (q_groups=2) doubles work units -> halves split-K vs GQA=8 (q_groups=1)
        ns_gqa8 = dec_bk._auto_kv_split(8, 2, device="cpu", max_blocks=128, D=128, H_q=16)
        ns_gqa32 = dec_bk._auto_kv_split(8, 2, device="cpu", max_blocks=128, D=128, H_q=64)
        assert ns_gqa32 < ns_gqa8, f"Expected GQA=32 ({ns_gqa32}) < GQA=8 ({ns_gqa8})"

        # D>=128 single-pass register-resident reduction cap (<= 32)
        ns_d128_32k = dec_bk._auto_kv_split(1, 2, device="cpu", max_blocks=1024, D=128, H_q=16)
        ns_d256_32k = dec_bk._auto_kv_split(1, 2, device="cpu", max_blocks=1024, D=256, H_q=16)
        ns_d64_32k = dec_bk._auto_kv_split(1, 2, device="cpu", max_blocks=1024, D=64, H_q=16)
        assert ns_d128_32k <= 32
        assert ns_d256_32k <= 32
        assert ns_d64_32k <= 64
