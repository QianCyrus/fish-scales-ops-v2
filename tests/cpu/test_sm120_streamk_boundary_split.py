"""CPU-only verification of SM120 tile-boundary-aligned Stream-K partitioning.

Tests >= 1,200 diverse (sk_tiles, total_kp, grid_x) configurations — including all
official RTX 5090 model Stream-K shapes, sub-wave Stream-K, multi-wave Stream-K,
prime/edge cases, and exact DP optimality checks — using the exact bit-for-bit
Python mirror of the GPU kernel `_sk_decode_cta_range` and `_sk_reduce_peers`.
"""
from __future__ import annotations

import random

from fish_scales_ops._ops.dense.sm120 import (
    _sk_uniform_merges,
    decode_sk_cta_range,
    plan_sk_boundary_split,
)


def _simulate_kernel(sk_tiles: int, total_kp: int, grid_x: int, packed: tuple[int, int, int, int]) -> int:
    """Simulate every CTA's Stream-K decode, partial store, and peer reduction."""
    sk_p0, sk_p1, sk_p2, sk_p3 = packed
    for p in packed:
        assert 0 <= p < (1 << 30), f"packed param out of non-negative 30-bit Int32 range: {packed}"

    total_iters = sk_tiles * total_kp
    max_iters = (total_iters + grid_x - 1) // grid_x

    by_rank: list[tuple[int, int, int, int, int, int]] = []
    for rank in range(grid_x):
        bidx = (grid_x - 1) - rank
        st, en, be, ee = decode_sk_cta_range(sk_tiles, total_kp, grid_x, rank, sk_p0, sk_p1, sk_p2, sk_p3)
        by_rank.append((rank, bidx, st, en, be, ee))

    cur_pos = 0
    for rank, bidx, st, en, be, ee in by_rank:
        assert st == cur_pos, f"gap/overlap at rank={rank} for {(sk_tiles, total_kp, grid_x)}: {st} != {cur_pos}"
        assert st <= en <= total_iters
        assert (en - st) <= max_iters, f"max_k_iters exceeded: {en - st} > {max_iters}"
        cur_pos = en
    assert cur_pos == total_iters, f"incomplete coverage: {cur_pos} != {total_iters}"

    partials: dict[int, tuple[int, int, int]] = {}
    flags = [0] * grid_x
    tile_slices: list[list[tuple[int, int]]] = [[] for _ in range(sk_tiles)]
    merges = 0
    for bidx in range(grid_x):
        rank = (grid_x - 1) - bidx
        _, _, st, en, be, ee = by_rank[rank]
        cur = st
        wrote_partial = False
        while cur < en:
            sk_idx = cur // total_kp
            kp_lo = cur - sk_idx * total_kp
            kp_hi = min(total_kp, kp_lo + (en - cur))
            cur += kp_hi - kp_lo
            if kp_lo > 0:
                assert not wrote_partial, f"CTA bidx={bidx} wrote partial twice"
                wrote_partial = True
                assert flags[bidx] == 0
                partials[bidx] = (sk_idx, kp_lo, kp_hi)
                flags[bidx] = 1
                merges += 1
            else:
                slices = [(kp_lo, kp_hi)]
                if kp_hi < total_kp:
                    tile_iter_end = (sk_idx + 1) * total_kp
                    peer_iter = en
                    peer_rank = rank + 1
                    while peer_iter < tile_iter_end:
                        assert peer_rank < grid_x
                        peer_bidx = (grid_x - 1) - peer_rank
                        assert peer_bidx < bidx, "peer_bidx must be strictly less than owner bidx"
                        assert flags[peer_bidx] == 1, f"peer {peer_bidx} not ready before owner {bidx}"
                        p_sk, p_lo, p_hi = partials[peer_bidx]
                        assert p_sk == sk_idx, f"peer tile mismatch: {p_sk} != {sk_idx}"
                        slices.append((p_lo, p_hi))
                        flags[peer_bidx] = 0
                        peer_len = be + (1 if peer_rank < ee else 0)
                        assert peer_len > 0, "zero-length peer inside split tile"
                        peer_iter += peer_len
                        peer_rank += 1
                assert slices[0][0] == 0
                for a, b in zip(slices, slices[1:]):
                    assert a[1] == b[0], f"non-contiguous tile K-slices: {slices}"
                assert slices[-1][1] == total_kp
                assert not tile_slices[sk_idx], f"tile {sk_idx} reduced twice"
                tile_slices[sk_idx] = slices

    assert all(tile_slices[t] for t in range(sk_tiles)), "missing output tile"
    assert all(f == 0 for f in flags), f"stale non-zero flags after replay: {sum(flags)}"
    return merges


def _exact_dp_min_merges(sk_tiles: int, total_kp: int, grid_x: int) -> int:
    total_iters = sk_tiles * total_kp
    max_iters = (total_iters + grid_x - 1) // grid_x
    dc_of = [0] + [(dt * total_kp + max_iters - 1) // max_iters for dt in range(1, sk_tiles + 1)]
    pruned: list[tuple[int, int]] = []
    for dt in range(1, sk_tiles + 1):
        dc = dc_of[dt]
        if dc > grid_x:
            continue
        if any(dc_of[a] + dc_of[dt - a] <= dc for a in range(1, dt // 2 + 1)):
            continue
        pruned.append((dt, dc))
    inf = 10**9
    dp = [[inf] * (grid_x + 1) for _ in range(sk_tiles + 1)]
    for c in range(grid_x + 1):
        dp[0][c] = 0
    for t in range(1, sk_tiles + 1):
        for dt, dc in pruned:
            if dt > t:
                break
            prev = dp[t - dt]
            cur = dp[t]
            cost = dc - 1
            for c in range(dc, grid_x + 1):
                v = prev[c - dc] + cost
                if v < cur[c]:
                    cur[c] = v
    return dp[sk_tiles][grid_x]


def test_sm120_streamk_boundary_split_known_official_shapes() -> None:
    """Verify exact expected merge reductions on headline RTX 5090 Stream-K shapes."""
    expected = [
        ("896x4096x4096", 224, 32, 170, 161, 108),
        ("issue12_tower_fc1_M1079", 190, 10, 170, 150, 80),
        ("issue12_tower_fc2_M533_subwave", 50, 40, 150, 145, 100),
        ("issue12_llm_o_M384_subwave", 48, 32, 144, 138, 96),
        ("qwen3_4b_gate_up_M1024_2048", 196, 20, 170, 160, 104),
        ("qwen3_4b_gate_up_M512", 268, 20, 170, 148, 124),
        ("qwen3_4b_wqkv_M512", 192, 20, 170, 158, 132),
        ("qwen35_35a3_gdn_in_M256", 192, 16, 170, 150, 110),
        ("cubic_8192", 178, 64, 170, 167, 120),
        ("gen_1536x16384x4096", 176, 32, 170, 164, 90),
        ("subwave_128x8192x8192_already_opt", 64, 64, 128, 64, 64),
    ]
    for name, sk_tiles, kb, grid_x, exp_u, exp_new in expected:
        u_m = _sk_uniform_merges(sk_tiles, kb, grid_x)
        assert u_m == exp_u, f"{name}: uniform merges {u_m} != {exp_u}"
        packed = plan_sk_boundary_split(sk_tiles, kb, grid_x)
        new_m = _simulate_kernel(sk_tiles, kb, grid_x, packed)
        assert new_m == exp_new, f"{name}: boundary merges {new_m} != {exp_new}"
        if exp_new == exp_u:
            assert packed == (0, 0, 0, 0), f"{name}: expected uniform fallback when no reduction"


def test_sm120_streamk_boundary_split_1200_configs_invariants() -> None:
    """Verify exact coverage, zero overlap, non-increasing max_k_iters, and merge reduction on >= 1,200 configs."""
    rng = random.Random(20261212)
    configs: list[tuple[int, int, int]] = [
        (1, 1, 1),
        (1, 1, 2),
        (1, 8, 1),
        (1, 8, 4),
        (2, 1, 3),
        (3, 2, 2),
        (170, 32, 170),
        (171, 32, 170),
        (339, 32, 170),
        (340, 32, 170),
    ]
    for _ in range(600):
        configs.append((rng.randint(171, 339), rng.choice([8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128]), 170))
    for _ in range(300):
        s = rng.choice([2, 3, 4])
        t = rng.randint(1, 170 // s)
        configs.append((t, rng.randint(4, 128), t * s))
    for _ in range(350):
        c = rng.randint(1, 256)
        configs.append((rng.randint(1, 3 * c), rng.randint(1, 128), c))

    assert len(configs) >= 1200
    total_u = 0
    total_new = 0
    improved = 0
    for sk_tiles, kb, grid_x in configs:
        u_m = _sk_uniform_merges(sk_tiles, kb, grid_x)
        packed = plan_sk_boundary_split(sk_tiles, kb, grid_x)
        new_m = _simulate_kernel(sk_tiles, kb, grid_x, packed)
        assert new_m <= u_m, f"merge regression on {(sk_tiles, kb, grid_x)}: {new_m} > {u_m}"
        if new_m < u_m:
            improved += 1
        total_u += u_m
        total_new += new_m

    assert improved > 800
    assert total_new < total_u


def test_sm120_streamk_boundary_split_matches_exact_dp() -> None:
    """Cross-check Klein-Sail 2-region+tail planner against exact DP on 200 diverse shapes."""
    rng = random.Random(777)
    configs: list[tuple[int, int, int]] = [
        (224, 32, 170),
        (190, 10, 170),
        (50, 40, 150),
        (48, 32, 144),
        (196, 20, 170),
        (268, 20, 170),
        (192, 16, 170),
        (236, 16, 170),
        (230, 16, 170),
        (178, 64, 170),
        (176, 32, 170),
    ]
    for _ in range(100):
        configs.append((rng.randint(171, 339), rng.choice([8, 10, 16, 20, 32, 48, 64]), 170))
    for _ in range(50):
        s = rng.choice([2, 3, 4])
        t = rng.randint(2, 56)
        configs.append((t, rng.randint(8, 64), t * s))
    for _ in range(50):
        c = rng.randint(8, 120)
        configs.append((rng.randint(1, 2 * c), rng.randint(4, 64), c))

    exact_matches = 0
    dp_saved_tot = 0
    new_saved_tot = 0
    for sk_tiles, kb, grid_x in configs:
        u_m = _sk_uniform_merges(sk_tiles, kb, grid_x)
        dp_m = _exact_dp_min_merges(sk_tiles, kb, grid_x)
        packed = plan_sk_boundary_split(sk_tiles, kb, grid_x)
        new_m = _simulate_kernel(sk_tiles, kb, grid_x, packed)
        assert new_m >= dp_m
        if new_m == dp_m:
            exact_matches += 1
        dp_saved_tot += u_m - dp_m
        new_saved_tot += u_m - new_m

    assert exact_matches / len(configs) >= 0.98
    assert new_saved_tot >= int(0.99 * dp_saved_tot)


def test_sm120_streamk_boundary_split_guards_and_lru_cache() -> None:
    """Degenerate inputs fall back to uniform (0,0,0,0), and repeated lookups hit host LRU cache."""
    assert plan_sk_boundary_split(0, 32, 170) == (0, 0, 0, 0)
    assert plan_sk_boundary_split(224, 0, 170) == (0, 0, 0, 0)
    assert plan_sk_boundary_split(224, 32, 1) == (0, 0, 0, 0)
    assert plan_sk_boundary_split(40000, 32, 170) == (0, 0, 0, 0)
    assert decode_sk_cta_range(0, 32, 170, 0, 0, 0, 0, 0) == (0, 0, 0, 0)

    plan_sk_boundary_split.cache_clear()
    first = plan_sk_boundary_split(224, 32, 170)
    second = plan_sk_boundary_split(224, 32, 170)
    assert first == second and first[0] > 0
    info = plan_sk_boundary_split.cache_info()
    assert info.hits >= 1
    assert info.maxsize == 1024
