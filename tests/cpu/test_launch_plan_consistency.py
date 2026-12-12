"""CPU-only single-source LaunchPlan consistency, workspace honesty, latency, and Keel vector tests."""
from __future__ import annotations

import contextlib
import json
import pathlib
import time
import tracemalloc

import pytest
import torch

from build import manifest as build_manifest
from fish_scales_ops._core import config as cfg_mod
from fish_scales_ops._core.device_ctx import DeviceContext
from fish_scales_ops._core.plan import LaunchPlan, WorkspaceSpec, clear_plan_caches
from fish_scales_ops._core.routing import select_dense_family
from fish_scales_ops._ops.attention.sm120 import DecodeSM120
from fish_scales_ops._ops.dense import (
    DenseSM90,
    DenseSM100,
    DenseSM120,
    mxfp8_dense_route_sm120,
    plan_dense,
    registry as dense_registry,
    sm90 as sm90_mod,
    sm100 as sm100_mod,
    sm120 as sm120_mod,
)
from fish_scales_ops.gemm import _epilogue as E, _sm100_dispatch
from tools import export_dispatch_vectors as exporter

pytestmark = pytest.mark.cpu

_H200_CTX = DeviceContext(0, 9, 0, 132, 232448, "NVIDIA H200")
_B300_CTX = DeviceContext(0, 10, 3, 148, 232448, "NVIDIA B300")
_RTX5090_CTX = DeviceContext(0, 12, 0, 170, 101376, "NVIDIA GeForce RTX 5090")


def _reset_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "FSO_DISABLE_PDL",
        "FSO_BATCH_INVARIANT",
        "FSO_DISABLE_STREAMK",
        "FSO_FORCE_KSPLIT",
        "FSO_FORCE_TILE",
        "FSO_FORCE_MIN_BLOCKS",
        "FSO_FORCE_SMALLM",
        "FSO_FORCE_SCHED_GROUP",
        "FSO_SMALLM_ROUTE",
        "FSO_SM90_DENSE_SPLITK",
        "FSO_SM90_SPLITK_S",
        "FSO_SM90_SWAP_MAX_M",
        "FSO_SM90_SWAP_BN",
        "FSO_SM90_SWIGLU_TRIGGER",
        "FSO_SM90_SWIGLU_WPREF",
        "FSO_ATTN_DECODE_SPLIT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cfg_mod, "_CFG", None)
    monkeypatch.setattr(sm90_mod, "_SPLITK_MODE_RESOLVED", None)
    monkeypatch.setattr(sm90_mod, "_SPLITK_S_RESOLVED", None)
    monkeypatch.setattr(sm90_mod, "_SWIGLU_TRIGGER_RESOLVED", None)
    clear_plan_caches()


def test_b300_reproduced_dispatch_bug_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test for the reproduced B300 (M=1, N=2048, K=4096) dispatch inconsistency."""
    _reset_env(monkeypatch)
    monkeypatch.setattr(sm100_mod, "device_guard", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(sm100_mod, "dummy_bf16_1d", lambda dev: torch.zeros((1,), dtype=torch.bfloat16, device=dev))
    monkeypatch.setattr(sm100_mod, "dummy_bf16_2d", lambda dev: torch.zeros((1, 1), dtype=torch.bfloat16, device=dev))

    launched: list[str] = []
    monkeypatch.setattr(sm100_mod, "get_kernel", lambda name, arch: (lambda *_args: launched.append(name)))

    M, N, K = 1, 2048, 4096
    backend = DenseSM100(_B300_CTX)

    # 1. Identity epilogue: all 4 surfaces must agree on sm100.decode / sm100_sk_128x8_s4_id
    lp = backend.plan(M, N, K)
    route = _sm100_dispatch.plan(M, N, K, device=_B300_CTX)
    lp_dispatch = _sm100_dispatch.launch_plan(M, N, K, device=_B300_CTX)
    fam = select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=_B300_CTX)

    assert lp.kernel_id == "sm100_sk_128x8_s4_id"
    assert lp.op_family == "sm100.decode"
    assert route == "sm100.decode"
    assert isinstance(route, str)
    assert route.kernel_id == "sm100_sk_128x8_s4_id"
    assert route.launch_plan is lp
    assert lp_dispatch is lp
    assert fam == "sm100.decode"

    x = torch.zeros((M, K), dtype=torch.float8_e4m3fn)
    w = torch.zeros((N, K), dtype=torch.float8_e4m3fn)
    sx = torch.zeros((128 * (K // 128),), dtype=torch.int32)
    sw = torch.zeros((N * (K // 128),), dtype=torch.int32)
    backend.linear_mxfp8_raw(x, w, sx, sw, None, None, 0, 0, 0, M, N, K)
    assert launched == ["sm100_sk_128x8_s4_id"]

    # 2. Quantized epilogue (fixes latent Epilogue.quantized vs quantized_out bug too)
    launched.clear()
    q_epi = E.Epilogue(quantized=True)
    q_lp = backend.plan(M, N, K, quantized=True)
    q_route = _sm100_dispatch.plan(M, N, K, q_epi, device=_B300_CTX)
    q_fam = select_dense_family(M, N, K, bf16x=False, quantized=True, ctx=_B300_CTX)

    assert q_route == "sm100.cascade"
    assert q_fam == "sm100.cascade"
    assert q_route.kernel_id == q_lp.kernel_id == "sm100_qout_128x64_c1x1"
    backend.linear_mxfp8_quantized_raw(x, w, sx, sw, None, 0, 0, M, N, K)
    assert launched == [q_lp.kernel_id]


def test_sm100_broad_grid_plan_vs_dispatch_vs_launch_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 100% parity between DenseSM100.plan(), _sm100_dispatch.plan(), select_dense_family(), and launch."""
    _reset_env(monkeypatch)
    monkeypatch.setattr(sm100_mod, "device_guard", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(sm100_mod, "dummy_bf16_1d", lambda dev: torch.zeros((1,), dtype=torch.bfloat16, device=dev))
    monkeypatch.setattr(sm100_mod, "dummy_bf16_2d", lambda dev: torch.zeros((1, 1), dtype=torch.bfloat16, device=dev))

    launched: list[str] = []
    monkeypatch.setattr(sm100_mod, "get_kernel", lambda name, arch: (lambda *_args: launched.append(name)))
    backend = DenseSM100(_B300_CTX)

    shapes = (
        (1, 2048, 4096),
        (4, 2048, 4096),
        (16, 2048, 1024),
        (16, 192, 1024),
        (32, 4096, 4096),
        (64, 4096, 2048),
        (128, 2560, 4096),
        (160, 6144, 2560),
        (256, 9216, 2048),
        (512, 2048, 1024),
        (2048, 2560, 9728),
        (4096, 2560, 4096),
        (4096, 2560, 9728),
    )

    for M, N, K in shapes:
        for has_bias, has_res, act_code in ((False, False, 0), (True, False, 0), (True, True, 1)):
            bias = torch.zeros((N,), dtype=torch.bfloat16) if has_bias else None
            res = torch.zeros((M, N), dtype=torch.bfloat16) if has_res else None
            act = "gelu_erf" if act_code else None
            epi = E.Epilogue(bias=bias, residual=res, activation=act) if (has_bias or has_res or act_code) else None

            lp = backend.plan(M, N, K, has_bias=has_bias, has_res=has_res, act_code=act_code)
            route = _sm100_dispatch.plan(M, N, K, epi, device=_B300_CTX)
            assert route.kernel_id == lp.kernel_id
            assert route == lp.op_family
            assert route.launch_plan is lp
            assert plan_dense(M, N, K, ctx=_B300_CTX, has_bias=has_bias, has_res=has_res, act_code=act_code) is lp

            if epi is None:
                assert select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=_B300_CTX) == lp.op_family

            # Spy actual launch for moderate shapes (avoid huge CPU allocations on 4096x9728)
            if M * K <= 256 * 4096 and N * K <= 4096 * 4096:
                launched.clear()
                m_pad = ((M + 127) // 128) * 128
                kb = K // 128
                x = torch.zeros((M, K), dtype=torch.float8_e4m3fn)
                w = torch.zeros((N, K), dtype=torch.float8_e4m3fn)
                sx = torch.zeros((m_pad * kb,), dtype=torch.int32)
                sw = torch.zeros((N * kb,), dtype=torch.int32)
                backend._launch_dense_mxfp8(
                    x, w, sx, sw, bias, res, int(has_bias), int(has_res), act_code, M, N, K, weights_ready=True
                )
                assert launched == [lp.kernel_id], f"Mismatch for {(M, N, K, has_bias, has_res, act_code)}: {launched} vs {lp.kernel_id}"


def test_sm90_broad_grid_plan_vs_launch_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DenseSM90.plan(), select_dense_family(), and launch_sm90_dense_fp8() agree 100%."""
    _reset_env(monkeypatch)
    monkeypatch.setattr(sm90_mod, "device_guard", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(sm90_mod, "dummy_u16", lambda dev: torch.zeros((1,), dtype=torch.uint16, device=dev))

    launched: list[tuple[str, int]] = []

    def fake_get_kernel(name: str, arch: int):
        assert arch == 9

        def _fn(*args):
            # grid_x is arg[11] on swapab/splitk and arg[10] on normal
            grid_x = int(args[11]) if "swapab" in name else int(args[10])
            launched.append((name, grid_x))

        return _fn

    monkeypatch.setattr(sm90_mod, "get_kernel", fake_get_kernel)
    backend = DenseSM90(_H200_CTX)

    for M, N, K in (
        (1, 2048, 4096),
        (16, 4096, 4096),
        (64, 2048, 4096),
        (96, 2560, 4096),
        (128, 2560, 2048),
        (256, 2560, 4096),
    ):
        for has_bias, has_res, act_code in ((False, False, 0), (True, False, 1), (True, True, 1)):
            lp = backend.plan(M, N, K, has_bias=has_bias, has_res=has_res, act_code=act_code)
            if not (has_bias or has_res or act_code):
                assert select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=_H200_CTX) == lp.op_family
            launched.clear()
            m_pad = (M + 3) & ~3
            kb = K // 128
            x = torch.zeros((M, K), dtype=torch.float8_e4m3fn)
            w = torch.zeros((N, K), dtype=torch.float8_e4m3fn)
            sx = torch.ones((m_pad, kb), dtype=torch.float32)
            sw = torch.ones(((N + 127) // 128, kb), dtype=torch.float32)
            bias = torch.zeros((N,), dtype=torch.bfloat16) if has_bias else None
            res = torch.zeros((M, N), dtype=torch.bfloat16) if has_res else None
            sm90_mod.launch_sm90_dense_fp8(
                x, w, sx, sw, bias, res, int(has_bias), int(has_res), act_code, M, N, K, _H200_CTX
            )
            assert launched == [(lp.kernel_id, lp.grid[0])]


def test_sm120_plan_vs_route_vs_launch_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DenseSM120.plan(), select_dense_family(), mxfp8_dense_route_sm120(), and launch agree."""
    _reset_env(monkeypatch)
    monkeypatch.setattr(sm120_mod, "device_guard", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(sm120_mod, "dummy_u16", lambda dev: torch.zeros((1,), dtype=torch.uint16, device=dev))
    monkeypatch.setattr(sm120_mod, "dummy_f32", lambda dev: torch.zeros((1,), dtype=torch.float32, device=dev))
    monkeypatch.setattr(sm120_mod, "dummy_i32", lambda dev: torch.zeros((1,), dtype=torch.int32, device=dev))
    monkeypatch.setattr(sm120_mod, "streamk_flags_i32", lambda dev, n: torch.zeros((max(1, n),), dtype=torch.int32, device=dev))
    monkeypatch.setattr(sm120_mod, "alloc_workspace", lambda nbytes, dev: torch.zeros((max(4, nbytes),), dtype=torch.uint8, device=dev))
    monkeypatch.setattr(dense_registry, "current_device_ctx", lambda: _RTX5090_CTX)

    launched: list[str] = []
    monkeypatch.setattr(sm120_mod, "get_kernel", lambda name, arch: (lambda *_args: launched.append(name)))
    backend = DenseSM120(_RTX5090_CTX)

    for M, N, K in (
        (1, 2048, 4096),   # smallm
        (16, 2048, 2048),  # smallm / mxfp8
        (64, 2560, 4096),  # split-K
        (128, 2560, 4096), # DP / split-K
        (256, 2048, 2048), # DP / hybrid SK
    ):
        lp = backend.plan(M, N, K, dtype="mxfp8")
        fam = select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=_RTX5090_CTX)
        assert fam == lp.op_family

        # Verify mxfp8_dense_route_sm120 matches allow_smallm=False LaunchPlan workspace & split_k
        lp_no_sm = sm120_mod.plan_sm120_dense(M, N, K, ctx=_RTX5090_CTX, allow_smallm=False)
        route_vec = mxfp8_dense_route_sm120(M, N, K)
        assert route_vec[0] == lp_no_sm.tile[0]
        assert route_vec[1] == lp_no_sm.tile[1]
        assert route_vec[5] == lp_no_sm.split_k
        assert route_vec[7] == lp_no_sm.workspace.size_bytes

        # Verify boundary-aligned Stream-K schedule (sk_p0..sk_p3) in LaunchPlan.extra matches plan_sk_boundary_split
        sk_t = lp.get_extra("sk_tiles")
        if sk_t is not None:
            exp_sk = sm120_mod.plan_sk_boundary_split(sk_t, K // 128, lp.grid[0]) if sk_t > 0 else (0, 0, 0, 0)
            got_sk = (lp.get_extra("sk_p0"), lp.get_extra("sk_p1"), lp.get_extra("sk_p2"), lp.get_extra("sk_p3"))
            assert got_sk == exp_sk

        # Spy actual linear_mxfp8_raw launch
        launched.clear()
        m_pad = (M + 3) & ~3
        kb = K // 128
        x = torch.zeros((M, K), dtype=torch.float8_e4m3fn)
        w = torch.zeros((N, K), dtype=torch.float8_e4m3fn)
        sx = torch.zeros((kb, m_pad), dtype=torch.int32).t()
        sw = torch.zeros((kb, N), dtype=torch.int32).t()
        backend.linear_mxfp8_raw(x, w, sx, sw, None, None, 0, 0, 0, M, N, K)
        assert launched[0] == lp.kernel_id
        if lp.split_k > 1:
            assert len(launched) == 2 and launched[1] == lp.get_extra("reduce_kernel")

        # Spy quantized-out path
        launched.clear()
        lp_q = backend.plan(M, N, K, dtype="mxfp8", quantized=True)
        backend.linear_mxfp8_quantized_raw(x, w, sx, sw, None, 0, 0, M, N, K)
        assert launched[0] == lp_q.kernel_id


def test_sm120_decode_attention_honest_workspace_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SM120 paged decode manifest & DecodeSM120.plan() report honest split-K workspace bytes."""
    _reset_env(monkeypatch)
    static_decode_specs = [
        s for s in build_manifest.ATTN_SPECS
        if s.name.startswith("mxfp8_decode_paged_d") and "_dyn_" not in s.name
    ]
    dyn_decode_specs = [
        s for s in build_manifest.ATTN_SPECS
        if s.name.startswith("mxfp8_decode_paged_dyn_d")
    ]
    plan_specs = [s for s in build_manifest.ATTN_SPECS if s.name == "mxfp8_decode_plan_splits_sm120"]
    assert len(static_decode_specs) == 4
    assert len(dyn_decode_specs) == 4
    assert len(plan_specs) == 1
    for spec in static_decode_specs:
        assert spec.workspace_formula != "0", f"{spec.name} still reports workspace_formula='0'"
        assert "num_splits" in spec.workspace_formula and "H_q" in spec.workspace_formula
    for spec in dyn_decode_specs:
        assert spec.workspace_formula != "0", f"{spec.name} still reports workspace_formula='0'"
        assert "max_ctas" in spec.workspace_formula and "partial_stride" in spec.workspace_formula and "H_q" in spec.workspace_formula
    assert plan_specs[0].workspace_formula != "0" and "max_ctas" in plan_specs[0].workspace_formula

    dec = DecodeSM120(_RTX5090_CTX)

    # Low batch -> split_k > 1 -> honest non-zero WorkspaceSpec matching m/l/o partials + sync_counter
    lp_split = dec.plan(B=1, H_q=32, H_kv=8, D=128, max_blocks=128)
    assert lp_split.kernel_id == "mxfp8_decode_paged_d128_sm120"
    assert lp_split.split_k > 1
    expected_bytes = 1 * 32 * (lp_split.split_k * (128 + 2) + 1) * 4
    assert lp_split.workspace == WorkspaceSpec(
        bytes_expr_or_size=expected_bytes,
        alignment=256,
        needs_zero_init=True,
        self_resetting=True,
        allow_concurrent_reuse=False,
    )
    assert lp_split.grid == (1 * 8 * 1, lp_split.split_k, 1)

    # High batch (>= 75% SM coverage) -> split_k == 1 -> zero workspace
    lp_nosplit = dec.plan(B=16, H_q=32, H_kv=8, D=128, max_blocks=128)
    assert lp_nosplit.split_k == 1
    assert lp_nosplit.workspace.size_bytes == 0
    assert lp_nosplit.workspace.needs_zero_init is False

    # Dynamic split-K mode -> honest fixed-address work_table + header + partials + sync_counter workspace
    lp_dyn = dec.plan(B=4, H_q=32, H_kv=8, D=128, max_blocks=128, dynamic_split=True)
    assert lp_dyn.kernel_id == "mxfp8_decode_paged_dyn_d128_sm120"
    assert lp_dyn.get_extra("planner_kernel") == "mxfp8_decode_plan_splits_sm120"
    assert lp_dyn.grid == (340, 1, 1)
    ps = 340 // 8
    exp_dyn_bytes = (340 * 4 + 4 + 32 * ps * (128 + 2) + 4 * 32) * 4
    assert lp_dyn.workspace == WorkspaceSpec(
        bytes_expr_or_size=exp_dyn_bytes,
        alignment=256,
        needs_zero_init=True,
        self_resetting=True,
        allow_concurrent_reuse=False,
    )


def test_cached_plan_hot_path_zero_alloc_and_sub_microsecond(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bounded LRU-cached LaunchPlan lookups are < 1 us and allocate zero bytes on decode hot path."""
    _reset_env(monkeypatch)
    b100 = DenseSM100(_B300_CTX)
    b90 = DenseSM90(_H200_CTX)
    b120 = DenseSM120(_RTX5090_CTX)
    dec120 = DecodeSM120(_RTX5090_CTX)

    # Warm all 4 planners
    p100 = b100.plan(1, 2048, 4096)
    p90 = b90.plan(1, 2048, 4096)
    p120 = b120.plan(1, 2048, 4096)
    pdec = dec120.plan(1, 32, 8, 128, max_blocks=128)
    assert b100.plan(1, 2048, 4096) is p100
    assert b90.plan(1, 2048, 4096) is p90
    assert b120.plan(1, 2048, 4096) is p120
    assert dec120.plan(1, 32, 8, 128, max_blocks=128) is pdec

    # Sub-microsecond cached lookup check directly on scalar-keyed LRU planner
    cached_fn = sm100_mod._plan_sm100_dense_cached
    key_args = (1, 2048, 4096, False, False, 0, False, True, 148, 3, 1, 1, 128, "mxfp8")
    ref = cached_fn(*key_args)
    assert ref is p100

    n_iters = 50_000
    t0 = time.perf_counter_ns()
    for _ in range(n_iters):
        got = cached_fn(*key_args)
    dt_ns = time.perf_counter_ns() - t0
    assert got is p100
    us_per_call = (dt_ns / n_iters) / 1000.0
    assert us_per_call < 1.0, f"Cached LaunchPlan lookup took {us_per_call:.3f} us (budget < 1.0 us)"

    # Also verify top-level Backend.plan() stays < 1.0 us across SM90/SM100/SM120 (best of 3 rounds against OS jitter)
    for label, backend, expected in (
        ("DenseSM90.plan", b90, p90),
        ("DenseSM100.plan", b100, p100),
        ("DenseSM120.plan", b120, p120),
    ):
        best_us = float("inf")
        got_b = None
        for _ in range(3):
            t_b = time.perf_counter_ns()
            for _ in range(20_000):
                got_b = backend.plan(1, 2048, 4096)
            best_us = min(best_us, (time.perf_counter_ns() - t_b) / 20_000 / 1000.0)
        assert got_b is expected and best_us < 1.0, f"{label}() took {best_us:.3f} us (budget < 1.0 us)"

    # Zero-allocation verification on hot cached path across all 3 dense planners
    tracemalloc.start()
    try:
        snap0 = tracemalloc.take_snapshot()
        for _ in range(2_000):
            _ = cached_fn(*key_args)
            _ = b90.plan(1, 2048, 4096)
            _ = b100.plan(1, 2048, 4096)
            _ = b120.plan(1, 2048, 4096)
        snap1 = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()
    # Filter to fish_scales_ops allocations (ignore tracemalloc internals)
    plan_diffs = [
        d for d in snap1.compare_to(snap0, "filename")
        if "fish_scales_ops" in str(d.traceback)
    ]
    total_plan_bytes = sum(max(0, d.size_diff) for d in plan_diffs)
    assert total_plan_bytes == 0, f"Cached LaunchPlan lookup allocated {total_plan_bytes} bytes: {plan_diffs}"


def test_keel_dispatch_vector_exporter_round_trip(tmp_path: pathlib.Path) -> None:
    """Verify tools/export_dispatch_vectors.py exports deterministic JSON matching live Backend.plan() 100%."""
    out_file = tmp_path / "keel_dispatch_vectors.json"
    rc_exp = exporter.main(["--output", str(out_file)])
    assert rc_exp == 0 and out_file.is_file()

    bundle = json.loads(out_file.read_text(encoding="utf-8"))
    assert bundle["schema_version"] == 1
    assert set(bundle["tuning_table_sha256"].keys()) == {"sm_90a", "sm_100f", "sm_120a"}
    assert set(bundle["kernel_abi"].keys()) == {"sm_90a", "sm_100f", "sm_120a"}
    assert "attention_sm120_decode_paged" in bundle["workspace_layout"]

    dense_vecs = bundle["dispatch_test_vectors"]
    attn_vecs = bundle["attention_decode_vectors"]
    assert len(dense_vecs) >= 200
    assert len(attn_vecs) == 28
    assert any(v["expected"]["op_family"] == "sm120.attention.decode_paged_dynamic" for v in attn_vecs)

    # Verify the B300 (1, 2048, 4096) regression cell is exported accurately
    b300_cells = [
        v for v in dense_vecs
        if v["request"]["arch"] == "sm_103a"
        and (v["request"]["M"], v["request"]["N"], v["request"]["K"]) == (1, 2048, 4096)
        and v["request"]["epilogue"] == "identity"
        and v["request"]["pdl"] is True
        and v["request"]["weights_ready"] is True
    ]
    assert len(b300_cells) == 1
    assert b300_cells[0]["expected"]["kernel_id"] == "sm100_sk_128x8_s4_id"
    assert b300_cells[0]["expected"]["op_family"] == "sm100.decode"

    # Verify at least one attention decode vector reports honest non-zero split-K workspace
    assert any(v["expected"]["workspace"]["bytes"] > 0 for v in attn_vecs)
    assert any(v["expected"]["workspace"]["bytes"] == 0 for v in attn_vecs)

    # Full CLI --verify round-trip check against live Backend.plan()
    rc_ver = exporter.main(["--verify", str(out_file)])
    assert rc_ver == 0
    checked, errors = exporter.verify_bundle(bundle)
    assert errors == [] and checked == len(dense_vecs) + len(attn_vecs)
