"""SM120 MXFP8 DP wave boundaries and launch parity. No GPU required."""
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from fish_scales_ops._core import config
from fish_scales_ops._core.device_ctx import DeviceContext
from fish_scales_ops._core.plan import clear_plan_caches
from fish_scales_ops._ops.dense import registry, sm120

pytestmark = pytest.mark.cpu
_CTX = DeviceContext(0, 12, 0, 170, 102400, "sm_120a")
_DP32 = "dense_mxfp8_bf16_32x64_sm120"
_DP64 = "dense_mxfp8_bf16_64x64_sm120"


@pytest.fixture(autouse=True)
def reset_routing(monkeypatch):
    for key in ("DISABLE_PDL", "DISABLE_STREAMK", "BATCH_INVARIANT", "SMALLM_ROUTE",
                "FORCE_TILE", "FORCE_KSPLIT", "FORCE_SCHED_GROUP", "FORCE_SMALLM", "FORCE_MIN_BLOCKS"):
        monkeypatch.delenv("FSO_" + key, raising=False)
    monkeypatch.setattr(config, "_CFG", None)
    clear_plan_caches()
    yield
    clear_plan_caches()


@pytest.mark.parametrize("sms", [128, 170, 188])
def test_two_row_tiles_merge_only_across_one_wave(sms):
    backend = sm120.DenseSM120(replace(_CTX, sm_count=sms))
    for m in range(33, 64):
        for columns, expected in ((sms - 2, _DP32), (sms, _DP32), (sms + 2, _DP64),
                                  (2 * sms, _DP64), (2 * sms + 2, _DP32)):
            plan = backend.plan(m, columns * 64, 2560)
            assert plan.kernel_id == expected
            assert plan.grid == (columns if expected == _DP64 else columns * 2, 1, 1)
            assert plan.split_k == 1 and plan.workspace.size_bytes == 0


@pytest.mark.parametrize("n", [12416, 18432])
def test_only_plain_prequant_changes(n):
    backend = sm120.DenseSM120(_CTX)
    for k in (128, 2048, 2560, 4096, 12288):
        assert backend.plan(32, n, k).kernel_id == _DP32
        assert backend.plan(64, n, k).kernel_id == _DP64
        for m in (33, 40, 48, 56, 63):
            assert backend.plan(m, n, k).kernel_id == _DP64
            for kwargs in ({"bf16x": True}, {"has_bias": True}, {"has_res": True}, {"act_code": 1}):
                assert backend.plan(m, n, k, **kwargs).kernel_id == _DP32
            assert backend.plan(m, n, k, quantized=True).kernel_id == "dense_mxfp8_quant_32x64_sm120"
    other = sm120.DenseSM120(replace(_CTX, sm_minor=1, name="sm_121a"))
    assert other.plan(48, n, 2560).kernel_id == _DP32


def test_preserve_smallm_narrow_n_and_tp():
    backend = sm120.DenseSM120(_CTX)
    assert backend.plan(1, 2048, 4096).op_family == "sm120.smallm"
    assert backend.plan(48, 2560, 9216).split_k == 4
    assert backend.plan(48, 2560, 4096).kernel_id == "dense_mxfp8_bf16_32x64_bk128_sm120"
    for n in (6144, 6272, 9216, 10240):
        assert backend.plan(56, n, 2560).kernel_id == _DP32


@pytest.mark.parametrize("env,value,expected", [
    ("FORCE_KSPLIT", "1", _DP32), ("FORCE_KSPLIT", "4", "dense_mxfp8_splitk_sm120"),
    ("FORCE_TILE", "32x64", _DP32), ("FORCE_MIN_BLOCKS", "2", _DP32),
    ("SMALLM_ROUTE", "on", "dense_smallm_prequant_sm120"),
    ("DISABLE_STREAMK", "1", _DP64), ("BATCH_INVARIANT", "1", _DP64),
])
def test_existing_switches(monkeypatch, env, value, expected):
    # SM120 ignores the batch-invariant environment switch, but honors the tuned flag.
    monkeypatch.setenv("FSO_" + env, value)
    plan = sm120.DenseSM120(_CTX).plan(48, 18432, 2560)
    assert plan.kernel_id == expected


@pytest.mark.parametrize("bi,force", [(1, -1), (1, 4), (0, 1)])
def test_tuned_bi_and_force(monkeypatch, bi, force):
    family = sm120.get_tuning_table(12)["families"]["dense_mxfp8"]
    monkeypatch.setitem(family, "batch_invariant", bi)
    monkeypatch.setitem(family, "force_route", force)
    assert sm120.DenseSM120(_CTX).plan(48, 18432, 2560).kernel_id == _DP32


@pytest.mark.parametrize("pdl", [0, 1])
def test_route_and_launch_scalars(monkeypatch, pdl):
    monkeypatch.setenv("FSO_DISABLE_PDL", str(1 - pdl))
    monkeypatch.setattr(registry, "current_device_ctx", lambda: _CTX)
    monkeypatch.setattr(sm120, "device_guard", lambda dev: nullcontext())
    monkeypatch.setattr(sm120, "dummy_u16", lambda dev: torch.empty(1, dtype=torch.uint16))
    launches = []
    monkeypatch.setattr(sm120, "get_kernel", lambda name, arch: lambda *args: launches.append((name, *args[-3:])))
    backend = sm120.DenseSM120(_CTX)
    m, n, k = 48, 12416, 2560
    x, w = (torch.empty((d, k), dtype=torch.float8_e4m3fn) for d in (m, n))
    sx, sw = (torch.empty((k // 128, d), dtype=torch.int32).t() for d in (m, n))
    monkeypatch.setattr(sm120, "quantize_1x32_packed", lambda *args: (x, sx))
    assert registry.mxfp8_dense_route_sm120(m, n, k) == [64, 64, 4, 2, 0, 1, 0, 0]
    backend.linear_mxfp8_raw(x, w, sx, sw, None, None, 0, 0, 0, m, n, k)
    backend.linear_mxfp8_bf16x(torch.empty((m, k), dtype=torch.bfloat16), w, sw)
    backend.linear_mxfp8_quantized_raw(x, w, sx, sw, None, 0, 0, m, n, k)
    bias = torch.empty(n, dtype=torch.bfloat16)
    backend.linear_mxfp8_raw(x, w, sx, sw, bias, None, 1, 0, 0, m, n, k)
    # The BF16 fallback and plain launcher must retain separate cached plans.
    backend.linear_mxfp8_raw(x, w, sx, sw, None, None, 0, 0, 0, m, n, k)
    assert [launch[0] for launch in launches] == [_DP64, _DP32, "dense_mxfp8_quant_32x64_sm120", _DP32, _DP64]
    cases = ({}, {"bf16x": True}, {"quantized": True}, {"has_bias": True}, {})
    for launch, kwargs in zip(launches, cases, strict=True):
        plan = backend.plan(m, n, k, **kwargs)
        assert launch == (plan.kernel_id, plan.get_extra("swizzle_log2"), plan.grid[0], pdl)
        assert int(plan.pdl) == pdl
