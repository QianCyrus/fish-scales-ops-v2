"""CPU-only contract tests for ALL 11 V2 new-namespace torch.library custom ops.

Covers:
  - `fish_scales_ops_comm` (6 ops):
      p2p_allreduce, p2p_allreduce_out, p2p_allreduce_rmsnorm,
      moe_combine_p2p, moe_combine_p2p_out, moe_combine_p2p_rmsnorm
  - `fish_scales_ops_gdn` (4 ops + public `fso.gdn.{decode, conv1d_update, decode_step}`):
      gdn_decode, gdn_decode_out, gdn_conv1d_update, gdn_conv1d_update_out
  - `fish_scales_ops_moe` (1 op):
      moe_layer_shared

Verifies for every op:
  1. Schema alias & mutation annotations (`is_write`, alias sets, return aliasing).
  2. `FakeTensor` / `Meta` output shapes and dtypes across key parameter regimes.
  3. PyTorch `SchemaCheckMode` compliance (both functional and mutating-out variants,
     plus a negative control proving aliasing violations are caught).
  4. `torch.compile(fullgraph=True)` traceability (`eager` and `aot_eager`) with zero graph breaks.
"""
from __future__ import annotations

import os
import subprocess
import sys
import pathlib

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import fish_scales_ops.comm  # noqa: F401 - triggers register_comm_ops()
import fish_scales_ops.gdn as fso_gdn  # triggers register_gdn_ops()
import fish_scales_ops.moe_shared  # noqa: F401 - triggers register_moe_shared_ops()

pytestmark = pytest.mark.cpu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


EXPECTED_OP_CONTRACTS = {
    ("fish_scales_ops_comm", "p2p_allreduce"): {
        "mutated_args": set(),
        "num_returns": 1,
        "return_aliases": [None],
    },
    ("fish_scales_ops_comm", "p2p_allreduce_out"): {
        "mutated_args": {"out"},
        "num_returns": 0,
        "return_aliases": [],
    },
    ("fish_scales_ops_comm", "p2p_allreduce_rmsnorm"): {
        "mutated_args": set(),
        "num_returns": 2,
        "return_aliases": [None, None],
    },
    ("fish_scales_ops_comm", "moe_combine_p2p"): {
        "mutated_args": set(),
        "num_returns": 1,
        "return_aliases": [None],
    },
    ("fish_scales_ops_comm", "moe_combine_p2p_out"): {
        "mutated_args": {"out"},
        "num_returns": 0,
        "return_aliases": [],
    },
    ("fish_scales_ops_comm", "moe_combine_p2p_rmsnorm"): {
        "mutated_args": set(),
        "num_returns": 2,
        "return_aliases": [None, None],
    },
    ("fish_scales_ops_gdn", "gdn_decode"): {
        "mutated_args": {"ssm_states"},
        "num_returns": 1,
        "return_aliases": [None],
    },
    ("fish_scales_ops_gdn", "gdn_decode_out"): {
        "mutated_args": {"ssm_states", "out"},
        "num_returns": 0,
        "return_aliases": [],
    },
    ("fish_scales_ops_gdn", "gdn_conv1d_update"): {
        "mutated_args": {"conv_state"},
        "num_returns": 1,
        "return_aliases": [None],
    },
    ("fish_scales_ops_gdn", "gdn_conv1d_update_out"): {
        "mutated_args": {"conv_state", "out"},
        "num_returns": 0,
        "return_aliases": [],
    },
    ("fish_scales_ops_moe", "moe_layer_shared"): {
        "mutated_args": set(),
        "num_returns": 1,
        "return_aliases": [None],
    },
}


def _get_overload(ns: str, name: str):
    ns_obj = getattr(torch.ops, ns)
    packet = getattr(ns_obj, name)
    return packet.default


@pytest.mark.parametrize(("ns", "op_name"), sorted(EXPECTED_OP_CONTRACTS))
def test_schema_alias_and_mutation_annotations(ns: str, op_name: str) -> None:
    spec = EXPECTED_OP_CONTRACTS[(ns, op_name)]
    ov = _get_overload(ns, op_name)
    schema = ov._schema

    mutated = {arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write}
    assert mutated == spec["mutated_args"], (
        f"{ns}::{op_name}: mutated args {mutated} != expected {spec['mutated_args']} ({schema})"
    )

    # Every mutated arg must have its own non-empty alias set, distinct from other mutated args.
    alias_sets = []
    for arg in schema.arguments:
        if arg.alias_info is not None:
            assert arg.alias_info.is_write, f"{ns}::{op_name}: unexpected non-write alias on {arg.name}"
            alias_sets.append((arg.name, frozenset(arg.alias_info.before_set)))
    seen_sets = [s for _, s in alias_sets]
    assert len(seen_sets) == len(set(seen_sets)), f"{ns}::{op_name}: overlapping alias sets {alias_sets}"

    # Verify return count and zero unintended return aliasing.
    assert len(schema.returns) == spec["num_returns"], (
        f"{ns}::{op_name}: returns {len(schema.returns)} != expected {spec['num_returns']}"
    )
    for ret, exp_alias in zip(schema.returns, spec["return_aliases"]):
        assert ret.alias_info is exp_alias, (
            f"{ns}::{op_name}: return alias_info {ret.alias_info!r} != {exp_alias!r}"
        )


def test_fake_tensor_and_meta_shapes_dtypes_all_new_ops() -> None:
    B, HV, V, K, SLOTS = 4, 8, 128, 128, 16
    H_K = 4
    qkv_dim = 2 * H_K * K + HV * V
    hidden = 256
    M, topk = 8, 2

    with FakeTensorMode():
        # --- fish_scales_ops_comm (6 ops) ---
        x = torch.empty((M, hidden), dtype=torch.bfloat16, device="cuda")
        res = torch.empty((M, hidden), dtype=torch.bfloat16, device="cuda")
        nw = torch.empty((hidden,), dtype=torch.bfloat16, device="cuda")
        dn = torch.empty((1, M * topk, hidden), dtype=torch.bfloat16, device="cuda")
        sof = torch.empty((M * topk,), dtype=torch.int32, device="cuda")
        tw = torch.empty((M, topk), dtype=torch.float32, device="cuda")
        ptrs = (0, 0, 0, 0, 0, hidden, 64, 7, 16, 8, 0)

        y_ar = torch.ops.fish_scales_ops_comm.p2p_allreduce(x, *ptrs, 0)
        assert tuple(y_ar.shape) == (M, hidden) and y_ar.dtype == torch.bfloat16 and y_ar is not x
        y_rs = torch.ops.fish_scales_ops_comm.p2p_allreduce(x, *ptrs, 1)
        assert tuple(y_rs.shape) == (M // 2, hidden) and y_rs.dtype == torch.bfloat16

        out_ar = torch.empty((M, hidden), dtype=torch.bfloat16, device="cuda")
        r_out = torch.ops.fish_scales_ops_comm.p2p_allreduce_out(x, *ptrs, 0, out_ar)
        assert r_out is None

        y_n, r_n = torch.ops.fish_scales_ops_comm.p2p_allreduce_rmsnorm(x, res, nw, 1e-6, 0.0, *ptrs, 0)
        assert tuple(y_n.shape) == (M, hidden) and tuple(r_n.shape) == (M, hidden)
        y_n2, r_n2 = torch.ops.fish_scales_ops_comm.p2p_allreduce_rmsnorm(x, res, nw, 1e-6, 0.0, *ptrs, 1)
        assert tuple(y_n2.shape) == (M // 2, hidden) and tuple(r_n2.shape) == (M // 2, hidden)

        y_mc = torch.ops.fish_scales_ops_comm.moe_combine_p2p(dn, sof, tw, None, None, False, *ptrs, 0)
        assert tuple(y_mc.shape) == (M, hidden) and y_mc.dtype == torch.bfloat16
        y_mc_rs = torch.ops.fish_scales_ops_comm.moe_combine_p2p(dn, sof, tw, None, None, False, *ptrs, 1)
        assert tuple(y_mc_rs.shape) == (M // 2, hidden)

        out_mc = torch.empty((M, hidden), dtype=torch.bfloat16, device="cuda")
        assert torch.ops.fish_scales_ops_comm.moe_combine_p2p_out(
            dn, sof, tw, None, None, False, *ptrs, 0, out_mc
        ) is None

        y_mcn, r_mcn = torch.ops.fish_scales_ops_comm.moe_combine_p2p_rmsnorm(
            dn, sof, tw, None, None, False, res, nw, 1e-6, 0.0, *ptrs, 0
        )
        assert tuple(y_mcn.shape) == (M, hidden) and tuple(r_mcn.shape) == (M, hidden)

        # --- fish_scales_ops_gdn (4 ops + public wrappers) ---
        mq = torch.empty((B, qkv_dim), dtype=torch.bfloat16, device="cuda")
        mqz = torch.empty((B, qkv_dim + HV * V), dtype=torch.bfloat16, device="cuda")
        ba = torch.empty((B, 2 * HV), dtype=torch.bfloat16, device="cuda")
        a = torch.empty((B, HV), dtype=torch.bfloat16, device="cuda")
        b = torch.empty((B, HV), dtype=torch.bfloat16, device="cuda")
        A_log = torch.empty((HV,), dtype=torch.float32, device="cuda")
        dt_bias = torch.empty((HV,), dtype=torch.bfloat16, device="cuda")
        ssm = torch.empty((SLOTS, HV, V, K), dtype=torch.float32, device="cuda")
        idx = torch.empty((B,), dtype=torch.int32, device="cuda")
        conv_state = torch.empty((SLOTS, qkv_dim, 3), dtype=torch.bfloat16, device="cuda")
        conv_w = torch.empty((qkv_dim, 4), dtype=torch.bfloat16, device="cuda")
        norm_w = torch.empty((V,), dtype=torch.bfloat16, device="cuda")

        y_gd = fso_gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, 0.1)
        assert tuple(y_gd.shape) == (B, HV, V) and y_gd.dtype == torch.bfloat16

        out_gd = torch.empty((B, HV, V), dtype=torch.bfloat16, device="cuda")
        y_gd_out = fso_gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, 0.1, out=out_gd)
        assert y_gd_out is out_gd

        y_c1 = fso_gdn.conv1d_update(mqz, conv_state, conv_w, idx, qkv_dim=qkv_dim)
        assert tuple(y_c1.shape) == (B, qkv_dim) and y_c1.dtype == torch.bfloat16
        y_c1_auto = fso_gdn.conv1d_update(mq, conv_state, conv_w, idx)
        assert tuple(y_c1_auto.shape) == (B, qkv_dim)

        out_c1 = torch.empty((B, qkv_dim), dtype=torch.bfloat16, device="cuda")
        y_c1_out = fso_gdn.conv1d_update(mqz, conv_state, conv_w, idx, qkv_dim=qkv_dim, out=out_c1)
        assert y_c1_out is out_c1

        y_step = fso_gdn.decode_step(
            mqz, ba, conv_state, conv_w, A_log, dt_bias, ssm, idx, 0.1, norm_weight=norm_w
        )
        assert tuple(y_step.shape) == (B, HV * V) and y_step.dtype == torch.bfloat16

        out_step = torch.empty((B, HV, V), dtype=torch.bfloat16, device="cuda")
        y_step_out = fso_gdn.decode_step(
            mqz, ba, conv_state, conv_w, A_log, dt_bias, ssm, idx, 0.1, norm_weight=norm_w, out=out_step
        )
        assert tuple(y_step_out.shape) == (B, HV * V)

        # --- fish_scales_ops_moe (1 op) ---
        E, S, inter = 8, 2, 128
        w13 = torch.empty((E + S, 2 * inter, hidden), dtype=torch.float8_e4m3fn, device="cuda")
        sw13 = torch.empty((E + S, 2 * inter, hidden // 32), dtype=torch.int32, device="cuda")
        w2 = torch.empty((E + S, hidden, inter), dtype=torch.float8_e4m3fn, device="cuda")
        sw2 = torch.empty((E + S, hidden, inter // 32), dtype=torch.int32, device="cuda")
        tids = torch.empty((M, topk), dtype=torch.int32, device="cuda")
        y_ms = torch.ops.fish_scales_ops_moe.moe_layer_shared(
            x, w13, sw13, w2, sw2, tids, tw,
            None, None, None, None, None, None, None, None,
            "mxfp8", "mxfp8", E, S, True,
        )
        assert tuple(y_ms.shape) == (M, hidden) and y_ms.dtype == torch.bfloat16 and y_ms is not x


def test_schema_check_mode_and_fullgraph_torch_compile_all_11_new_ops() -> None:
    """Run in an isolated subprocess so temporary CPU test impls never pollute the main process."""
    script = r"""
import torch
from torch._subclasses.schema_check_mode import SchemaCheckMode
import fish_scales_ops.comm  # noqa: F401
import fish_scales_ops.gdn as fso_gdn
import fish_scales_ops.moe_shared  # noqa: F401
from fish_scales_ops._ops.comm.base import (
    _p2p_allreduce_meta,
    _p2p_allreduce_rmsnorm_meta,
    _moe_combine_p2p_meta,
    _moe_combine_p2p_rmsnorm_meta,
)
from fish_scales_ops._ops.gdn import _decode_fake, _conv1d_update_fake
from fish_scales_ops._ops.moe.shared import _moe_layer_shared_fake

# Register faithful CPU test impls that perform the exact mutations & fresh allocations of CUDA impls.
lib_comm = torch.library.Library("fish_scales_ops_comm", "IMPL", "CPU")
lib_comm.impl("p2p_allreduce", lambda *a: _p2p_allreduce_meta(*a).zero_())
def _p2p_ar_out_cpu(*a):
    a[-1].zero_()
lib_comm.impl("p2p_allreduce_out", _p2p_ar_out_cpu)
def _p2p_ar_rms_cpu(*a):
    y, r = _p2p_allreduce_rmsnorm_meta(*a)
    return y.zero_(), r.zero_()
lib_comm.impl("p2p_allreduce_rmsnorm", _p2p_ar_rms_cpu)
lib_comm.impl("moe_combine_p2p", lambda *a: _moe_combine_p2p_meta(*a).zero_())
def _mc_p2p_out_cpu(*a):
    a[-1].zero_()
lib_comm.impl("moe_combine_p2p_out", _mc_p2p_out_cpu)
def _mc_p2p_rms_cpu(*a):
    y, r = _moe_combine_p2p_rmsnorm_meta(*a)
    return y.zero_(), r.zero_()
lib_comm.impl("moe_combine_p2p_rmsnorm", _mc_p2p_rms_cpu)

lib_gdn = torch.library.Library("fish_scales_ops_gdn", "IMPL", "CPU")
def _gdn_dec_cpu(*a):
    a[5].add_(1.0)  # mutates ssm_states (s!)
    return _decode_fake(*a).zero_()
def _gdn_dec_out_cpu(*a):
    a[5].add_(1.0)  # mutates ssm_states (s!)
    a[-1].zero_()   # mutates out (a!)
def _gdn_conv_cpu(*a):
    a[1].add_(1.0)  # mutates conv_state (s!)
    return _conv1d_update_fake(*a).zero_()
def _gdn_conv_out_cpu(*a):
    a[1].add_(1.0)  # mutates conv_state (s!)
    a[-1].zero_()   # mutates out (a!)
lib_gdn.impl("gdn_decode", _gdn_dec_cpu)
lib_gdn.impl("gdn_decode_out", _gdn_dec_out_cpu)
lib_gdn.impl("gdn_conv1d_update", _gdn_conv_cpu)
lib_gdn.impl("gdn_conv1d_update_out", _gdn_conv_out_cpu)

lib_moe = torch.library.Library("fish_scales_ops_moe", "IMPL", "CPU")
lib_moe.impl("moe_layer_shared", lambda *a: _moe_layer_shared_fake(*a).zero_())

# Negative control: verify SchemaCheckMode DOES catch an aliasing violation on a bad op.
bad_lib = torch.library.Library("fso_neg_test", "DEF")
bad_lib.define("bad_alias(Tensor x, Tensor(o!)? out=None) -> Tensor")
bad_lib.impl("bad_alias", lambda x, out=None: out if out is not None else x.clone(), "CPU")
neg_caught = False
try:
    with SchemaCheckMode():
        torch.ops.fso_neg_test.bad_alias(torch.zeros(4), torch.zeros(4))
except RuntimeError as exc:
    assert "alias" in str(exc).lower(), f"Unexpected SchemaCheckMode error: {exc}"
    neg_caught = True
assert neg_caught, "Negative control failed: SchemaCheckMode did not catch aliasing bug!"

# Prepare concrete CPU tensors.
M, hidden, topk = 8, 128, 2
B, HV, V, K, SLOTS = 4, 8, 128, 128, 16
qkv_dim = 2 * 4 * K + HV * V
ptrs = (0, 0, 0, 0, 0, hidden, 64, 7, 16, 8, 0)

x = torch.zeros((M, hidden), dtype=torch.bfloat16)
res = torch.zeros((M, hidden), dtype=torch.bfloat16)
nw = torch.ones((hidden,), dtype=torch.bfloat16)
dn = torch.zeros((1, M * topk, hidden), dtype=torch.bfloat16)
sof = torch.zeros((M * topk,), dtype=torch.int32)
tw = torch.ones((M, topk), dtype=torch.float32)
out_ar = torch.zeros((M, hidden), dtype=torch.bfloat16)
out_mc = torch.zeros((M, hidden), dtype=torch.bfloat16)

mq = torch.zeros((B, qkv_dim), dtype=torch.bfloat16)
mqz = torch.zeros((B, qkv_dim + HV * V), dtype=torch.bfloat16)
ba = torch.zeros((B, 2 * HV), dtype=torch.bfloat16)
a = torch.zeros((B, HV), dtype=torch.bfloat16)
b = torch.zeros((B, HV), dtype=torch.bfloat16)
A_log = torch.zeros((HV,), dtype=torch.float32)
dt_bias = torch.zeros((HV,), dtype=torch.bfloat16)
ssm = torch.zeros((SLOTS, HV, V, K), dtype=torch.float32)
idx = torch.zeros((B,), dtype=torch.int32)
conv_state = torch.zeros((SLOTS, qkv_dim, 3), dtype=torch.bfloat16)
conv_w = torch.zeros((qkv_dim, 4), dtype=torch.bfloat16)
gdn_nw = torch.ones((V,), dtype=torch.bfloat16)
out_gd = torch.zeros((B, HV, V), dtype=torch.bfloat16)
out_c1 = torch.zeros((B, qkv_dim), dtype=torch.bfloat16)

E, S, inter = 4, 2, 128
w13 = torch.zeros((E + S, 2 * inter, hidden), dtype=torch.uint8)
sw13 = torch.zeros((E + S, 2 * inter, hidden // 32), dtype=torch.int32)
w2 = torch.zeros((E + S, hidden, inter), dtype=torch.uint8)
sw2 = torch.zeros((E + S, hidden, inter // 32), dtype=torch.int32)
tids = torch.zeros((M, topk), dtype=torch.int32)

# 1. SchemaCheckMode across ALL 11 ops + public fso.gdn.* (with AND without out!)
with SchemaCheckMode():
    torch.ops.fish_scales_ops_comm.p2p_allreduce(x, *ptrs, 0)
    torch.ops.fish_scales_ops_comm.p2p_allreduce_out(x, *ptrs, 0, out_ar)
    torch.ops.fish_scales_ops_comm.p2p_allreduce_rmsnorm(x, res, nw, 1e-6, 0.0, *ptrs, 0)
    torch.ops.fish_scales_ops_comm.moe_combine_p2p(dn, sof, tw, None, None, False, *ptrs, 0)
    torch.ops.fish_scales_ops_comm.moe_combine_p2p_out(dn, sof, tw, None, None, False, *ptrs, 0, out_mc)
    torch.ops.fish_scales_ops_comm.moe_combine_p2p_rmsnorm(dn, sof, tw, None, None, False, res, nw, 1e-6, 0.0, *ptrs, 0)

    y1 = fso_gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, 0.1)
    assert y1.shape == (B, HV, V)
    y2 = fso_gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, 0.1, out=out_gd)
    assert y2 is out_gd
    c1 = fso_gdn.conv1d_update(mqz, conv_state, conv_w, idx, qkv_dim=qkv_dim)
    assert c1.shape == (B, qkv_dim)
    c2 = fso_gdn.conv1d_update(mqz, conv_state, conv_w, idx, qkv_dim=qkv_dim, out=out_c1)
    assert c2 is out_c1
    st1 = fso_gdn.decode_step(mqz, ba, conv_state, conv_w, A_log, dt_bias, ssm, idx, 0.1, norm_weight=gdn_nw)
    assert st1.shape == (B, HV * V)
    st2 = fso_gdn.decode_step(mqz, ba, conv_state, conv_w, A_log, dt_bias, ssm, idx, 0.1, norm_weight=gdn_nw, out=out_gd)
    assert st2.shape == (B, HV * V)

    y_ms = torch.ops.fish_scales_ops_moe.moe_layer_shared(
        x, w13, sw13, w2, sw2, tids, tw,
        None, None, None, None, None, None, None, None,
        "mxfp8", "mxfp8", E, S, True,
    )
    assert y_ms.shape == (M, hidden)

print("SCHEMA_CHECK_MODE_ALL_11_OK")

# 2. torch.compile(fullgraph=True) traceability (eager & aot_eager functionalization!)
for backend in ("eager", "aot_eager"):
    @torch.compile(fullgraph=True, backend=backend)
    def run_all_ops(
        x, res, nw, dn, sof, tw, out_ar, out_mc,
        mq, mqz, ba, a, b, A_log, dt_bias, ssm, idx, conv_state, conv_w, gdn_nw, out_gd, out_c1,
        w13, sw13, w2, sw2, tids,
    ):
        a1 = torch.ops.fish_scales_ops_comm.p2p_allreduce(x, *ptrs, 0)
        torch.ops.fish_scales_ops_comm.p2p_allreduce_out(x, *ptrs, 0, out_ar)
        a2, a3 = torch.ops.fish_scales_ops_comm.p2p_allreduce_rmsnorm(x, res, nw, 1e-6, 0.0, *ptrs, 0)
        m1 = torch.ops.fish_scales_ops_comm.moe_combine_p2p(dn, sof, tw, None, None, False, *ptrs, 0)
        torch.ops.fish_scales_ops_comm.moe_combine_p2p_out(dn, sof, tw, None, None, False, *ptrs, 0, out_mc)
        m2, m3 = torch.ops.fish_scales_ops_comm.moe_combine_p2p_rmsnorm(
            dn, sof, tw, None, None, False, res, nw, 1e-6, 0.0, *ptrs, 0
        )
        g1 = fso_gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, 0.1)
        g2 = fso_gdn.decode(mq, a, b, A_log, dt_bias, ssm, idx, 0.1, out=out_gd)
        k1 = fso_gdn.conv1d_update(mqz, conv_state, conv_w, idx, qkv_dim=qkv_dim)
        k2 = fso_gdn.conv1d_update(mqz, conv_state, conv_w, idx, qkv_dim=qkv_dim, out=out_c1)
        s1 = fso_gdn.decode_step(mqz, ba, conv_state, conv_w, A_log, dt_bias, ssm, idx, 0.1, norm_weight=gdn_nw)
        s2 = fso_gdn.decode_step(
            mqz, ba, conv_state, conv_w, A_log, dt_bias, ssm, idx, 0.1, norm_weight=gdn_nw, out=out_gd
        )
        ms = torch.ops.fish_scales_ops_moe.moe_layer_shared(
            x, w13, sw13, w2, sw2, tids, tw,
            None, None, None, None, None, None, None, None,
            "mxfp8", "mxfp8", E, S, True,
        )
        return a1, a2, a3, m1, m2, m3, g1, g2, k1, k2, s1, s2, ms

    outs = run_all_ops(
        x, res, nw, dn, sof, tw, out_ar, out_mc,
        mq, mqz, ba, a, b, A_log, dt_bias, ssm, idx, conv_state, conv_w, gdn_nw, out_gd, out_c1,
        w13, sw13, w2, sw2, tids,
    )
    assert len(outs) == 13
    print(f"TORCH_COMPILE_FULLGRAPH_{backend.upper()}_OK")
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(_REPO_ROOT / "python")
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "SCHEMA_CHECK_MODE_ALL_11_OK" in res.stdout
    assert "TORCH_COMPILE_FULLGRAPH_EAGER_OK" in res.stdout
    assert "TORCH_COMPILE_FULLGRAPH_AOT_EAGER_OK" in res.stdout
