#!/usr/bin/env python3
"""Generate or verify frozen 0.3.0 contract snapshots under contracts/0.3.0/.

Usage:
    # Against 0.3.0 (CPU-only snapshots):
    PYTHONPATH=~/fso-030-kit/python python3 tools/snapshot_contract.py --write contracts/0.3.0

    # Against 0.3.0 on RTX 5090 (also records arch_matrix_sm120.json):
    PYTHONPATH=~/fso-030-kit/python python3 tools/snapshot_contract.py --write contracts/0.3.0 --probe-gpu

    # Verify fish-scales-ops (V2) against frozen 0.3.0 snapshots (CPU-only gate):
    PYTHONPATH=python python3 tools/snapshot_contract.py --check contracts/0.3.0
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import pathlib
import sys
import warnings
from typing import Any


BUILD_INFO_KEYS = [
    "version",
    "commit",
    "dirty",
    "built_at",
    "torch",
    "cuda_toolkit",
    "nvcc",
    "gcc",
    "python",
    "arch_list",
    "cutlass_commit",
    "nvrtc",
    "image",
    "glibc_required",
]

SM120_ENV_VARS = [
    {"name": "FSO_BATCH_INVARIANT", "category": "semantic", "read": "once", "sm120_030": "warn_once_noop"},
    {"name": "FSO_MOE_FUSED_COMBINE", "category": "semantic", "read": "once", "sm120_030": "allow_atomic_combine"},
    {"name": "FSO_FC1_FUSED", "category": "semantic", "read": "once", "sm120_030": "fc1_swiglu_and_w13_layout"},
    {"name": "FSO_MOE_BLOCK_OVERLAP", "category": "semantic", "read": "once", "sm120_030": "shared_side_stream"},
    {"name": "FSO_DISABLE_PDL", "category": "semantic", "read": "once", "sm120_030": "drop_pdl_launch_attr"},
    {"name": "FSO_MOE_COMPACT", "category": "ab_compat", "read": "once", "sm120_030": "compact_vs_masked_slab"},
    {"name": "FSO_DISABLE_STREAMK", "category": "ab_compat", "read": "once", "sm120_030": "no_k_split"},
    {"name": "FSO_SMALLM_ROUTE", "category": "ab_compat", "read": "once", "sm120_030": "smallm_rules_0_1"},
    {"name": "FSO_FORCE_TILE", "category": "debug", "read": "once", "sm120_030": "force_tile"},
    {"name": "FSO_FORCE_TILE_K", "category": "debug", "read": "once", "sm120_030": "force_tile_k_filter"},
    {"name": "FSO_FORCE_KSPLIT", "category": "debug", "read": "once", "sm120_030": "force_ksplit"},
    {"name": "FSO_FORCE_MIN_BLOCKS", "category": "debug", "read": "once", "sm120_030": "force_min_blocks"},
    {"name": "FSO_FORCE_SMALLM", "category": "debug", "read": "once", "sm120_030": "force_smallm"},
    {"name": "FSO_FORCE_SCHED_GROUP", "category": "debug", "read": "once", "sm120_030": "force_sched_group"},
    {"name": "FSO_DISABLE_OVERRIDES", "category": "debug", "read": "once", "sm120_030": "disable_shape_overrides"},
    {"name": "FSO_ROUTING_COMPACT_PATH", "category": "ab_compat", "read": "once", "sm120_030": "small_cta_cluster"},
    {"name": "FSO_ROUTING_COMPACT_THREADS", "category": "debug", "read": "once", "sm120_030": "cta_threads"},
    {"name": "FSO_MOE_ROUTING_MULTI", "category": "ab_compat", "read": "once", "sm120_030": "multi_cta_routing"},
    {"name": "FSO_MOE_SCATTER_WARP", "category": "debug", "read": "every_call", "sm120_030": "scatter_warp_selection"},
    {"name": "FSO_MOE_DECODE_GATE", "category": "debug", "read": "once", "sm120_030": "decode_tile_gate"},
    {"name": "FSO_MOE_GROUP_ORDER", "category": "debug", "read": "once", "sm120_030": "group_order"},
    {"name": "FSO_MOE_GROUP_BLOCK", "category": "debug", "read": "once", "sm120_030": "group_block"},
    {"name": "FSO_GATHER_QUANT_ONCE", "category": "debug", "read": "once", "sm120_030": "token_vs_pair_gather"},
    {"name": "FSO_GATHER_QUANT_TOPK_STATIC", "category": "debug", "read": "once", "sm120_030": "topk8_static_specialization"},
    {"name": "FSO_LOG", "category": "debug", "read": "every_call", "sm120_030": "stderr_diagnostics"},
]


def _normalize_sig(obj: Any) -> dict[str, Any]:
    """Serialize inspect.signature deterministically (names, kinds, defaults, order)."""
    sig = inspect.signature(obj)
    params = []
    for p in sig.parameters.values():
        entry: dict[str, Any] = {
            "name": p.name,
            "kind": p.kind.name,
            "has_default": p.default is not inspect.Parameter.empty,
        }
        if p.default is not inspect.Parameter.empty:
            entry["default_repr"] = repr(p.default)
        params.append(entry)
    return {"params": params}


def collect_cpu_contract() -> dict[str, Any]:
    import torch
    import fish_scales_ops as fso

    namespaces = {
        "top": list(fso.__all__),
        "dense": list(fso.dense.__all__),
        "moe": list(fso.moe.__all__),
        "attention": list(fso.attention.__all__),
        "compat": list(fso.compat.__all__),
        "gemm_all": list(fso.gemm.__all__),
        "gemm_dir": sorted(n for n in dir(fso.gemm) if not n.startswith("_") and n not in ("fp8", "mxfp8", "bf16")),
    }

    signatures: dict[str, Any] = {}
    signatures["fish_scales_ops.build_info"] = _normalize_sig(fso.build_info)
    for mod_name in ("dense", "moe", "attention", "compat"):
        mod = getattr(fso, mod_name)
        for name in mod.__all__:
            obj = getattr(mod, name)
            key = f"fish_scales_ops.{mod_name}.{name}"
            if inspect.isclass(obj):
                signatures[key] = _normalize_sig(obj)
                for mname, member in sorted(inspect.getmembers(obj, predicate=inspect.isfunction)):
                    if not mname.startswith("_"):
                        signatures[f"{key}.{mname}"] = _normalize_sig(member)
            elif callable(obj):
                signatures[key] = _normalize_sig(obj)

    # All registered torch.ops.fish_scales_ops.* schemas
    op_names = sorted(n for n in torch._C._dispatch_get_all_op_names() if n.startswith("fish_scales_ops::"))
    op_schemas: list[str] = []
    for full in op_names:
        short = full.split("::", 1)[1]
        if "." in short:
            base, overload = short.split(".", 1)
            pkt = getattr(torch.ops.fish_scales_ops, base)
            op_overload = getattr(pkt, overload)
        else:
            op_overload = getattr(torch.ops.fish_scales_ops, short).default
        op_schemas.append(str(op_overload._schema))

    with_meta = sorted(n for n in op_names if torch._C._dispatch_has_kernel_for_dispatch_key(n, "Meta"))
    try:
        from torch._library import simple_registry
        with_fake = sorted(n for n in op_names if simple_registry.singleton.find(n).fake_impl.kernel is not None)
    except Exception:
        with_fake = list(with_meta)

    return {
        "public_names": namespaces,
        "signatures": signatures,
        "op_schemas": op_schemas,
        "fake_registrations": {
            "total_ops": len(op_names),
            "with_meta": with_meta,
            "with_fake": with_fake,
        },
        "env_vars": SM120_ENV_VARS,
        "build_info_keys": BUILD_INFO_KEYS,
    }


def probe_arch_matrix() -> tuple[str, dict[str, Any]]:
    """Probe supported vs refused calls on the current CUDA architecture (sm_100/103 or sm_120/121)."""
    import torch
    import fish_scales_ops as fso

    assert torch.cuda.is_available(), "CUDA required for --probe-gpu"
    cap = torch.cuda.get_device_capability(0)
    major = int(cap[0])
    arch_tag = "sm100" if major == 10 else f"sm{major}0"
    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "sm": list(cap),
        "probes": {},
    }

    def run_probe(name: str, fn, *, record_value: bool = False):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = fn()
            entry: dict[str, Any] = {
                "status": "ok",
                "return_type": type(out).__name__,
            }
            if record_value:
                entry["value"] = out
            results["probes"][name] = entry
        except Exception as e:
            results["probes"][name] = {
                "status": "error",
                "exc_type": type(e).__name__,
                "message": str(e)[:240],
            }

    dev = "cuda"
    x = torch.randn(16, 128, dtype=torch.bfloat16, device=dev)
    w = torch.randn(128, 128, dtype=torch.bfloat16, device=dev)
    bias = torch.randn(128, dtype=torch.bfloat16, device=dev)
    res = torch.randn(16, 128, dtype=torch.bfloat16, device=dev)
    w13 = torch.randn(4, 256, 128, dtype=torch.bfloat16, device=dev)
    w2 = torch.randn(4, 128, 128, dtype=torch.bfloat16, device=dev)
    topk_ids = torch.zeros(16, 2, dtype=torch.int32, device=dev)
    topk_w = torch.full((16, 2), 0.5, dtype=torch.float32, device=dev)

    # High-level dense
    run_probe("dense.supported(mxfp8)", lambda: fso.dense.supported("mxfp8"), record_value=True)
    run_probe("dense.supported(bsfp8)", lambda: fso.dense.supported("bsfp8"), record_value=True)
    run_probe("dense.supported(mxfp4)", lambda: fso.dense.supported("mxfp4"), record_value=True)
    run_probe("dense.prepare_weight(mxfp8)", lambda: fso.dense.prepare_weight(w, format="mxfp8"))
    run_probe("dense.prepare_weight(bsfp8)", lambda: fso.dense.prepare_weight(w, format="bsfp8"))
    run_probe("dense.prepare_weight(mxfp4)", lambda: fso.dense.prepare_weight(w, format="mxfp4"))
    dw = fso.dense.prepare_weight(w, format="mxfp8")
    run_probe(
        "dense.prepare_weight(mxfp8).meta",
        lambda: {
            "kind": dw.kind,
            "arch": dw.arch,
            "scale_shape": list(dw.scale.shape),
            "scale_dtype": str(dw.scale.dtype),
            "scale_stride": list(dw.scale.stride()),
        },
        record_value=True,
    )
    run_probe("dense.linear(bf16)", lambda: fso.dense.linear(x, dw))
    run_probe(
        "dense.linear(bf16,bias+res+gelu_erf)",
        lambda: fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf"),
    )
    run_probe("dense.linear_quantized(bf16)", lambda: fso.dense.linear_quantized(x, dw))
    run_probe(
        "dense.linear_quantized(bf16,bias+gelu_erf)",
        lambda: fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf"),
    )
    run_probe("dense.quantize_activation", lambda: fso.dense.quantize_activation(x))
    xq_c, sx_c = fso.dense.quantize_activation(x)
    run_probe(
        "dense.quantize_activation.meta",
        lambda: {
            "xq_shape": list(xq_c.shape),
            "sx_shape": list(sx_c.shape),
            "sx_dtype": str(sx_c.dtype),
            "sx_stride": list(sx_c.stride()),
        },
        record_value=True,
    )
    run_probe("dense.linear(prequant)", lambda: fso.dense.linear(xq_c, dw, x_scale=sx_c))

    # High-level moe
    run_probe("moe.supported(mxfp8)", lambda: fso.moe.supported("mxfp8"), record_value=True)
    run_probe("moe.supported(bsfp8)", lambda: fso.moe.supported("bsfp8"), record_value=True)
    run_probe("moe.prepare_experts(mxfp8)", lambda: fso.moe.prepare_experts(w13, w2, format="mxfp8"))
    run_probe("moe.prepare_experts(bsfp8_bf16)", lambda: fso.moe.prepare_experts(w13, w2, format="bsfp8"))
    exp = fso.moe.prepare_experts(w13, w2, format="mxfp8")
    run_probe("moe.layer(mxfp8)", lambda: fso.moe.layer(x, exp, topk_ids, topk_w))
    run_probe("moe.transient_bytes", lambda: fso.moe.transient_bytes(exp, 16, 2), record_value=True)

    # Compat dense / quant
    run_probe("compat.quantize_1x32_fp8", lambda: fso.compat.quantize_1x32_fp8(x))
    run_probe("compat.quantize_1x128_fp8", lambda: fso.compat.quantize_1x128_fp8(x))
    run_probe("compat.quantize_1x128_fp8_packed", lambda: fso.compat.quantize_1x128_fp8_packed(x))
    run_probe("compat.quantize_128x128_fp8", lambda: fso.compat.quantize_128x128_fp8(w))
    run_probe(
        "compat.silu_chunk_mul_quantize_1x32_fp8",
        lambda: fso.compat.silu_chunk_mul_quantize_1x32_fp8(torch.randn(16, 256, dtype=torch.bfloat16, device=dev)),
    )
    run_probe("compat.linear_bf16", lambda: fso.compat.linear_bf16(x, w))
    w_fp8, sw_f32 = fso.compat.quantize_128x128_fp8(w, use_ue8m0=True)
    sw_i32 = fso.compat.repack_fp8_wgt_scales(sw_f32)
    run_probe("compat.repack_fp8_wgt_scales", lambda: fso.compat.repack_fp8_wgt_scales(sw_f32))
    x_fp8, sx_f32 = fso.compat.quantize_1x128_fp8(x, use_ue8m0=True)
    sx_i32 = fso.compat.repack_fp8_act_scales(sx_f32)
    run_probe("compat.repack_fp8_act_scales", lambda: fso.compat.repack_fp8_act_scales(sx_f32))
    run_probe("compat.linear_fp8(f32_scales)", lambda: fso.compat.linear_fp8(x_fp8, w_fp8, sx_f32, sw_f32))
    run_probe("compat.linear_fp8(i32_scales)", lambda: fso.compat.linear_fp8(x_fp8, w_fp8, sx_i32, sw_i32))
    run_probe("compat.linear_fp8(mixed_f32_i32)", lambda: fso.compat.linear_fp8(x_fp8, w_fp8, sx_f32, sw_i32))
    run_probe("compat.linear_fp8(mixed_i32_f32)", lambda: fso.compat.linear_fp8(x_fp8, w_fp8, sx_i32, sw_f32))
    w_bad_n = torch.randn(64, 128, dtype=torch.bfloat16, device=dev)
    w_bad_q, sw_bad_f32 = fso.compat.quantize_128x128_fp8(w_bad_n, use_ue8m0=True)
    run_probe("compat.linear_fp8(N_64)", lambda: fso.compat.linear_fp8(x_fp8, w_bad_q, sx_f32, sw_bad_f32))
    run_probe("compat.linear_qx", lambda: fso.compat.linear_qx(x, w_fp8, sw_f32))
    run_probe(
        "ops.linear_mxfp8_bf16x",
        lambda: torch.ops.fish_scales_ops.linear_mxfp8_bf16x(x, dw.weight, dw.scale),
    )

    # Arch-specific refusal / route probes
    run_probe("ops.jit_compiler_sm90", lambda: torch.ops.fish_scales_ops.jit_compiler_sm90())
    run_probe("compat.moe_layer_fp8_sm90", lambda: fso.compat.moe_layer_fp8_sm90(
        x, w13.to(torch.float8_e4m3fn), torch.ones(4, 2, 1, device=dev),
        w2.to(torch.float8_e4m3fn), torch.ones(4, 1, 1, device=dev), topk_ids, topk_w))
    run_probe("compat.linear_fp8_grouped_masked", lambda: fso.compat.linear_fp8_grouped_masked(
        torch.zeros(4, 16, 128, dtype=torch.float8_e4m3fn, device=dev),
        torch.zeros(4, 128, 128, dtype=torch.float8_e4m3fn, device=dev),
        torch.ones(4, 1, 16, device=dev), torch.ones(4, 1, 1, device=dev),
        torch.full((4,), 4, dtype=torch.int32, device=dev), 4))
    run_probe("ops.mxfp8_dense_route_sm120", lambda: torch.ops.fish_scales_ops.mxfp8_dense_route_sm120(16, 2048, 2048))
    run_probe("ops.mxfp8_dense_smallm_route_sm120", lambda: torch.ops.fish_scales_ops.mxfp8_dense_smallm_route_sm120(16, 2048, 2048, False))
    run_probe("ops.sm120_smallm_rules", lambda: torch.ops.fish_scales_ops.sm120_smallm_rules(16, 2048, 2048, 170))
    run_probe("ops.mxfp8_grouped_swiglu_available", lambda: torch.ops.fish_scales_ops.mxfp8_grouped_swiglu_available(256, 128), record_value=True)
    run_probe("ops.mxfp8_grouped_slot_possible(16)", lambda: torch.ops.fish_scales_ops.mxfp8_grouped_slot_possible(16, 1536, 2048, 128, 128, True, True, 1), record_value=True)
    run_probe("ops.mxfp8_grouped_problem_shapes_consumed(16)", lambda: torch.ops.fish_scales_ops.mxfp8_grouped_problem_shapes_consumed(16, 1536, 2048, 128, 128, True, True, 1), record_value=True)
    run_probe("ops.mxfp8_grouped_slot_possible(2048)", lambda: torch.ops.fish_scales_ops.mxfp8_grouped_slot_possible(2048, 1536, 2048, 128, 128, True, True, 128), record_value=True)
    run_probe("ops.mxfp8_grouped_problem_shapes_consumed(2048)", lambda: torch.ops.fish_scales_ops.mxfp8_grouped_problem_shapes_consumed(2048, 1536, 2048, 128, 128, True, True, 128), record_value=True)
    run_probe("compat.linear_mxfp8_grouped_masked_combine", lambda: fso.compat.linear_mxfp8_grouped_masked_combine(
        torch.zeros(4, 16, 128, dtype=torch.float8_e4m3fn, device=dev),
        torch.zeros(4, 128, 128, dtype=torch.float8_e4m3fn, device=dev),
        torch.zeros(4, 1, 16, dtype=torch.int32, device=dev),
        torch.zeros(4, 1, 128, dtype=torch.int32, device=dev),
        torch.full((4,), 4, dtype=torch.int32, device=dev),
        torch.zeros(64, dtype=torch.int32, device=dev),
        torch.ones(64, dtype=torch.float32, device=dev),
        torch.zeros(16, 128, dtype=torch.bfloat16, device=dev),
        4, 4,
    ))

    # Attention probes
    q = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16, device=dev)
    k = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16, device=dev)
    v = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16, device=dev)
    run_probe("attention.flash_attn_fwd", lambda: fso.attention.flash_attn_fwd(q, k, v, return_dispatch=True))
    run_probe("attention.mxfp8_fwd", lambda: fso.attention.mxfp8_fwd(None, None, None, None, None, None) if major != 12 else fso.attention.mxfp8_fwd(
        *fso.attention.pre_quantize_q(q),
        *fso.attention.pre_quantize_k(k),
        *fso.attention.pre_quantize_v(v),
    ))
    if major != 12:
        run_probe("attention.mxfp8_decode_paged_fwd", lambda: fso.attention.mxfp8_decode_paged_fwd(None, None, None, None, None, None, None, None))
        run_probe("attention.mxfp8_paged_prefill_fwd", lambda: fso.attention.mxfp8_paged_prefill_fwd(None, None, None, None, None, None, None, None, None, None))
        run_probe("attention.plan_decode_paged", lambda: fso.attention.plan_decode_paged(B=1, H_q=8, H_kv=1, D=128, max_blocks=4))
        run_probe("attention.plan_paged_prefill", lambda: fso.attention.plan_paged_prefill(qo_indptr_cpu=torch.tensor([0, 16], dtype=torch.int32), num_q_heads=8))
    return arch_tag, results


def probe_arch_matrix_sm90() -> dict[str, Any]:
    """Probe supported vs refused calls on H200 (sm_90)."""
    import torch
    import fish_scales_ops as fso

    assert torch.cuda.is_available(), "CUDA required for --probe-gpu"
    cap = torch.cuda.get_device_capability(0)
    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "sm": list(cap),
        "probes": {},
    }

    def run_probe(name: str, fn):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = fn()
            entry: dict[str, Any] = {
                "status": "ok",
                "return_type": type(out).__name__,
            }
            if isinstance(out, bool):
                entry["value"] = out
            results["probes"][name] = entry
        except Exception as e:
            results["probes"][name] = {
                "status": "error",
                "exc_type": type(e).__name__,
                "message": str(e)[:240],
            }

    dev = "cuda"
    M, N, K = 16, 256, 256
    E, topk, H, I = 4, 2, 256, 128
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    w = torch.randn(N, K, dtype=torch.bfloat16, device=dev)
    w_n320 = torch.randn(320, K, dtype=torch.bfloat16, device=dev)
    bias = torch.randn(N, dtype=torch.bfloat16, device=dev)
    res = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
    w13_bf16 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device=dev) * 0.05
    w2_bf16 = torch.randn(E, H, I, dtype=torch.bfloat16, device=dev) * 0.05
    topk_ids = torch.zeros(M, topk, dtype=torch.int32, device=dev)
    topk_w = torch.full((M, topk), 0.5, dtype=torch.float32, device=dev)

    # High-level dense
    run_probe("dense.supported(bsfp8)", lambda: fso.dense.supported("bsfp8"))
    run_probe("dense.supported(mxfp8)", lambda: fso.dense.supported("mxfp8"))
    run_probe("dense.supported(mxfp4)", lambda: fso.dense.supported("mxfp4"))
    run_probe("dense.prepare_weight(bsfp8_bf16)", lambda: fso.dense.prepare_weight(w, format="bsfp8"))
    run_probe("dense.prepare_weight(bsfp8_n320)", lambda: fso.dense.prepare_weight(w_n320, format="bsfp8"))
    run_probe("dense.prepare_weight(mxfp8)", lambda: fso.dense.prepare_weight(w, format="mxfp8"))
    run_probe("dense.prepare_weight(mxfp4)", lambda: fso.dense.prepare_weight(w, format="mxfp4"))
    dw = fso.dense.prepare_weight(w, format="bsfp8")
    run_probe("dense.prepare_weight(bsfp8_fp8)", lambda: fso.dense.prepare_weight(dw.weight, format="bsfp8", scale=dw.scale))
    run_probe("dense.linear(bf16)", lambda: fso.dense.linear(x, dw))
    run_probe("dense.linear(epilogue_bias_gelu_res)", lambda: fso.dense.linear(x, dw, bias=bias, residual=res, activation="gelu_erf"))
    run_probe("dense.quantize_activation", lambda: fso.dense.quantize_activation(x))
    xq_c, sx_c = fso.dense.quantize_activation(x)
    run_probe("dense.linear(prequant)", lambda: fso.dense.linear(xq_c, dw, x_scale=sx_c))
    run_probe("dense.linear_quantized(bf16)", lambda: fso.dense.linear_quantized(x, dw))
    run_probe("dense.activation_contract", lambda: fso.dense.activation_contract())
    run_probe("dense.describe", lambda: fso.dense.describe())

    # High-level moe
    run_probe("moe.supported(bsfp8)", lambda: fso.moe.supported("bsfp8"))
    run_probe("moe.supported(mxfp8)", lambda: fso.moe.supported("mxfp8"))
    run_probe("moe.prepare_experts(mxfp8)", lambda: fso.moe.prepare_experts(w13_bf16, w2_bf16, format="mxfp8"))
    run_probe("moe.prepare_experts(bsfp8_bf16)", lambda: fso.moe.prepare_experts(w13_bf16, w2_bf16, format="bsfp8"))
    w13_fp8, sw13 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13_bf16)
    w2_fp8, sw2 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2_bf16)
    run_probe("moe.prepare_experts(bsfp8)", lambda: fso.moe.prepare_experts(w13_fp8, w2_fp8, format="bsfp8", sw13=sw13, sw2=sw2))
    exp = fso.moe.prepare_experts(w13_fp8, w2_fp8, format="bsfp8", sw13=sw13, sw2=sw2)
    run_probe("moe.prepare_experts(bsfp8_zero_copy)", lambda: bool(exp.w13.data_ptr() == w13_fp8.data_ptr() and exp.w2.data_ptr() == w2_fp8.data_ptr()))
    run_probe("moe.layer(bsfp8)", lambda: fso.moe.layer(x, exp, topk_ids, topk_w))
    run_probe("moe.layer(bsfp8_bias)", lambda: fso.moe.layer(x, exp, topk_ids, topk_w, bias=x, bias_scale=torch.ones(M, device=dev)))
    run_probe("moe.transient_bytes", lambda: fso.moe.transient_bytes(exp, M, topk))
    run_probe("moe.describe", lambda: fso.moe.describe())

    # Compat dense / quant (supported & refused on sm_90)
    run_probe("compat.quantize_1x128_fp8", lambda: fso.compat.quantize_1x128_fp8(x))
    run_probe("compat.quantize_128x128_fp8", lambda: fso.compat.quantize_128x128_fp8(w))
    run_probe("ops.quantize_1x128_contract", lambda: torch.ops.fish_scales_ops.quantize_1x128_contract(x))
    run_probe("compat.quantize_1x128_fp8_packed", lambda: fso.compat.quantize_1x128_fp8_packed(x))
    run_probe("compat.repack_fp8_act_scales", lambda: fso.compat.repack_fp8_act_scales(torch.ones(M, K // 128, device=dev)))
    run_probe("compat.repack_fp8_wgt_scales", lambda: fso.compat.repack_fp8_wgt_scales(torch.ones(N // 128, K // 128, device=dev)))
    run_probe("compat.quantize_1x32_fp8", lambda: fso.compat.quantize_1x32_fp8(x))
    run_probe("compat.silu_chunk_mul_quantize_1x32_fp8", lambda: fso.compat.silu_chunk_mul_quantize_1x32_fp8(torch.randn(M, 256, dtype=torch.bfloat16, device=dev)))
    run_probe("compat.linear_mxfp8", lambda: fso.compat.linear_mxfp8(
        torch.zeros(M, K, dtype=torch.float8_e4m3fn, device=dev),
        torch.zeros(N, K, dtype=torch.float8_e4m3fn, device=dev),
        torch.zeros(M, K // 128, dtype=torch.int32, device=dev),
        torch.zeros(N, K // 128, dtype=torch.int32, device=dev),
    ))
    x_fp8, sx_f32 = fso.compat.quantize_1x128_fp8(x)
    w_fp8, sw_f32 = fso.compat.quantize_128x128_fp8(w)
    run_probe("compat.linear_fp8(f32_scales)", lambda: fso.compat.linear_fp8(x_fp8, w_fp8, sx_f32, sw_f32))
    run_probe("compat.linear_fp8(int32_scales)", lambda: fso.compat.linear_fp8(
        x_fp8, w_fp8,
        torch.ones(M, K // 128, dtype=torch.int32, device=dev),
        torch.ones(N, K // 128, dtype=torch.int32, device=dev),
    ))
    run_probe("compat.linear_qx", lambda: fso.compat.linear_qx(x, w_fp8, sw_f32))
    run_probe("compat.linear_bf16", lambda: fso.compat.linear_bf16(x, w))

    # Compat MoE (sm_90 sorted + masked + queries)
    run_probe("compat.quantize_moe_weights_1x128_fp8_sm90", lambda: fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13_bf16))
    run_probe("compat.moe_layer_fp8_sm90", lambda: fso.compat.moe_layer_fp8_sm90(x, w13_fp8, sw13, w2_fp8, sw2, topk_ids, topk_w))
    run_probe("compat.moe_layer_mxfp8_sm120", lambda: fso.compat.moe_layer_mxfp8_sm120(x, w13_fp8, sw13, w2_fp8, sw2, topk_ids, topk_w))
    run_probe("compat.moe_layer_transient_bytes_sm90", lambda: fso.compat.moe_layer_transient_bytes_sm90(M, E, topk, H, I))
    run_probe("compat.moe_swap_ab_block_n", lambda: fso.compat.moe_swap_ab_block_n(M, E, topk))
    run_probe("compat.moe_swap_ab_max_m", lambda: fso.compat.moe_swap_ab_max_m(E, topk))
    router_w = torch.randn(E, H, dtype=torch.bfloat16, device=dev)
    run_probe("compat.moe_router_topk", lambda: fso.compat.moe_router_topk(x, router_w, topk))
    run_probe("compat.moe_topk_from_logits", lambda: fso.compat.moe_topk_from_logits(torch.randn(M, E, dtype=torch.bfloat16, device=dev), topk))

    se64, fts64, _ = fso.compat.moe_build_sorted(topk_ids, E, 64)
    p_max64 = int(se64.shape[0])
    hq64, sh64 = fso.compat.quantize_1x128_sorted_gather_sm90(x, fts64, p_max64, topk)
    run_probe("compat.moe_build_sorted", lambda: fso.compat.moe_build_sorted(topk_ids, E, 64))
    run_probe("compat.quantize_1x128_sorted_gather_sm90", lambda: fso.compat.quantize_1x128_sorted_gather_sm90(x, fts64, p_max64, topk))
    run_probe("compat.linear_fp8_grouped_contiguous", lambda: fso.compat.linear_fp8_grouped_contiguous(hq64, w13_fp8, sh64, sw13, se64, 64, 8))
    run_probe("ops.linear_fp8_grouped_contiguous_2wg", lambda: torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_2wg(hq64, w13_fp8, sh64, sw13, se64, 64, 8))
    run_probe("ops.linear_fp8_grouped_contiguous_swiglu", lambda: torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_swiglu(hq64, w13_fp8, sh64, sw13, se64, 64, 8))
    gu64 = fso.compat.linear_fp8_grouped_contiguous(hq64, w13_fp8, sh64, sw13, se64, 64, 8)
    run_probe("compat.silu_chunk_mul_quantize_1x128_sorted_sm90", lambda: fso.compat.silu_chunk_mul_quantize_1x128_sorted_sm90(gu64, fts64))
    se16, fts16, _ = fso.compat.moe_build_sorted(topk_ids, E, 16)
    hq16, sh16 = fso.compat.quantize_1x128_sorted_gather_sm90(x, fts16, int(se16.shape[0]), topk)
    run_probe("compat.linear_fp8_grouped_contiguous_swapab", lambda: fso.compat.linear_fp8_grouped_contiguous_swapab(hq16, w13_fp8, sh16, sw13, se16, 16, 8))
    run_probe("ops.linear_fp8_grouped_contiguous_swapab_pair", lambda: torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_swapab_pair(hq16, w13_fp8, sh16, sw13, se16, 16, 8))
    run_probe("ops.linear_fp8_grouped_contiguous_swapab_swiglu", lambda: torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_swapab_swiglu(hq16, w13_fp8, sh16, sw13, se16, 16, 8))
    dq16, sd16 = torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_swapab_swiglu(hq16, w13_fp8, sh16, sw13, se16, 16, 8)
    dn16 = fso.compat.linear_fp8_grouped_contiguous_swapab(dq16, w2_fp8, sd16, sw2, se16, 16, 8)
    run_probe("compat.moe_combine_sorted", lambda: fso.compat.moe_combine_sorted(dn16, fts16, topk_w))

    # Masked sm_90 step ops
    masked_m, _, sof = fso.compat.moe_build_routing(topk_ids, E, 16)
    run_probe("compat.moe_build_routing", lambda: fso.compat.moe_build_routing(topk_ids, E, 16))
    run_probe("compat.quantize_1x128_grouped_gather_sm90", lambda: fso.compat.quantize_1x128_grouped_gather_sm90(x, sof, topk, E, 16))
    ag, sag = fso.compat.quantize_1x128_grouped_gather_sm90(x, sof, topk, E, 16)
    run_probe("compat.linear_fp8_grouped_masked", lambda: fso.compat.linear_fp8_grouped_masked(ag, w13_fp8, sag, sw13, masked_m, 8))
    gug = fso.compat.linear_fp8_grouped_masked(ag, w13_fp8, sag, sw13, masked_m, 8)
    run_probe("compat.silu_chunk_mul_quantize_1x128_grouped_sm90", lambda: fso.compat.silu_chunk_mul_quantize_1x128_grouped_sm90(gug, sof))
    dqg, sdg = fso.compat.silu_chunk_mul_quantize_1x128_grouped_sm90(gug, sof)
    dng = fso.compat.linear_fp8_grouped_masked(dqg, w2_fp8, sdg, sw2, masked_m, 8)
    run_probe("compat.moe_combine", lambda: fso.compat.moe_combine(dng, sof, topk_w))

    # Host query ops
    run_probe("ops.jit_compiler_sm90", lambda: torch.ops.fish_scales_ops.jit_compiler_sm90())
    run_probe("ops.mxfp8_dense_route_sm120", lambda: torch.ops.fish_scales_ops.mxfp8_dense_route_sm120(16, 2048, 2048))
    run_probe("ops.mxfp8_dense_smallm_route_sm120", lambda: torch.ops.fish_scales_ops.mxfp8_dense_smallm_route_sm120(16, 2048, 2048, False))
    run_probe("ops.sm120_smallm_rules", lambda: torch.ops.fish_scales_ops.sm120_smallm_rules(16, 2048, 2048, 132))
    run_probe("ops.mxfp8_grouped_swiglu_available", lambda: torch.ops.fish_scales_ops.mxfp8_grouped_swiglu_available(256, 128))
    run_probe("ops.mxfp8_grouped_slot_possible", lambda: torch.ops.fish_scales_ops.mxfp8_grouped_slot_possible(16, 256, 128, 4, 4))
    run_probe("ops.mxfp8_grouped_problem_shapes_consumed", lambda: torch.ops.fish_scales_ops.mxfp8_grouped_problem_shapes_consumed(16, 256, 128, 4, 4))

    # Attention probes on sm_90 (SDPA works, all 5 MXFP8 entries refuse naming flash_attn_fwd)
    q = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16, device=dev)
    k = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16, device=dev)
    v = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16, device=dev)
    run_probe("attention.flash_attn_fwd", lambda: fso.attention.flash_attn_fwd(q, k, v, return_dispatch=True))
    run_probe("attention.mxfp8_fwd", lambda: fso.attention.mxfp8_fwd(None, None, None, None, None, None))
    run_probe("attention.mxfp8_decode_paged_fwd", lambda: fso.attention.mxfp8_decode_paged_fwd(None, None, None, None, None, None, None, None))
    run_probe("attention.mxfp8_paged_prefill_fwd", lambda: fso.attention.mxfp8_paged_prefill_fwd(None, None, None, None, None, None, None, None, None, None))
    run_probe("attention.plan_decode_paged", lambda: fso.attention.plan_decode_paged(B=1, H_q=8, H_kv=1, D=128, max_blocks=4))
    run_probe("attention.plan_paged_prefill", lambda: fso.attention.plan_paged_prefill(qo_indptr_cpu=torch.tensor([0, 16], dtype=torch.int32), num_q_heads=8))
    return results


def write_snapshots(out_dir: pathlib.Path, probe_gpu: bool, arch_only: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not arch_only:
        data = collect_cpu_contract()
        (out_dir / "public_names.json").write_text(json.dumps(data["public_names"], indent=2) + "\n")
        (out_dir / "signatures.json").write_text(json.dumps(data["signatures"], indent=2, sort_keys=True) + "\n")
        (out_dir / "op_schemas.txt").write_text("\n".join(data["op_schemas"]) + "\n")
        (out_dir / "fake_registrations.json").write_text(json.dumps(data["fake_registrations"], indent=2) + "\n")
        (out_dir / "env_vars.json").write_text(json.dumps(data["env_vars"], indent=2) + "\n")
        (out_dir / "build_info_keys.json").write_text(json.dumps(data["build_info_keys"], indent=2) + "\n")
        print(f"Wrote CPU contract snapshots to {out_dir} ({len(data['op_schemas'])} ops, {len(data['signatures'])} signatures)")
    if probe_gpu:
        import torch
        major = torch.cuda.get_device_capability(0)[0]
        if major == 9:
            arch = probe_arch_matrix_sm90()
            out_path = out_dir / "arch_matrix_sm90.json"
        else:
            arch_tag, arch = probe_arch_matrix()
            out_path = out_dir / f"arch_matrix_{arch_tag}.json"
        out_path.write_text(json.dumps(arch, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {out_path.name} ({len(arch['probes'])} probes)")


def check_snapshots(ref_dir: pathlib.Path) -> int:
    cur = collect_cpu_contract()
    failures: list[str] = []

    ref_names = json.loads((ref_dir / "public_names.json").read_text())
    if cur["public_names"] != ref_names:
        for k in sorted(set(ref_names) | set(cur["public_names"])):
            if cur["public_names"].get(k) != ref_names.get(k):
                failures.append(f"public_names[{k}] mismatch:\n  want={ref_names.get(k)}\n  got ={cur['public_names'].get(k)}")

    ref_sigs = json.loads((ref_dir / "signatures.json").read_text())
    for k in sorted(set(ref_sigs) | set(cur["signatures"])):
        if cur["signatures"].get(k) != ref_sigs.get(k):
            failures.append(f"signature mismatch for {k}:\n  want={ref_sigs.get(k)}\n  got ={cur['signatures'].get(k)}")

    ref_schemas = (ref_dir / "op_schemas.txt").read_text().splitlines()
    if cur["op_schemas"] != ref_schemas:
        missing = sorted(set(ref_schemas) - set(cur["op_schemas"]))
        extra = sorted(set(cur["op_schemas"]) - set(ref_schemas))
        failures.append(f"op_schemas mismatch (want {len(ref_schemas)}, got {len(cur['op_schemas'])}):\n  missing={missing[:10]}\n  extra={extra[:10]}")

    ref_fakes = json.loads((ref_dir / "fake_registrations.json").read_text())
    if cur["fake_registrations"] != ref_fakes:
        failures.append(f"fake_registrations mismatch:\n  want={ref_fakes}\n  got ={cur['fake_registrations']}")

    if failures:
        print("CONTRACT CHECK FAILED:")
        for f in failures:
            print(" -", f)
        return 1
    print(f"CONTRACT CHECK PASS: {len(cur['op_schemas'])} op schemas, {len(cur['signatures'])} signatures, exact public_names & fake_registrations.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", type=pathlib.Path)
    g.add_argument("--check", type=pathlib.Path)
    ap.add_argument("--probe-gpu", action="store_true")
    ap.add_argument("--arch-only", action="store_true")
    args = ap.parse_args()
    if args.write:
        write_snapshots(args.write, args.probe_gpu, arch_only=args.arch_only)
        return 0
    return check_snapshots(args.check)


if __name__ == "__main__":
    sys.exit(main())
