#!/usr/bin/env python3
"""Pointwise Interleaved ABBA Cliff Confirmation & Candidate Bench Harness.

Runs strict interleaved **A-B-B-A** isolated-subprocess rounds (``030 -> V2 -> V2 -> 030``
per round) on every P0 & P1 cliff point across H200 (``sm90``), B300 (``sm100``), and
RTX 5090 (``sm120``), enforcing the Master Performance Contract
(``docs/perf/V2_POINTWISE_CONTRACT.md``):

  - Parent process NEVER imports ``torch`` or creates a CUDA context (B300
    ``Exclusive_Process`` safe).
  - Exact V1 workloads, shapes, seeds, and routing distributions.
  - Cold-L2 buffer rotation (``R * unit_bytes >= 3 * L2`` where VRAM allows,
    explicit ``l2_hot`` flag otherwise) + multi-call CUDA Graph with post-capture
    in-place mutation replay verification (plus Cold-L2 Eager mode for 5090
    decode eager cliffs).
  - Same-session ``copy_floor_gbps``, ``empty_graph_floor_us``, and optional
    same-session ``cuBLASLt`` / ``DeepGEMM`` ``ref_best_us`` for compute-bound
    GEMMs.
  - Strict acceptance roofline rules:
      * Memory-bound: ``mbu_copy_floor_pct >= 85%`` AND ``<= 100%`` (``> 100%``
        or ``l2_hot`` is physically invalid -> ``FAIL``).
      * Compute-bound: nominal datasheet ``mfu_boost_pct >= 75%`` OR
        ``ref_best_pct >= 95%`` (``mfu_live_pct`` + ``live_sm_mhz`` are strictly
        diagnostic telemetry, NEVER used for acceptance).
      * Launch-bound: ``us <= empty_graph_floor_us + 1.0``.
  - Strict pointwise verdict:
      * ``V2 <= 0.3.0`` -> ``PASS``
      * ``V2 > 0.3.0`` within ``+2%`` with overlapping 95% CI counts as ``TIE``
        ONLY IF ``acceptance_roofline_pct >= 90%``; otherwise ``FAIL``.

Usage:
    python3 bench/bench_abba_cliffs.py \\
        --arch sm120 --tasks all --rounds 3 \\
        --fso-030 ~/fso-030-kit/python \\
        --fso-v2  ~/fso-work/bench_author/python \\
        --output-dir runs/perf/baseline_sm120
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from typing import Any

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)
GEMM_DIR = os.path.join(BENCH_DIR, "gemm", "python")
if GEMM_DIR not in sys.path:
    sys.path.insert(0, GEMM_DIR)

from _bench_common import (  # noqa: E402
    clone_preserve_layout,
    collect_fso_build_info,
    compute_ci95,
    compute_cold_rotations,
    detect_flock_context,
    evaluate_pointwise_verdict,
    evaluate_roofline,
    full_cmdline,
    get_gpu_spec,
    measure_copy_floor_gbps,
    measure_empty_graph_launch_floor_us,
    resolve_provenance,
    time_cudagraph,
    verify_distinct_output_ptrs,
)


ARCH_TO_MACHINE = {"sm90": "h200", "sm100": "b300", "sm120": "5090"}


# ===========================================================================
# Complete P0 & P1 Cliff Task Catalog (pure Python, zero torch import)
# ===========================================================================
def build_task_catalog(arch: str) -> dict[str, list[dict[str, Any]]]:
    """Return ordered mapping ``task_id -> list[point_spec]`` for ``arch``."""
    tasks: dict[str, list[dict[str, Any]]] = {}

    if arch == "sm120":
        # 1. Issue #12 fso_q_2b (proj1 & fc1 linear_quantized + gelu_erf)
        tasks["sm120_q2b"] = [
            {"id": f"q2b_proj1_M{m}", "kind": "issue12_role", "role": "proj1", "arm": "fso_q_2b",
             "M": m, "N": 1280, "K": 1280, "bias": True, "residual": False, "activation": "gelu_erf"}
            for m in (78, 117, 182, 364, 533, 1079)
        ] + [
            {"id": f"q2b_fc1_M{m}", "kind": "issue12_role", "role": "fc1", "arm": "fso_q_2b",
             "M": m, "N": 5120, "K": 1280, "bias": True, "residual": False, "activation": "gelu_erf"}
            for m in (78, 533, 1079)
        ]

        # 2. Dense GEMM down (M=1/8/16/128/256/512) + small-M cliffs (wqkv, gdn_in_proj, shared_down)
        tasks["sm120_down"] = [
            {"id": f"down_mxfp8_M{m}", "kind": "dense_gemm", "tag": "down", "prec": "mxfp8", "M": m, "N": 2560, "K": 9728}
            for m in (1, 8, 16, 128, 256, 512)
        ] + [
            {"id": f"down_bsfp8_M{m}", "kind": "dense_gemm", "tag": "down", "prec": "bsfp8", "M": m, "N": 2560, "K": 9728}
            for m in (1, 128, 256, 512)
        ] + [
            {"id": f"wqkv_mxfp8_M{m}", "kind": "dense_gemm", "tag": "wqkv", "prec": "mxfp8", "M": m, "N": 6144, "K": 2560}
            for m in (1, 8)
        ] + [
            {"id": "gdn_in_mxfp8_M128", "kind": "dense_gemm", "tag": "gdn_in_proj", "prec": "mxfp8", "M": 128, "N": 12288, "K": 2048},
            {"id": "shared_down_mxfp8_M1", "kind": "dense_gemm", "tag": "shared_down", "prec": "mxfp8", "M": 1, "N": 2048, "K": 512},
            {"id": "shared_down_mxfp8_M8", "kind": "dense_gemm", "tag": "shared_down", "prec": "mxfp8", "M": 8, "N": 2048, "K": 512},
        ]

        # 3. MoE 30A3 (M=512/1024/2048) & 35A3 layer / grouped
        tasks["sm120_moe_30a3"] = [
            {"id": f"moe_30a3_layer_M{m}", "kind": "moe_layer", "model": "30a3", "routing": "uniform", "M": m}
            for m in (512, 1024, 2048)
        ] + [
            {"id": f"moe_35a3_layer_M{m}", "kind": "moe_layer", "model": "35a3", "routing": "uniform", "M": m}
            for m in (1024, 2048)
        ] + [
            {"id": f"moe_35a3_grouped_gu_M{m}", "kind": "moe_grouped", "model": "35a3", "M": m}
            for m in (512, 1024, 2048)
        ]

        # 4. Paged decode / extend64 & non-causal prefill attention
        tasks["sm120_paged_attn"] = [
            {"id": "paged_llama3_8b_dec_b8_kv1024", "kind": "attn_extend",
             "name": "Llama3-8B decode B=8 kv=1024", "H_q": 32, "H_kv": 8, "D": 128,
             "q_lens": [1] * 8, "kv_histories": [1024] * 8, "page_size": 32},
            {"id": "paged_llama3_8b_ext64_b4_kv1024", "kind": "attn_extend",
             "name": "Llama3-8B extend64 B=4 kv=1024", "H_q": 32, "H_kv": 8, "D": 128,
             "q_lens": [64] * 4, "kv_histories": [1024] * 4, "page_size": 32},
            {"id": "paged_qwen3_32b_dec_b8_kv4096", "kind": "attn_extend",
             "name": "Qwen3-32B decode B=8 kv=4096", "H_q": 32, "H_kv": 8, "D": 128,
             "q_lens": [1] * 8, "kv_histories": [4096] * 8, "page_size": 32},
            {"id": "paged_qwen2_72b_dec_b8_kv4096", "kind": "attn_extend",
             "name": "Qwen2-72B decode B=8 kv=4096", "H_q": 64, "H_kv": 8, "D": 128,
             "q_lens": [1] * 8, "kv_histories": [4096] * 8, "page_size": 32},
            {"id": "prefill_nc_llama3_8b_b1_s2048", "kind": "attn_prefill",
             "model": "Llama3-8B", "H_q": 32, "H_kv": 8, "D": 128, "B": 1, "S": 2048, "causal": False},
            {"id": "prefill_nc_qwen3_32b_b1_s2048", "kind": "attn_prefill",
             "model": "Qwen3-32B", "H_q": 64, "H_kv": 8, "D": 128, "B": 1, "S": 2048, "causal": False},
        ]

        # 5. Decode attention EAGER mode (plus Graph reference)
        tasks["sm120_decode_eager"] = [
            {"id": "decode_eager_qwen3_4b_b4_s1024", "kind": "attn_decode_eager",
             "model": "Qwen3-4B", "H_q": 32, "H_kv": 8, "D": 128, "B": 4, "S": 1024},
            {"id": "decode_eager_qwen3_4b_b1_s512", "kind": "attn_decode_eager",
             "model": "Qwen3-4B", "H_q": 32, "H_kv": 8, "D": 128, "B": 1, "S": 512},
            {"id": "decode_eager_qwen3_4b_b4_s4096", "kind": "attn_decode_eager",
             "model": "Qwen3-4B", "H_q": 32, "H_kv": 8, "D": 128, "B": 4, "S": 4096},
            {"id": "decode_eager_qwen3_32b_b4_s1024", "kind": "attn_decode_eager",
             "model": "Qwen3-32B", "H_q": 64, "H_kv": 8, "D": 128, "B": 4, "S": 1024},
            {"id": "decode_eager_qwen3_30a3_b4_s1024", "kind": "attn_decode_eager",
             "model": "Qwen3-30B-A3B", "H_q": 32, "H_kv": 4, "D": 128, "B": 4, "S": 1024},
            {"id": "decode_eager_d256_gqa4_b4_s1024", "kind": "attn_decode_eager",
             "model": "D=256-GQA4", "H_q": 16, "H_kv": 4, "D": 256, "B": 4, "S": 1024},
        ]

        # 6. LLM o_tp2 & qkv_tp2 M=1..4
        tasks["sm120_llm_tp2"] = [
            {"id": f"llm_o_tp2_{arm}_M{m}", "kind": "issue12_role", "role": "o_tp2", "arm": arm,
             "M": m, "N": 2048, "K": 2048, "bias": False, "residual": False, "activation": None}
            for m in (1, 2, 4) for arm in ("fso_today", "fso_epi")
        ] + [
            {"id": f"llm_qkv_tp2_fso_today_M{m}", "kind": "issue12_role", "role": "qkv_tp2", "arm": "fso_today",
             "M": m, "N": 2560, "K": 2048, "bias": False, "residual": False, "activation": None}
            for m in (1, 2)
        ]

        # 7. MLP Forward MXFP8 & BSFP8
        tasks["sm120_mlp"] = [
            {"id": f"mlp_mxfp8_M{m}", "kind": "mlp_fwd", "prec": "mxfp8", "M": m}
            for m in (2, 128, 160, 192, 256)
        ] + [
            {"id": f"mlp_bsfp8_M{m}", "kind": "mlp_fwd", "prec": "bsfp8", "M": m}
            for m in (160, 1024, 2048, 4096, 8192)
        ]

    elif arch == "sm100":
        # 1. shared_gate_up (M=128/256/2048/4096/8192) & shared_down
        tasks["sm100_shared_gate_up"] = [
            {"id": f"shared_gate_up_mxfp8_M{m}", "kind": "dense_gemm", "tag": "shared_gate_up", "prec": "mxfp8",
             "M": m, "N": 1024, "K": 2048}
            for m in (128, 256, 2048, 4096, 8192)
        ] + [
            {"id": f"shared_gate_up_bsfp8_M{m}", "kind": "dense_gemm", "tag": "shared_gate_up", "prec": "bsfp8",
             "M": m, "N": 1024, "K": 2048}
            for m in (2048, 4096, 8192)
        ] + [
            {"id": f"shared_down_mxfp8_M{m}", "kind": "dense_gemm", "tag": "shared_down", "prec": "mxfp8",
             "M": m, "N": 2048, "K": 512}
            for m in (1024, 2048)
        ]

        # 2. wqkv_gated (M=512/1024/2048) + large-M dense GEMM cliffs
        tasks["sm100_wqkv_gated"] = [
            {"id": f"wqkv_gated_mxfp8_M{m}", "kind": "dense_gemm", "tag": "wqkv_gated", "prec": "mxfp8",
             "M": m, "N": 9216, "K": 2048}
            for m in (512, 1024, 2048)
        ] + [
            {"id": f"wqkv_gated_bsfp8_M{m}", "kind": "dense_gemm", "tag": "wqkv_gated", "prec": "bsfp8",
             "M": m, "N": 9216, "K": 2048}
            for m in (512, 1024, 2048)
        ] + [
            {"id": "wqkv_4b_mxfp8_M2048", "kind": "dense_gemm", "tag": "wqkv", "prec": "mxfp8", "M": 2048, "N": 6144, "K": 2560},
            {"id": "wo_35a3_mxfp8_M4096", "kind": "dense_gemm", "tag": "wo", "prec": "mxfp8", "M": 4096, "N": 2048, "K": 4096},
            {"id": "down_4b_mxfp8_M8192", "kind": "dense_gemm", "tag": "down", "prec": "mxfp8", "M": 8192, "N": 2560, "K": 9728},
        ]

        # 3. quantize_1x128_fp8 (M=512..16384)
        tasks["sm100_quant_1x128"] = [
            {"id": f"q1x128_M{m}_K{k}", "kind": "quant", "op": "quantize_1x128_fp8", "M": m, "K": k}
            for m, k in [
                (512, 2560), (512, 9728), (4096, 2560), (4096, 4096), (4096, 9728), (8192, 2560), (16384, 4096)
            ]
        ]

        # 4. quantize_1x32 / silu_chunk_mul_quantize_1x32 / quantize_1x128_fp8_packed
        tasks["sm100_quant_other"] = [
            {"id": f"q1x128_packed_M{m}_K{k}", "kind": "quant", "op": "quantize_1x128_fp8_packed", "M": m, "K": k}
            for m, k in [(4096, 4096), (4096, 9728), (16384, 4096)]
        ] + [
            {"id": f"q1x32_M{m}_K{k}", "kind": "quant", "op": "quantize_1x32_fp8", "M": m, "K": k}
            for m, k in [(512, 2560), (4096, 2560), (4096, 9728), (16384, 4096)]
        ] + [
            {"id": f"silu_q1x32_M{m}_K{k}", "kind": "quant", "op": "silu_chunk_mul_quantize_1x32_fp8", "M": m, "K": k}
            for m, k in [(512, 19456), (4096, 19456), (16384, 8192)]
        ]

        # 5. moe_topk_from_logits & moe_router_topk
        tasks["sm100_moe_router"] = [
            {"id": f"moe_topk_E256_M{m}", "kind": "quant", "op": "moe_topk_from_logits", "M": m, "K": 256, "topk": 8}
            for m in (1, 16, 64, 512, 4096)
        ] + [
            {"id": f"moe_router_E256_M{m}", "kind": "quant", "op": "moe_router_topk", "M": m, "K": 256, "H": 2048, "topk": 8}
            for m in (1, 16, 64, 512, 4096)
        ]

        # 6. Qwen3.5-35B-A3B 40L Composite Chain (M=1, padded 256/1, M=256)
        tasks["sm100_qwen35_40l"] = [
            {"id": "qwen35_40l_M1", "kind": "composite_qwen35", "M": 1, "routing": "uniform", "live": None},
            {"id": "qwen35_40l_padded_256_1", "kind": "composite_qwen35", "M": 256, "routing": "padded", "live": 1},
            {"id": "qwen35_40l_M256", "kind": "composite_qwen35", "M": 256, "routing": "uniform", "live": None},
        ]

        # 7. Audio Tower 32L fso_best_fsoquant (M=78/533/1079) + Issue #12 fso_epi_2b roles
        tasks["sm100_audio_tower"] = [
            {"id": f"tower_32l_best_fsoquant_M{m}", "kind": "composite_tower", "M": m, "mode": "fso_best_fsoquant"}
            for m in (78, 533, 1079)
        ] + [
            {"id": "i12_q_epi2b_M78", "kind": "issue12_role", "role": "q", "arm": "fso_epi_2b",
             "M": 78, "N": 1280, "K": 1280, "bias": True, "residual": False, "activation": None},
            {"id": "i12_q_epi2b_M533", "kind": "issue12_role", "role": "q", "arm": "fso_epi_2b",
             "M": 533, "N": 1280, "K": 1280, "bias": True, "residual": False, "activation": None},
            {"id": "i12_out_proj_epi2b_M78", "kind": "issue12_role", "role": "out_proj", "arm": "fso_epi_2b",
             "M": 78, "N": 1280, "K": 1280, "bias": True, "residual": True, "activation": None},
        ]

        # 8. MLP Forward M=160/192/2048
        tasks["sm100_mlp"] = [
            {"id": f"mlp_mxfp8_M{m}", "kind": "mlp_fwd", "prec": "mxfp8", "M": m}
            for m in (160, 192, 2048)
        ] + [
            {"id": f"mlp_bsfp8_M{m}", "kind": "mlp_fwd", "prec": "bsfp8", "M": m}
            for m in (160, 192)
        ]

        # 9. MoE padded & decode / grouped
        tasks["sm100_moe_padded"] = [
            {"id": f"moe_35a3_padded_B{b}_L{l}", "kind": "moe_layer", "model": "35a3",
             "routing": "padded", "M": b, "live": l}
            for b, l in ((8, 1), (32, 1), (64, 1), (256, 1))
        ] + [
            {"id": "moe_35a3_uniform_M1", "kind": "moe_layer", "model": "35a3", "routing": "uniform", "M": 1},
            {"id": "moe_30a3_uniform_M1", "kind": "moe_layer", "model": "30a3", "routing": "uniform", "M": 1},
            {"id": "moe_35a3_grouped_gu_M512", "kind": "moe_grouped", "model": "35a3", "M": 512},
            {"id": "moe_35a3_grouped_gu_M2048", "kind": "moe_grouped", "model": "35a3", "M": 2048},
        ]

    elif arch == "sm90":
        # 1. wo / gdn_out_proj (M=256/512/2048/4096) + shared_gate_up / shared_down
        tasks["sm90_wo_gdn_out"] = [
            {"id": f"wo_bsfp8_M{m}", "kind": "dense_gemm", "tag": "wo", "prec": "bsfp8", "M": m, "N": 2048, "K": 4096}
            for m in (256, 512, 2048, 4096)
        ] + [
            {"id": f"gdn_out_proj_bsfp8_M{m}", "kind": "dense_gemm", "tag": "gdn_out_proj", "prec": "bsfp8",
             "M": m, "N": 2048, "K": 4096}
            for m in (256, 512, 2048, 4096)
        ] + [
            {"id": f"shared_gate_up_bsfp8_M{m}", "kind": "dense_gemm", "tag": "shared_gate_up", "prec": "bsfp8",
             "M": m, "N": 1024, "K": 2048}
            for m in (512, 1024)
        ] + [
            {"id": f"shared_down_bsfp8_M{m}", "kind": "dense_gemm", "tag": "shared_down", "prec": "bsfp8",
             "M": m, "N": 2048, "K": 512}
            for m in (4096, 8192)
        ]

        # 2. Issue #12 LLM M=256/512 + Audio Tower M=364
        tasks["sm90_issue12_llm"] = [
            {"id": f"i12_o_{arm}_M{m}", "kind": "issue12_role", "role": "o", "arm": arm,
             "M": m, "N": 2048, "K": 4096, "bias": False, "residual": False, "activation": None}
            for m in (256, 512) for arm in ("fso_today", "fso_epi")
        ] + [
            {"id": f"i12_qkv_{arm}_M{m}", "kind": "issue12_role", "role": "qkv", "arm": arm,
             "M": m, "N": 5120, "K": 2048, "bias": False, "residual": False, "activation": None}
            for m in (256, 512) for arm in ("fso_today", "fso_epi")
        ] + [
            {"id": "i12_fc1_epi_M364", "kind": "issue12_role", "role": "fc1", "arm": "fso_epi",
             "M": 364, "N": 5120, "K": 1280, "bias": True, "residual": False, "activation": "gelu_erf"},
            {"id": "i12_q_epi_M364", "kind": "issue12_role", "role": "q", "arm": "fso_epi",
             "M": 364, "N": 1280, "K": 1280, "bias": True, "residual": False, "activation": None},
        ]

        # 3. MLP Forward M=160/192/512/2048
        tasks["sm90_mlp"] = [
            {"id": f"mlp_bsfp8_M{m}", "kind": "mlp_fwd", "prec": "bsfp8", "M": m}
            for m in (160, 192, 512, 2048)
        ]

        # 4. Cubic & Prefill GEMM
        tasks["sm90_cubic_prefill"] = [
            {"id": f"cubic_bsfp8_S{s}", "kind": "dense_gemm", "tag": "cubic", "prec": "bsfp8", "M": s, "N": s, "K": s}
            for s in (1024, 2048, 4096, 8192, 12288)
        ] + [
            {"id": "gate_4b_bsfp8_M1024", "kind": "dense_gemm", "tag": "gate", "prec": "bsfp8", "M": 1024, "N": 9728, "K": 2560},
            {"id": "wqkv_30a3_bsfp8_M2048", "kind": "dense_gemm", "tag": "wqkv", "prec": "bsfp8", "M": 2048, "N": 5120, "K": 2048},
            {"id": "down_4b_bsfp8_M512", "kind": "dense_gemm", "tag": "down", "prec": "bsfp8", "M": 512, "N": 2560, "K": 9728},
            {"id": "down_4b_bsfp8_M2048", "kind": "dense_gemm", "tag": "down", "prec": "bsfp8", "M": 2048, "N": 2560, "K": 9728},
        ]

    else:
        raise ValueError(f"Unsupported arch: {arch}")

    return tasks


# ===========================================================================
# Worker execution (imports torch / fso ONLY inside --worker / --probe / --ref-worker)
# ===========================================================================
def _clock_warm_spin():
    import torch

    ms = int(os.environ.get("FSO_BENCH_WARM_MS", "0"))
    if ms <= 0:
        return
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    t0 = time.monotonic()
    while (time.monotonic() - t0) * 1000.0 < ms:
        a = a @ a * 1e-3
    torch.cuda.synchronize()


def _effective_iters(base_iters: int, rotations: int, floor_iters: int = 4) -> int:
    if rotations <= 8:
        return max(10, int(base_iters))
    return max(floor_iters, min(int(base_iters), max(floor_iters, (int(base_iters) * 8) // rotations)))


def _tensor_nbytes(obj) -> int:
    import torch

    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_nbytes(x) for x in obj)
    return 0


def _strip_none_tuple(res):
    if isinstance(res, tuple):
        return tuple(x for x in res if x is not None)
    return res


def _make_moe_routing(M: int, E: int, topk: int, routing: str, live: int | None, seed: int):
    import torch

    if routing == "padded":
        B, L = int(M), int(live)
        ids_live, w_live = _make_moe_routing(L, E, topk, "uniform", None, seed)
        ids = torch.full((B, topk), -1, dtype=torch.int32, device="cuda")
        ws = torch.zeros((B, topk), dtype=torch.float32, device="cuda")
        ids[:L] = ids_live
        ws[:L] = w_live
        return ids, ws
    g = torch.Generator(device="cuda").manual_seed(int(seed))
    scores = torch.rand(M, E, generator=g, device="cuda")
    idx = scores.topk(topk, dim=-1).indices.to(torch.int32)
    raw = torch.rand(M, topk, generator=g, device="cuda") + 0.1
    ws = (raw / raw.sum(dim=-1, keepdim=True)).to(torch.float32)
    return idx.contiguous(), ws.contiguous()


def _worker_dense_gemm(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    import fish_scales_ops as fso

    M, N, K = int(pt["M"]), int(pt["N"]), int(pt["K"])
    prec = str(pt["prec"])
    sm_major = torch.cuda.get_device_capability(0)[0]

    torch.manual_seed(M * 1009 + N * 17 + K)
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.1
    w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)

    if prec == "mxfp8":
        xq, sx = fso.compat.quantize_1x32_fp8(x)
        wq0, sw0 = fso.compat.quantize_1x32_fp8(w)
        w_unit = _tensor_nbytes((wq0, sw0))
        a_bytes = _tensor_nbytes((xq, sx))
    else:
        use_ue8m0 = sm_major >= 10
        xq, sx = fso.compat.quantize_1x128_fp8(x, use_ue8m0=use_ue8m0)
        if use_ue8m0:
            sx = fso.compat.repack_fp8_act_scales(sx)
        wq0, sw0 = fso.compat.quantize_128x128_fp8(w)
        if use_ue8m0:
            sw0 = fso.compat.repack_fp8_wgt_scales(sw0)
        w_unit = _tensor_nbytes((wq0, sw0))
        a_bytes = _tensor_nbytes((xq, sx))
    del x, w

    o_bytes = int(M * N * 2)
    io_bytes = int(a_bytes + w_unit + o_bytes)
    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        w_unit + o_bytes,
        l2_bytes,
        target_mult=3.0,
        max_r=512,
        full_copy_bytes=w_unit + 3 * o_bytes,
        vram_budget_bytes=int(free_bytes * 0.45),
        min_graph_calls=8 if M <= 512 else 2,
    )
    w_slots = [(wq0, sw0)] + [(clone_preserve_layout(wq0), clone_preserve_layout(sw0)) for _ in range(R - 1)]

    if prec == "mxfp8":
        fn_list = [(lambda wq=wq, sw=sw: fso.compat.linear_mxfp8(xq, wq, sx, sw)) for wq, sw in w_slots]
    else:
        fn_list = [(lambda wq=wq, sw=sw: fso.compat.linear_fp8(xq, wq, sx, sw)) for wq, sw in w_slots]

    cold_bytes = int(R * (w_unit + o_bytes))
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=3,
        iters=_effective_iters(iters, R, floor_iters=3),
        rounds=repeats,
        mutate_verify_fn=lambda: xq.view(torch.uint8).bitwise_xor_(0x80),
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": 2.0 * M * N * K,
        "io_bytes": io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R),
        "cold_bytes": cold_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_issue12_role(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso

    M, N, K = int(pt["M"]), int(pt["N"]), int(pt["K"])
    arm = str(pt["arm"])
    has_bias = bool(pt.get("bias", False))
    has_res = bool(pt.get("residual", False))
    act = pt.get("activation")
    sm_major = torch.cuda.get_device_capability(0)[0]
    fmt = "bsfp8" if sm_major == 9 else "mxfp8"

    torch.manual_seed(M * 1009 + N * 17 + K)
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
    w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)
    bias = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.1 if has_bias else None
    res = torch.randn(M, N, dtype=torch.bfloat16, device="cuda") * 0.5 if has_res else None

    dw0 = fso.dense.prepare_weight(w, format=fmt)
    w_unit = _tensor_nbytes((dw0.weight, dw0.scale))
    b_bytes = _tensor_nbytes(bias) if bias is not None else 0
    r_bytes = _tensor_nbytes(res) if res is not None else 0
    o_bytes = int(M * N * (1 if arm == "fso_q_2b" else 2))
    x_bytes = int(M * K * (1 if arm in ("fso_epi_2b", "fso_q_2b") else 2))
    io_bytes = int(x_bytes + w_unit + b_bytes + r_bytes + o_bytes)

    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        w_unit + b_bytes + r_bytes + o_bytes,
        l2_bytes,
        target_mult=3.0,
        max_r=512,
        full_copy_bytes=w_unit + b_bytes + r_bytes + 3 * o_bytes,
        vram_budget_bytes=int(free_bytes * 0.45),
        min_graph_calls=8 if M <= 512 else 4,
    )
    dw_slots = [dw0] + [fso.dense.prepare_weight(w.clone(), format=fmt) for _ in range(R - 1)]
    b_slots = ([bias] + [bias.clone() for _ in range(R - 1)]) if bias is not None else [None] * R
    r_slots = ([res] + [res.clone() for _ in range(R - 1)]) if res is not None else [None] * R
    del w

    if arm in ("fso_epi_2b", "fso_q_2b"):
        xq, sx = fso.dense.quantize_activation(x)
        if arm == "fso_q_2b":
            fn_list = [
                (lambda dw=dw_slots[i], b=b_slots[i]: fso.dense.linear_quantized(
                    xq, dw, x_scale=sx, bias=b, activation=act
                ))
                for i in range(R)
            ]
        else:
            fn_list = [
                (lambda dw=dw_slots[i], b=b_slots[i], r=r_slots[i]: fso.dense.linear(
                    xq, dw, x_scale=sx, bias=b, residual=r, activation=act
                ))
                for i in range(R)
            ]
        mutate_fn = lambda: xq.view(torch.uint8).bitwise_xor_(0x80)
    elif arm == "fso_epi":
        fn_list = [
            (lambda dw=dw_slots[i], b=b_slots[i], r=r_slots[i]: fso.dense.linear(
                x, dw, bias=b, residual=r, activation=act
            ))
            for i in range(R)
        ]
        mutate_fn = lambda: x.mul_(-1.0)
    elif arm == "fso_today":
        def _make_today(dw, b, r):
            def _call():
                y = fso.dense.linear(x, dw)
                if b is not None:
                    y = y + b
                if act == "gelu_erf":
                    y = F.gelu(y, approximate="none")
                elif act == "silu":
                    y = F.silu(y)
                if r is not None:
                    y = y + r
                return y
            return _call

        fn_list = [_make_today(dw_slots[i], b_slots[i], r_slots[i]) for i in range(R)]
        mutate_fn = lambda: x.mul_(-1.0)
    else:
        raise ValueError(f"Unknown issue12 arm: {arm}")

    cold_bytes = int(R * (w_unit + b_bytes + r_bytes + o_bytes))
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=3,
        iters=_effective_iters(iters, R, floor_iters=4),
        rounds=repeats,
        mutate_verify_fn=mutate_fn,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": 2.0 * M * N * K,
        "io_bytes": io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R),
        "cold_bytes": cold_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_mlp_fwd(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso

    M = int(pt["M"])
    prec = str(pt["prec"])
    H, INTER = 2560, 9728
    sm_major = torch.cuda.get_device_capability(0)[0]

    torch.manual_seed(0xC0FFEE)
    wgu_bf = (torch.randn(2 * INTER, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)).contiguous()
    wd_bf = (torch.randn(H, INTER, dtype=torch.bfloat16, device="cuda") / (INTER ** 0.5)).contiguous()
    torch.manual_seed(M * 1009 + 7)
    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.5

    if prec == "mxfp8":
        wgu0, sgu0 = fso.compat.quantize_1x32_fp8(wgu_bf)
        wd0, sd0 = fso.compat.quantize_1x32_fp8(wd_bf)
    else:
        wgu0, sgu0 = fso.compat.quantize_128x128_fp8(wgu_bf)
        wd0, sd0 = fso.compat.quantize_128x128_fp8(wd_bf)
        if sm_major >= 10:
            sgu0 = fso.compat.repack_fp8_wgt_scales(sgu0)
            sd0 = fso.compat.repack_fp8_wgt_scales(sd0)
    del wgu_bf, wd_bf

    w_unit = _tensor_nbytes((wgu0, sgu0, wd0, sd0))
    o_bytes = int(M * H * 2)
    io_bytes = int(M * H * 2 + w_unit + o_bytes)

    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        w_unit + o_bytes,
        l2_bytes,
        target_mult=3.0,
        max_r=64,
        full_copy_bytes=w_unit + 3 * o_bytes,
        vram_budget_bytes=int(free_bytes * 0.45),
        min_graph_calls=4,
    )
    slots = [(wgu0, sgu0, wd0, sd0)] + [
        (clone_preserve_layout(wgu0), clone_preserve_layout(sgu0),
         clone_preserve_layout(wd0), clone_preserve_layout(sd0))
        for _ in range(R - 1)
    ]

    if prec == "mxfp8":
        def _make_fn(wgu, sgu, wd, sd):
            def _call():
                xq, sx = fso.compat.quantize_1x32_fp8(x)
                gu = fso.compat.linear_mxfp8(xq, wgu, sx, sgu)
                hq, sh = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
                return fso.compat.linear_mxfp8(hq, wd, sh, sd)
            return _call
    else:
        try:
            _silu_mul = torch.compile(
                lambda gu: F.silu(gu.chunk(2, dim=-1)[0]) * gu.chunk(2, dim=-1)[1],
                mode="default", dynamic=False,
            )
        except Exception:
            def _silu_mul(gu):
                g_, u_ = gu.chunk(2, dim=-1)
                return F.silu(g_) * u_

        if sm_major >= 10:
            def _make_fn(wgu, sgu, wd, sd):
                def _call():
                    xq, sx = fso.compat.quantize_1x128_fp8_packed(x)
                    gu = fso.compat.linear_fp8(xq, wgu, sx, sgu)
                    h = _silu_mul(gu)
                    hq, sh = fso.compat.quantize_1x128_fp8_packed(h)
                    return fso.compat.linear_fp8(hq, wd, sh, sd)
                return _call
        else:
            def _make_fn(wgu, sgu, wd, sd):
                def _call():
                    xq, sx = fso.compat.quantize_1x128_fp8(x, use_ue8m0=False)
                    gu = fso.compat.linear_fp8(xq, wgu, sx, sgu)
                    h = _silu_mul(gu)
                    hq, sh = fso.compat.quantize_1x128_fp8(h, use_ue8m0=False)
                    return fso.compat.linear_fp8(hq, wd, sh, sd)
                return _call

    fn_list = [_make_fn(*sl) for sl in slots]
    cold_bytes = int(R * (w_unit + o_bytes))
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=3,
        iters=_effective_iters(iters, R, floor_iters=3),
        rounds=repeats,
        mutate_verify_fn=lambda: x.mul_(-1.0),
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    flops = 2.0 * M * (2 * INTER * H + H * INTER)
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": flops,
        "io_bytes": io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R),
        "cold_bytes": cold_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_moe_layer(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    import fish_scales_ops as fso

    model = str(pt["model"])
    M = int(pt["M"])
    routing = str(pt.get("routing", "uniform"))
    live = pt.get("live")
    sm_major = torch.cuda.get_device_capability(0)[0]

    if model == "30a3":
        E, topk, H, INTER = 128, 8, 2048, 768
    else:
        E, topk, H, INTER = 256, 8, 2048, 512

    torch.manual_seed(42 + E)
    w13 = (torch.randn(E, 2 * INTER, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)).contiguous()
    w2 = (torch.randn(E, H, INTER, dtype=torch.bfloat16, device="cuda") / (INTER ** 0.5)).contiguous()
    torch.manual_seed(M * 1009 + E)
    hidden = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.5
    ids, ws = _make_moe_routing(M, E, topk, routing, live, seed=M * 7919 + 3)

    active_e = int(torch.unique(ids[ids >= 0]).numel())
    bytes_per_expert = int((2 * INTER * H + H * INTER) * 33 // 32)
    active_w_bytes = max(1, active_e * bytes_per_expert)
    full_copy_bytes = int(E * bytes_per_expert)
    o_bytes = int(M * H * 2)
    io_bytes = int(M * H * 2 + active_w_bytes + o_bytes)

    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        active_w_bytes + o_bytes,
        l2_bytes,
        target_mult=3.0,
        max_r=16,
        full_copy_bytes=full_copy_bytes + 3 * o_bytes,
        vram_budget_bytes=int(free_bytes * 0.45),
        min_graph_calls=2,
    )

    if sm_major == 9:
        w13q0, sw13q0 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13)
        w2q0, sw2q0 = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2)
        del w13, w2
        ring = [(w13q0, sw13q0, w2q0, sw2q0)] + [
            (clone_preserve_layout(w13q0), clone_preserve_layout(sw13q0),
             clone_preserve_layout(w2q0), clone_preserve_layout(sw2q0))
            for _ in range(R - 1)
        ]
        fn_list = [
            (lambda r=r: fso.compat.moe_layer_fp8_sm90(hidden, r[0], r[1], r[2], r[3], ids, ws))
            for r in ring
        ]
    else:
        exp0 = fso.moe.prepare_experts(w13, w2, format="mxfp8")
        ring = [exp0] + [fso.moe.prepare_experts(w13.clone(), w2.clone(), format="mxfp8") for _ in range(R - 1)]
        del w13, w2
        fn_list = [(lambda e=e: fso.moe.layer(hidden, e, ids, ws)) for e in ring]

    cold_bytes = int(R * (active_w_bytes + o_bytes))
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=3,
        iters=_effective_iters(iters, R, floor_iters=3),
        rounds=repeats,
        mutate_verify_fn=lambda: hidden.mul_(-1.0),
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    pairs = int((ids >= 0).sum().item())
    flops = 2.0 * pairs * (2 * INTER * H + H * INTER)
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": flops,
        "io_bytes": io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R),
        "cold_bytes": cold_bytes,
        "active_experts": active_e,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_moe_grouped(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    import fish_scales_ops as fso

    model = str(pt["model"])
    M = int(pt["M"])
    if model == "30a3":
        E, topk, H, INTER = 128, 8, 2048, 768
    else:
        E, topk, H, INTER = 256, 8, 2048, 512
    N_g, K_g = 2 * INTER, H

    torch.manual_seed(42 + E)
    w13 = (torch.randn(E, N_g, K_g, dtype=torch.bfloat16, device="cuda") / (K_g ** 0.5)).contiguous()
    torch.manual_seed(M * 1009 + E + 9)
    h_in = torch.randn(M, K_g, dtype=torch.bfloat16, device="cuda") * 0.5
    ids, _ = _make_moe_routing(M, E, topk, "uniform", None, seed=M * 7919 + 3)

    m_cap = (M + 3) // 4 * 4
    expected_m = max(1, (M * topk + E - 1) // E)
    max_active = min(E, M * topk)
    want_slots = fso.compat.mxfp8_grouped_slot_possible(m_cap, N_g, K_g, E, max_active)
    want_ps = fso.compat.mxfp8_grouped_problem_shapes_consumed(m_cap, N_g, K_g, E, max_active)
    routing = fso.compat.moe_build_routing(
        ids, E, m_cap, with_slots=want_slots,
        problem_shapes_for=[(N_g, K_g)] if want_ps else None,
    )
    masked_dev, _row_map, slot_of_flat = routing[:3]
    slot_to_expert = routing[3] if want_slots else None
    problem_shapes = routing[-1][0] if want_ps else None
    a_fp8, sa = fso.compat.quantize_1x32_grouped_gather_fp8(h_in, slot_of_flat, topk, E, m_cap)

    w13g0, sw13g0 = fso.compat.quantize_moe_weights_1x32_fp8(w13)
    del w13, h_in
    active_e = int((masked_dev > 0).sum().item())
    w_per_e = int(N_g * K_g * 33 // 32)
    active_w_bytes = max(1, active_e * w_per_e)
    full_w_bytes = _tensor_nbytes((w13g0, sw13g0))
    pairs = int(masked_dev.sum().item())
    o_bytes_logical = int(pairs * N_g * 2)
    o_bytes_alloc = int(E * m_cap * N_g * 2)
    io_bytes = int(pairs * K_g + active_w_bytes + o_bytes_logical)

    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        active_w_bytes + o_bytes_logical,
        l2_bytes,
        target_mult=3.0,
        max_r=16,
        full_copy_bytes=full_w_bytes + 3 * o_bytes_alloc,
        vram_budget_bytes=int(free_bytes * 0.45),
        min_graph_calls=2,
    )
    w_ring = [(w13g0, sw13g0)] + [
        (clone_preserve_layout(w13g0), clone_preserve_layout(sw13g0)) for _ in range(R - 1)
    ]
    fn_list = [
        (lambda wq=wq, sw=sw: fso.compat.linear_mxfp8_grouped_masked(
            a_fp8, wq, sa, sw, masked_dev, expected_m, max_active, slot_to_expert, problem_shapes
        ))
        for wq, sw in w_ring
    ]
    cold_bytes = int(R * (active_w_bytes + o_bytes_logical))
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=3,
        iters=_effective_iters(iters, R, floor_iters=3),
        rounds=repeats,
        mutate_verify_fn=lambda: a_fp8.view(torch.uint8).bitwise_xor_(0x80),
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": 2.0 * pairs * N_g * K_g,
        "io_bytes": io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R),
        "cold_bytes": cold_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_quant(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    import fish_scales_ops as fso

    op = str(pt["op"])
    M, K = int(pt["M"]), int(pt["K"])
    sm_major = torch.cuda.get_device_capability(0)[0]
    torch.manual_seed(M * 1009 + K * 17 + len(op))

    flops = 0.0
    free_bytes, _ = torch.cuda.mem_get_info()

    def _size_r(unit_b: int, full_b: int) -> int:
        max_r = 1024 if unit_b >= 256 * 1024 else 128
        return compute_cold_rotations(
            unit_b, l2_bytes, target_mult=3.0, max_r=max_r,
            full_copy_bytes=full_b, vram_budget_bytes=int(free_bytes * 0.45), min_graph_calls=8,
        )

    def _make_negate_all(tensors):
        def _mut():
            for t in tensors:
                t.mul_(-1.0)
        return _mut

    if op == "quantize_1x128_fp8":
        use_ue8m0 = sm_major >= 10
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        in_b = M * K * 2
        log_out = M * K + M * (K // 128) * (1 if use_ue8m0 else 4)
        act_out = _tensor_nbytes(fso.compat.quantize_1x128_fp8(x, use_ue8m0=use_ue8m0))
        io_bytes = in_b + log_out
        unit_b = in_b + min(log_out, act_out)
        R = _size_r(unit_b, in_b + 3 * act_out)
        xs = [x] + [clone_preserve_layout(x) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.quantize_1x128_fp8(t, use_ue8m0=use_ue8m0)) for t in xs]
        mutate_fn = _make_negate_all(xs)

    elif op == "quantize_1x128_fp8_packed":
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        in_b = M * K * 2
        log_out = M * K + M * (K // 128)
        act_out = _tensor_nbytes(fso.compat.quantize_1x128_fp8_packed(x))
        io_bytes = in_b + log_out
        unit_b = in_b + min(log_out, act_out)
        R = _size_r(unit_b, in_b + 3 * act_out)
        xs = [x] + [clone_preserve_layout(x) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.quantize_1x128_fp8_packed(t)) for t in xs]
        mutate_fn = _make_negate_all(xs)

    elif op == "quantize_1x32_fp8":
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        in_b = M * K * 2
        log_out = M * K + M * (K // 32)
        act_out = _tensor_nbytes(fso.compat.quantize_1x32_fp8(x))
        io_bytes = in_b + log_out
        unit_b = in_b + min(log_out, act_out)
        R = _size_r(unit_b, in_b + 3 * act_out)
        xs = [x] + [clone_preserve_layout(x) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.quantize_1x32_fp8(t)) for t in xs]
        mutate_fn = _make_negate_all(xs)

    elif op == "silu_chunk_mul_quantize_1x32_fp8":
        gu = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        half = K // 2
        in_b = M * K * 2
        log_out = M * half + M * (half // 32)
        act_out = _tensor_nbytes(fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu))
        io_bytes = in_b + log_out
        unit_b = in_b + min(log_out, act_out)
        R = _size_r(unit_b, in_b + 3 * act_out)
        gs = [gu] + [clone_preserve_layout(gu) for _ in range(R - 1)]
        fn_list = [(lambda t=t: fso.compat.silu_chunk_mul_quantize_1x32_fp8(t)) for t in gs]
        mutate_fn = _make_negate_all(gs)

    elif op == "moe_topk_from_logits":
        topk = int(pt.get("topk", 8))
        logits = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        in_b = M * K * 2
        log_out = M * topk * 8
        act_out = _tensor_nbytes(_strip_none_tuple(fso.compat.moe_topk_from_logits(logits, topk, renormalize=True)))
        io_bytes = in_b + log_out
        unit_b = in_b + min(log_out, act_out)
        R = _size_r(unit_b, in_b + 3 * act_out)
        ls = [logits] + [clone_preserve_layout(logits) for _ in range(R - 1)]
        fn_list = [(lambda t=t: _strip_none_tuple(fso.compat.moe_topk_from_logits(t, topk, renormalize=True))) for t in ls]
        mutate_fn = _make_negate_all(ls)

    elif op == "moe_router_topk":
        topk = int(pt.get("topk", 8))
        H = int(pt.get("H", 2048))
        hidden = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.5
        rw = torch.randn(K, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)
        in_b = M * H * 2 + K * H * 2
        log_out = M * topk * 8
        act_out = _tensor_nbytes(_strip_none_tuple(fso.compat.moe_router_topk(hidden, rw, topk, renormalize=True)))
        io_bytes = in_b + log_out
        unit_b = in_b + min(log_out, act_out)
        flops = 2.0 * M * K * H
        R = _size_r(unit_b, in_b + 3 * act_out)
        hs = [hidden] + [clone_preserve_layout(hidden) for _ in range(R - 1)]
        rws = [rw] + [clone_preserve_layout(rw) for _ in range(R - 1)]
        fn_list = [
            (lambda h_i=hs[i], rw_i=rws[i]: _strip_none_tuple(
                fso.compat.moe_router_topk(h_i, rw_i, topk, renormalize=True)
            ))
            for i in range(R)
        ]
        mutate_fn = _make_negate_all(hs)
    else:
        raise ValueError(f"Unknown quant op: {op}")

    if not verify_distinct_output_ptrs(fn_list) and R > 1:
        raise AssertionError(f"quant {op} M={M} K={K}: output buffers reused across slots!")
    cold_bytes = int(R * unit_b)
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=3,
        iters=_effective_iters(iters, R, floor_iters=4),
        rounds=repeats,
        mutate_verify_fn=mutate_fn,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": flops,
        "io_bytes": io_bytes,
        "peak_tflops": float(spec.peak_bf16_tflops) if flops > 0 else None,
        "rotations": int(R),
        "cold_bytes": cold_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_attn_decode_eager(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk

    B, S = int(pt["B"]), int(pt["S"])
    H_q, H_kv, D = int(pt["H_q"]), int(pt["H_kv"]), int(pt["D"])
    page_size = 64 if D in (64, 128) else 128
    num_pages = S // page_size
    softmax_scale = 1.0 / math.sqrt(D)

    torch.manual_seed(B * 31 + S * 13 + H_q + D)
    q = torch.randn(B, H_q, D, dtype=torch.bfloat16, device="cuda") * 0.5
    k_full = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    v_full = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5

    q_fp8, q_sc = dec_bk.quantize_q_grouped(q, H_kv)
    Kc, k_cs, Vc, v_cs = dec_bk.quantize_kv_to_paged(k_full, v_full, page_size)
    K_pool = Kc.reshape(B * num_pages, page_size, H_kv, D).contiguous()
    V_pool = Vc.reshape(B * num_pages, D, H_kv, page_size).contiguous()
    del Kc, Vc, q, k_full, v_full
    bt = torch.arange(B * num_pages, dtype=torch.int32, device="cuda").reshape(B, num_pages)
    sl = torch.full((B,), S, dtype=torch.int32, device="cuda")

    kv_bytes = _tensor_nbytes((K_pool, V_pool, k_cs, v_cs))
    q_bytes = _tensor_nbytes((q_fp8, q_sc))
    o_bytes = int(B * H_q * D * 2)
    idx_bytes = _tensor_nbytes((bt, sl))
    total_io_bytes = kv_bytes + q_bytes + o_bytes
    slot_bytes = total_io_bytes + idx_bytes

    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        total_io_bytes, l2_bytes, target_mult=3.0, max_r=512,
        full_copy_bytes=slot_bytes, vram_budget_bytes=int(free_bytes * 0.45), min_graph_calls=8,
    )
    q_slots = [q_fp8] + [clone_preserve_layout(q_fp8) for _ in range(R - 1)]
    qs_slots = [q_sc] + [clone_preserve_layout(q_sc) for _ in range(R - 1)]
    k_slots = [K_pool] + [clone_preserve_layout(K_pool) for _ in range(R - 1)]
    kc_slots = [k_cs] + [clone_preserve_layout(k_cs) for _ in range(R - 1)]
    v_slots = [V_pool] + [clone_preserve_layout(V_pool) for _ in range(R - 1)]
    vc_slots = [v_cs] + [clone_preserve_layout(v_cs) for _ in range(R - 1)]
    bt_slots = [bt] + [clone_preserve_layout(bt) for _ in range(R - 1)]
    sl_slots = [sl] + [clone_preserve_layout(sl) for _ in range(R - 1)]
    out_slots = [torch.empty(B, H_q, D, dtype=torch.bfloat16, device="cuda") for _ in range(R)]

    plan_eager = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=num_pages)
    eager_fns = [
        (lambda i=i: plan_eager.run(
            q_slots[i], qs_slots[i], k_slots[i], kc_slots[i],
            v_slots[i], vc_slots[i], bt_slots[i], sl_slots[i],
            softmax_scale=softmax_scale, out=out_slots[i],
        ))
        for i in range(R)
    ]

    for _ in range(3):
        for fn in eager_fns:
            fn()
    torch.cuda.synchronize()

    eff_iters = max(2, min(15, max(2, 160 // R)))
    gpu_rounds, submit_rounds, wall_rounds = [], [], []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        e0.record()
        for _ in range(eff_iters):
            for fn in eager_fns:
                fn()
        t_sub = time.perf_counter()
        e1.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        denom = eff_iters * R
        gpu_rounds.append(round((float(e0.elapsed_time(e1)) * 1000.0) / denom, 4))
        submit_rounds.append(round(((t_sub - t0) * 1e6) / denom, 4))
        wall_rounds.append(round(((t1 - t0) * 1e6) / denom, 4))

    return {
        "us": float(statistics.median(gpu_rounds)),
        "rounds_us": gpu_rounds,
        "eager_cpu_submit_us": float(statistics.median(submit_rounds)),
        "eager_wall_us": float(statistics.median(wall_rounds)),
        "flops": 4.0 * B * S * H_q * D,
        "io_bytes": total_io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R),
        "cold_bytes": int(R * total_io_bytes),
        "replay_ok": None,
        "telemetry": None,
    }


def _worker_attn_extend(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk
    from fish_scales_ops.attention.backends import sm120_mxfp8_paged_prefill as pp_bk

    H_q, H_kv, D = int(pt["H_q"]), int(pt["H_kv"]), int(pt["D"])
    q_lens = [int(x) for x in pt["q_lens"]]
    kv_hist = [int(x) for x in pt["kv_histories"]]
    page_size = int(pt.get("page_size", 32))
    device = torch.device("cuda")
    B = len(q_lens)
    total_q = sum(q_lens)
    total_kv = [q + h for q, h in zip(q_lens, kv_hist)]
    is_decode_only = all(q == 1 for q in q_lens)
    scale = 1.0 / math.sqrt(D)

    torch.manual_seed(0)
    q_list = [torch.randn(q_lens[b], H_q, D, dtype=torch.bfloat16, device=device) * 0.5 for b in range(B)]
    k_list = [torch.randn(total_kv[b], H_kv, D, dtype=torch.bfloat16, device=device) * 0.5 for b in range(B)]
    v_list = [torch.randn(total_kv[b], H_kv, D, dtype=torch.bfloat16, device=device) * 0.5 for b in range(B)]
    q_full = torch.cat(q_list, dim=0).contiguous()
    qo_indptr = torch.zeros(B + 1, dtype=torch.int32, device=device)
    qo_indptr[1:] = torch.tensor(q_lens, dtype=torch.int32, device=device).cumsum(0)

    padded_K, padded_V, pages_per_b, last_lens = [], [], [], []
    for kb, vb in zip(k_list, v_list):
        S_k = kb.size(0)
        n_p = max((S_k + page_size - 1) // page_size, 1)
        S_pad = n_p * page_size
        if S_pad > S_k:
            kb = torch.cat([kb, torch.zeros(S_pad - S_k, H_kv, D, dtype=kb.dtype, device=device)], dim=0)
            vb = torch.cat([vb, torch.zeros(S_pad - S_k, H_kv, D, dtype=vb.dtype, device=device)], dim=0)
        padded_K.append(kb.reshape(1, S_pad, H_kv, D))
        padded_V.append(vb.reshape(1, S_pad, H_kv, D))
        pages_per_b.append(n_p)
        last_lens.append(S_k - (n_p - 1) * page_size)
    k_cs = dec_bk.compute_k_chan_scale(torch.cat([x.reshape(-1, H_kv, D) for x in padded_K], dim=0))
    v_cs = dec_bk.compute_v_chan_scale(torch.cat([x.reshape(-1, H_kv, D) for x in padded_V], dim=0))
    Kc, Vc = [], []
    for kf, vf in zip(padded_K, padded_V):
        Kq, _, Vq, _ = dec_bk.quantize_kv_to_paged(kf, vf, page_size, k_chan_scale=k_cs, v_chan_scale=v_cs)
        Kc.append(Kq.squeeze(0))
        Vc.append(Vq.squeeze(0))
    k_pool = torch.cat(Kc, dim=0).contiguous()
    v_pool = torch.cat(Vc, dim=0).contiguous()
    idx_fso = torch.arange(k_pool.size(0), dtype=torch.int32, device=device)
    ind_fso = torch.zeros(B + 1, dtype=torch.int32, device=device)
    ind_fso[1:] = torch.tensor(pages_per_b, dtype=torch.int32, device=device).cumsum(0)
    lpl_fso = torch.tensor(last_lens, dtype=torch.int32, device=device)
    del k_list, v_list, padded_K, padded_V, Kc, Vc

    kv_bytes = _tensor_nbytes((k_pool, v_pool, k_cs, v_cs))
    flops = sum(4.0 * (kh + q + 1) * H_q * D for ql, kh in zip(q_lens, kv_hist) for q in range(ql))
    free_bytes, _ = torch.cuda.mem_get_info()

    if is_decode_only:
        max_p = max(pages_per_b)
        bt = torch.zeros(B, max_p, dtype=torch.int32, device=device)
        for b in range(B):
            n = pages_per_b[b]
            bt[b, :n] = idx_fso[int(ind_fso[b].item()): int(ind_fso[b + 1].item())]
        sl = torch.tensor(total_kv, dtype=torch.int32, device=device)
        q_dec = torch.stack([q_list[b][0] for b in range(B)], dim=0).contiguous()
        q_fp8, q_sc = dec_bk.quantize_q_grouped(q_dec, H_kv)
        o_bytes = int(B * H_q * D * 2)
        total_io_bytes = kv_bytes + _tensor_nbytes((q_fp8, q_sc)) + o_bytes
        slot_bytes = total_io_bytes + _tensor_nbytes((bt, sl))
        R = compute_cold_rotations(
            total_io_bytes, l2_bytes, target_mult=3.0, max_r=512,
            full_copy_bytes=slot_bytes + 2 * o_bytes, vram_budget_bytes=int(free_bytes * 0.45), min_graph_calls=8,
        )
        q_slots = [q_fp8] + [clone_preserve_layout(q_fp8) for _ in range(R - 1)]
        qs_slots = [q_sc] + [clone_preserve_layout(q_sc) for _ in range(R - 1)]
        k_slots = [k_pool] + [clone_preserve_layout(k_pool) for _ in range(R - 1)]
        kc_slots = [k_cs] + [clone_preserve_layout(k_cs) for _ in range(R - 1)]
        v_slots = [v_pool] + [clone_preserve_layout(v_pool) for _ in range(R - 1)]
        vc_slots = [v_cs] + [clone_preserve_layout(v_cs) for _ in range(R - 1)]
        bt_slots = [bt] + [clone_preserve_layout(bt) for _ in range(R - 1)]
        sl_slots = [sl] + [clone_preserve_layout(sl) for _ in range(R - 1)]
        out_slots = [torch.empty(B, H_q, D, dtype=torch.bfloat16, device=device) for _ in range(R)]
        plan = dec_bk.plan_decode_paged(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=max_p, device=device)
        fn_list = [
            (lambda i=i: plan.run(
                q_slots[i], qs_slots[i], k_slots[i], kc_slots[i],
                v_slots[i], vc_slots[i], bt_slots[i], sl_slots[i],
                softmax_scale=scale, out=out_slots[i],
            ))
            for i in range(R)
        ]
    else:
        q_fp8, q_sc = pp_bk.quantize_q_ragged(q_full, H_q)
        o_bytes = int(total_q * H_q * D * 2)
        total_io_bytes = kv_bytes + _tensor_nbytes((q_fp8, q_sc)) + o_bytes
        slot_bytes = total_io_bytes + _tensor_nbytes((qo_indptr, idx_fso, ind_fso, lpl_fso))
        R = compute_cold_rotations(
            total_io_bytes, l2_bytes, target_mult=3.0, max_r=128,
            full_copy_bytes=slot_bytes + 2 * o_bytes, vram_budget_bytes=int(free_bytes * 0.45), min_graph_calls=4,
        )
        q_slots = [q_fp8] + [clone_preserve_layout(q_fp8) for _ in range(R - 1)]
        qs_slots = [q_sc] + [clone_preserve_layout(q_sc) for _ in range(R - 1)]
        k_slots = [k_pool] + [clone_preserve_layout(k_pool) for _ in range(R - 1)]
        kc_slots = [k_cs] + [clone_preserve_layout(k_cs) for _ in range(R - 1)]
        v_slots = [v_pool] + [clone_preserve_layout(v_pool) for _ in range(R - 1)]
        vc_slots = [v_cs] + [clone_preserve_layout(v_cs) for _ in range(R - 1)]
        qo_slots = [qo_indptr] + [clone_preserve_layout(qo_indptr) for _ in range(R - 1)]
        id_slots = [idx_fso] + [clone_preserve_layout(idx_fso) for _ in range(R - 1)]
        in_slots = [ind_fso] + [clone_preserve_layout(ind_fso) for _ in range(R - 1)]
        lp_slots = [lpl_fso] + [clone_preserve_layout(lpl_fso) for _ in range(R - 1)]
        out_slots = [torch.empty(total_q, H_q, D, dtype=torch.bfloat16, device=device) for _ in range(R)]
        plan = pp_bk.plan_paged_prefill(qo_indptr_cpu=qo_indptr.cpu(), num_q_heads=H_q, device=device)
        fn_list = [
            (lambda i=i: plan.run(
                q_slots[i], qs_slots[i], k_slots[i], kc_slots[i], v_slots[i], vc_slots[i],
                qo_slots[i], id_slots[i], in_slots[i], lp_slots[i],
                softmax_scale=scale, causal=True, out=out_slots[i],
            ))
            for i in range(R)
        ]

    def _mutate():
        for qf in q_slots:
            qf.view(torch.uint8).bitwise_xor_(0x80)

    cold_bytes = int(R * total_io_bytes)
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=3,
        iters=_effective_iters(iters, R, floor_iters=3),
        rounds=repeats,
        mutate_verify_fn=_mutate,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": flops,
        "io_bytes": total_io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R),
        "cold_bytes": cold_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_attn_prefill(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    from fish_scales_ops.attention.backends import sm120_mxfp8 as fwd_bk

    B, S = int(pt["B"]), int(pt["S"])
    H_q, H_kv, D = int(pt["H_q"]), int(pt["H_kv"]), int(pt["D"])
    causal = bool(pt.get("causal", False))
    softmax_scale = 1.0 / math.sqrt(D)

    torch.manual_seed(B * 31 + S * 13 + H_q + D)
    q = torch.randn(B, S, H_q, D, dtype=torch.bfloat16, device="cuda") * 0.5
    k = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    v = torch.randn(B, S, H_kv, D, dtype=torch.bfloat16, device="cuda") * 0.5
    q_fp8, q_sc = fwd_bk.pre_quantize_q(q)
    k_fp8, k_sc = fwd_bk.pre_quantize_k(k)
    v_fp8, v_sc = fwd_bk.pre_quantize_v(v)
    del q, k, v

    o_bytes = int(B * S * H_q * D * 2)
    total_io_bytes = _tensor_nbytes((q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc)) + o_bytes
    free_bytes, _ = torch.cuda.mem_get_info()
    R = compute_cold_rotations(
        total_io_bytes, l2_bytes, target_mult=3.0, max_r=64,
        full_copy_bytes=total_io_bytes + 2 * o_bytes, vram_budget_bytes=int(free_bytes * 0.45), min_graph_calls=4,
    )
    q_s = [q_fp8] + [clone_preserve_layout(q_fp8) for _ in range(R - 1)]
    qs_s = [q_sc] + [clone_preserve_layout(q_sc) for _ in range(R - 1)]
    k_s = [k_fp8] + [clone_preserve_layout(k_fp8) for _ in range(R - 1)]
    ks_s = [k_sc] + [clone_preserve_layout(k_sc) for _ in range(R - 1)]
    v_s = [v_fp8] + [clone_preserve_layout(v_fp8) for _ in range(R - 1)]
    vs_s = [v_sc] + [clone_preserve_layout(v_sc) for _ in range(R - 1)]

    fn_list = [
        (lambda i=i: fwd_bk.mxfp8_fwd(q_s[i], qs_s[i], k_s[i], ks_s[i], v_s[i], vs_s[i],
                                      softmax_scale=softmax_scale, causal=causal))
        for i in range(R)
    ]

    def _mutate():
        for qf in q_s:
            qf.view(torch.uint8).bitwise_xor_(0x80)

    cold_bytes = int(R * total_io_bytes)
    tr = time_cudagraph(
        fn_list,
        warmup_eager=3,
        warmup_graph=2,
        iters=max(3, min(20, 40 // R)),
        rounds=repeats,
        mutate_verify_fn=_mutate,
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    flops = 4.0 * B * S * S * H_q * D * (0.5 if causal else 1.0)
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": flops,
        "io_bytes": total_io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R),
        "cold_bytes": cold_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_composite_tower(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    import fish_scales_ops as fso

    M = int(pt["M"])
    mode = str(pt.get("mode", "fso_best_fsoquant"))
    sm_major = torch.cuda.get_device_capability(0)[0]
    fmt = "bsfp8" if sm_major == 9 else "mxfp8"
    n_layers = 32

    torch.manual_seed(M * 1009 + 1280 * 17 + 32)
    x_1280 = torch.randn(M, 1280, dtype=torch.bfloat16, device="cuda") * 0.5
    x_conv = torch.randn(M, 7680, dtype=torch.bfloat16, device="cuda") * 0.5
    res_1280 = torch.randn(M, 1280, dtype=torch.bfloat16, device="cuda") * 0.5

    total_w_bytes = 0

    def prep(n: int, k: int, has_bias: bool):
        nonlocal total_w_bytes
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / (k ** 0.5)
        dw = fso.dense.prepare_weight(w, format=fmt)
        b = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1 if has_bias else None
        total_w_bytes += _tensor_nbytes((dw.weight, dw.scale)) + (_tensor_nbytes(b) if b is not None else 0)
        del w
        return dw, b

    layers = [
        {
            "q": prep(1280, 1280, True), "k": prep(1280, 1280, True), "v": prep(1280, 1280, True),
            "out_proj": prep(1280, 1280, True), "fc1": prep(5120, 1280, True), "fc2": prep(1280, 5120, True),
        }
        for _ in range(n_layers)
    ]
    head = {"conv_out": prep(1280, 7680, False), "proj1": prep(1280, 1280, True), "proj2": prep(2048, 1280, True)}

    def tower_fn():
        h = x_1280
        for ly in layers:
            if mode == "fso_best_fsoquant":
                xq, sx = fso.dense.quantize_activation(h)
                for kn in ("q", "k", "v"):
                    dw, b = ly[kn]
                    _ = fso.dense.linear(xq, dw, x_scale=sx, bias=b)
                dw, b = ly["out_proj"]
                h = fso.dense.linear(h, dw, bias=b, residual=res_1280)
                xq_f, sx_f = fso.dense.quantize_activation(h)
                dw1, b1 = ly["fc1"]
                dw2, b2 = ly["fc2"]
                hq, sh = fso.dense.linear_quantized(xq_f, dw1, x_scale=sx_f, bias=b1, activation="gelu_erf")
                h = fso.dense.linear(hq, dw2, x_scale=sh, bias=b2, residual=res_1280)
            else:
                for kn in ("q", "k", "v"):
                    dw, b = ly[kn]
                    _ = fso.dense.linear(h, dw, bias=b)
                dw, b = ly["out_proj"]
                h = fso.dense.linear(h, dw, bias=b, residual=res_1280)
                dw1, b1 = ly["fc1"]
                fc1_y = fso.dense.linear(h, dw1, bias=b1, activation="gelu_erf")
                dw2, b2 = ly["fc2"]
                h = fso.dense.linear(fc1_y, dw2, bias=b2, residual=res_1280)
        dw, _ = head["conv_out"]
        c = fso.dense.linear(x_conv, dw)
        dw1, b1 = head["proj1"]
        dw2, b2 = head["proj2"]
        if mode == "fso_best_fsoquant":
            xq_p, sx_p = fso.dense.quantize_activation(c)
            hq_p, sh_p = fso.dense.linear_quantized(xq_p, dw1, x_scale=sx_p, bias=b1, activation="gelu_erf")
            return fso.dense.linear(hq_p, dw2, x_scale=sh_p, bias=b2)
        p1 = fso.dense.linear(c, dw1, bias=b1, activation="gelu_erf")
        return fso.dense.linear(p1, dw2, bias=b2)

    tr = time_cudagraph(
        tower_fn,
        warmup_eager=3,
        warmup_graph=3,
        iters=max(10, min(20, iters)),
        rounds=repeats,
        mutate_verify_fn=lambda: x_conv.mul_(-1.0),
        cold_bytes=total_w_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    flops = 2.0 * M * (n_layers * (4 * 1280 * 1280 + 2 * 5120 * 1280) + 1280 * 7680 + 1280 * 1280 + 2048 * 1280)
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": flops,
        "io_bytes": total_w_bytes + int(M * (1280 + 7680 + 2048) * 2),
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": 1,
        "cold_bytes": total_w_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _worker_composite_qwen35(pt: dict, spec, l2_bytes: int, iters: int, repeats: int) -> dict:
    import torch
    import torch.nn.functional as F
    import fish_scales_ops as fso

    M = int(pt["M"])
    routing = str(pt.get("routing", "uniform"))
    live = pt.get("live")
    sm_major = torch.cuda.get_device_capability(0)[0]
    fmt = "bsfp8" if sm_major == 9 else "mxfp8"

    n_layers, H, I_moe, I_sh, E, topk = 40, 2048, 512, 512, 256, 8
    torch.manual_seed(M * 1009 + 3535)
    x_h = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.1
    x_wo = torch.randn(M, 4096, dtype=torch.bfloat16, device="cuda") * 0.1
    x_gdn_out = torch.randn(M, 4096, dtype=torch.bfloat16, device="cuda") * 0.1

    dense_w_bytes = 0

    def prep(n: int, k: int):
        nonlocal dense_w_bytes
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / (k ** 0.5)
        dw = fso.dense.prepare_weight(w, format=fmt)
        dense_w_bytes += _tensor_nbytes((dw.weight, dw.scale))
        del w
        return dw

    attn_layers = [(prep(9216, H), prep(H, 4096)) for _ in range(10)]
    gdn_layers = [(prep(12288, H), prep(H, 4096)) for _ in range(30)]
    shared_layers = []
    for _ in range(n_layers):
        w13s = torch.randn(2 * I_sh, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)
        w2s = torch.randn(H, I_sh, dtype=torch.bfloat16, device="cuda") / (I_sh ** 0.5)
        if sm_major == 9:
            w13sq, s13s = fso.compat.quantize_128x128_fp8(w13s)
            w2sq, s2s = fso.compat.quantize_128x128_fp8(w2s)
        else:
            w13sq, s13s = fso.compat.quantize_1x32_fp8(w13s)
            w2sq, s2s = fso.compat.quantize_1x32_fp8(w2s)
        dense_w_bytes += _tensor_nbytes((w13sq, s13s, w2sq, s2s))
        del w13s, w2s
        shared_layers.append((w13sq, s13s, w2sq, s2s))

    eff_live = int(live) if routing == "padded" else M
    est_active_e = min(E, max(1, int(round(E * (1.0 - (1.0 - topk / E) ** eff_live)))))
    bytes_per_expert = (2 * I_moe * H + H * I_moe) * 33 // 32
    active_moe_bytes = max(1, est_active_e * bytes_per_expert)
    one_copy_bytes = E * bytes_per_expert
    free_bytes, _ = torch.cuda.mem_get_info()
    R_moe = min(
        n_layers, 16,
        max(2, int((0.35 * free_bytes) // max(one_copy_bytes, 1))),
        max(2, int(math.ceil(3.0 * l2_bytes / active_moe_bytes))),
    )
    moe_ring = []
    for r_i in range(R_moe):
        torch.manual_seed(42 + E + r_i * 101)
        w13 = (torch.randn(E, 2 * I_moe, H, dtype=torch.bfloat16, device="cuda") / (H ** 0.5)).contiguous()
        w2 = (torch.randn(E, H, I_moe, dtype=torch.bfloat16, device="cuda") / (I_moe ** 0.5)).contiguous()
        if sm_major == 9:
            w13q, sw13q = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w13)
            w2q, sw2q = fso.compat.quantize_moe_weights_1x128_fp8_sm90(w2)
            moe_ring.append((w13q, sw13q, w2q, sw2q))
        else:
            moe_ring.append(fso.moe.prepare_experts(w13, w2, format="mxfp8"))
        del w13, w2

    layer_routings = [
        _make_moe_routing(M, E, topk, routing, live, seed=M * 7919 + 3 + l_i * 997)
        for l_i in range(n_layers)
    ]

    def chain_fn():
        attn_i, gdn_i = 0, 0
        out = x_h
        for l_i in range(n_layers):
            if l_i % 4 == 3:
                dw_qkv, dw_o = attn_layers[attn_i]
                attn_i += 1
                _ = fso.dense.linear(x_h, dw_qkv)
                _ = fso.dense.linear(x_wo, dw_o)
            else:
                dw_in, dw_out = gdn_layers[gdn_i]
                gdn_i += 1
                _ = fso.dense.linear(x_h, dw_in)
                _ = fso.dense.linear(x_gdn_out, dw_out)
            ids_l, ws_l = layer_routings[l_i]
            if sm_major == 9:
                w13q, sw13q, w2q, sw2q = moe_ring[l_i % R_moe]
                y_r = fso.compat.moe_layer_fp8_sm90(x_h, w13q, sw13q, w2q, sw2q, ids_l, ws_l)
                w13sq, s13s, w2sq, s2s = shared_layers[l_i]
                xq, sx = fso.compat.quantize_1x128_fp8(x_h, use_ue8m0=False)
                gu = fso.compat.linear_fp8(xq, w13sq, sx, s13s)
                g_, u_ = gu.chunk(2, dim=-1)
                hq, sh_s = fso.compat.quantize_1x128_fp8(F.silu(g_) * u_, use_ue8m0=False)
                y_s = fso.compat.linear_fp8(hq, w2sq, sh_s, s2s)
            else:
                y_r = fso.moe.layer(x_h, moe_ring[l_i % R_moe], ids_l, ws_l)
                w13sq, s13s, w2sq, s2s = shared_layers[l_i]
                xq, sx = fso.compat.quantize_1x32_fp8(x_h)
                gu = fso.compat.linear_mxfp8(xq, w13sq, sx, s13s)
                hq, sh_s = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
                y_s = fso.compat.linear_mxfp8(hq, w2sq, sh_s, s2s)
            out = y_r + y_s
        return out

    cold_bytes = int(dense_w_bytes + R_moe * active_moe_bytes)
    io_bytes = int(dense_w_bytes + n_layers * active_moe_bytes + M * H * 4)
    tr = time_cudagraph(
        chain_fn,
        warmup_eager=3,
        warmup_graph=3,
        iters=max(5, min(20, iters if M < 256 else 10)),
        rounds=repeats,
        mutate_verify_fn=lambda: x_h.mul_(-1.0),
        cold_bytes=cold_bytes,
        l2_bytes=l2_bytes,
        sample_telemetry=True,
    )
    dense_flops = 2.0 * M * (
        10 * (9216 * H + H * 4096) + 30 * (12288 * H + H * 4096) + n_layers * (2 * I_sh * H + H * I_sh)
    )
    moe_flops = n_layers * 2.0 * (eff_live * topk) * (2 * I_moe * H + H * I_moe)
    return {
        "us": float(tr.us),
        "rounds_us": tr.rounds_us,
        "flops": dense_flops + moe_flops,
        "io_bytes": io_bytes,
        "peak_tflops": float(spec.peak_fp8_tflops),
        "rotations": int(R_moe),
        "cold_bytes": cold_bytes,
        "replay_ok": tr.replay_ok,
        "telemetry": tr.telemetry,
    }


def _dispatch_worker(payload: dict) -> dict:
    import torch
    import fish_scales_ops as fso

    _clock_warm_spin()
    pt = payload["point"]
    kind = str(pt["kind"])
    iters = int(payload.get("iters", 50))
    repeats = int(payload.get("inner_repeats", 3))
    spec = get_gpu_spec()
    l2_bytes = int(payload.get("l2_bytes") or spec.l2_bytes)

    if kind == "dense_gemm":
        r = _worker_dense_gemm(pt, spec, l2_bytes, iters, repeats)
    elif kind == "issue12_role":
        r = _worker_issue12_role(pt, spec, l2_bytes, iters, repeats)
    elif kind == "mlp_fwd":
        r = _worker_mlp_fwd(pt, spec, l2_bytes, iters, repeats)
    elif kind == "moe_layer":
        r = _worker_moe_layer(pt, spec, l2_bytes, iters, repeats)
    elif kind == "moe_grouped":
        r = _worker_moe_grouped(pt, spec, l2_bytes, iters, repeats)
    elif kind == "quant":
        r = _worker_quant(pt, spec, l2_bytes, iters, repeats)
    elif kind == "attn_decode_eager":
        r = _worker_attn_decode_eager(pt, spec, l2_bytes, iters, repeats)
    elif kind == "attn_extend":
        r = _worker_attn_extend(pt, spec, l2_bytes, iters, repeats)
    elif kind == "attn_prefill":
        r = _worker_attn_prefill(pt, spec, l2_bytes, iters, repeats)
    elif kind == "composite_tower":
        r = _worker_composite_tower(pt, spec, l2_bytes, iters, repeats)
    elif kind == "composite_qwen35":
        r = _worker_composite_qwen35(pt, spec, l2_bytes, iters, repeats)
    else:
        raise ValueError(f"Unknown point kind: {kind}")

    tel = r.pop("telemetry", None)
    r["live_sm_mhz"] = tel.sm_mhz if tel else None
    r["power_w"] = tel.power_w if tel else None
    r["temp_c"] = tel.temp_c if tel else None
    r["fso_version"] = getattr(fso, "__version__", None)
    r["fso_file"] = os.path.dirname(os.path.abspath(fso.__file__))
    return r


def _ref_gemm_worker(payload: dict) -> dict:
    """Measure same-session cuBLASLt / DeepGEMM best on a compute-bound dense GEMM shape."""
    import torch
    import torch.nn.functional as F

    _clock_warm_spin()
    pt = payload["point"]
    M, N, K = int(pt["M"]), int(pt["N"]), int(pt["K"])
    spec = get_gpu_spec()
    l2_bytes = int(payload.get("l2_bytes") or spec.l2_bytes)
    sm_major = torch.cuda.get_device_capability(0)[0]
    iters = int(payload.get("iters", 30))

    torch.manual_seed(M * 1009 + N * 17 + K)
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.1
    w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") / (K ** 0.5)

    candidates: dict[str, float] = {}
    candidates_errors: dict[str, str] = {}

    # 1. cuBLASLt FP8 via torch.nn.functional.scaled_mm
    cublas_key = "cublaslt_mxfp8" if sm_major in (10, 12) else "cublaslt_fp8b"
    try:
        from torch._C import _ScalingType as ST, _SwizzleType as SW  # type: ignore[attr-defined]
        if sm_major in (10, 12) and M % 4 == 0 and K % 32 == 0 and N % 32 == 0:
            from torch.testing._internal.common_quantized import to_mxfp, to_blocked

            sx_u, xq = to_mxfp(x.contiguous(), 32, "mxfp8")
            sw_u, wq = to_mxfp(w.contiguous(), 32, "mxfp8")
            sx_b, sw_b = to_blocked(sx_u), to_blocked(sw_u)
            wt0 = wq.t()
            w_unit = _tensor_nbytes((wq, sw_b))
            o_bytes = M * N * 2
            free_bytes, _ = torch.cuda.mem_get_info()
            R = compute_cold_rotations(
                w_unit + o_bytes, l2_bytes, target_mult=3.0, max_r=256,
                full_copy_bytes=w_unit + 3 * o_bytes, vram_budget_bytes=int(free_bytes * 0.4), min_graph_calls=2,
            )
            w_slots = [(wt0, sw_b)] + [(wq.clone().t(), sw_b.clone()) for _ in range(R - 1)]
            fns = [
                (lambda wt=wt, sb=sb: F.scaled_mm(
                    xq, wt, sx_b, ST.BlockWise1x32, sb, ST.BlockWise1x32,
                    swizzle_a=SW.SWIZZLE_32_4_4, swizzle_b=SW.SWIZZLE_32_4_4, output_dtype=torch.bfloat16
                ))
                for wt, sb in w_slots
            ]
            tr = time_cudagraph(
                fns, warmup_eager=2, warmup_graph=2, iters=_effective_iters(iters, R, 3), rounds=3,
                cold_bytes=R * (w_unit + o_bytes), l2_bytes=l2_bytes, sample_telemetry=False,
            )
            candidates["cublaslt_mxfp8"] = float(tr.us)
        elif sm_major == 9 and M % 4 == 0 and K % 128 == 0 and N % 128 == 0:
            # cuBLASLt BlockWise1x128 / 128x128 on sm_90
            FP8_MAX = 448.0
            xb = x.float().view(M, K // 128, 128)
            sx = (xb.abs().amax(dim=-1).clamp(min=1e-10) / FP8_MAX).contiguous()
            xq = (xb / sx.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(M, K).contiguous()
            wb = w.float().view(N // 128, 128, K // 128, 128)
            sw = (wb.abs().amax(dim=(1, 3)).clamp(min=1e-10) / FP8_MAX).contiguous()
            wq = (wb / sw[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(N, K).contiguous()
            w_unit = _tensor_nbytes((wq, sw))
            o_bytes = M * N * 2
            free_bytes, _ = torch.cuda.mem_get_info()
            R = compute_cold_rotations(
                w_unit + o_bytes, l2_bytes, target_mult=3.0, max_r=256,
                full_copy_bytes=w_unit + 3 * o_bytes, vram_budget_bytes=int(free_bytes * 0.4), min_graph_calls=2,
            )
            w_slots = [(wq.t(), sw)] + [(wq.clone().t(), sw.clone()) for _ in range(R - 1)]
            fns = [
                (lambda wt=wt, sb=sb: F.scaled_mm(
                    xq, wt, sx, ST.BlockWise1x128, sb, ST.BlockWise128x128, output_dtype=torch.bfloat16
                ))
                for wt, sb in w_slots
            ]
            tr = time_cudagraph(
                fns, warmup_eager=2, warmup_graph=2, iters=_effective_iters(iters, R, 3), rounds=3,
                cold_bytes=R * (w_unit + o_bytes), l2_bytes=l2_bytes, sample_telemetry=False,
            )
            candidates["cublaslt_fp8b"] = float(tr.us)
    except Exception as e:  # noqa: BLE001
        candidates_errors[cublas_key] = f"{type(e).__name__}: {str(e)[:300]}"

    # 2. DeepGEMM (if installed in environment)
    try:
        import deep_gemm  # type: ignore[import-not-found]
        if hasattr(deep_gemm, "fp8_gemm_nt") and K % 128 == 0 and N % 128 == 0:
            FP8_MAX = 448.0
            xb = x.float().view(M, K // 128, 128)
            sx = (xb.abs().amax(dim=-1).clamp(min=1e-10) / FP8_MAX).t().contiguous().t()
            xq = (xb / sx.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(M, K).contiguous()
            wb = w.float().view(N // 128, 128, K // 128, 128)
            sw = (wb.abs().amax(dim=(1, 3)).clamp(min=1e-10) / FP8_MAX).contiguous()
            wq = (wb / sw[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(N, K).contiguous()
            w_unit = _tensor_nbytes((wq, sw))
            o_bytes = M * N * 2
            free_bytes, _ = torch.cuda.mem_get_info()
            R = compute_cold_rotations(
                w_unit + o_bytes, l2_bytes, target_mult=3.0, max_r=256,
                full_copy_bytes=w_unit + 3 * o_bytes, vram_budget_bytes=int(free_bytes * 0.4), min_graph_calls=2,
            )
            w_slots = [(wq, sw)] + [(wq.clone(), sw.clone()) for _ in range(R - 1)]
            out_slots = [torch.empty(M, N, dtype=torch.bfloat16, device="cuda") for _ in range(R)]
            fns = [
                (lambda i=i: deep_gemm.fp8_gemm_nt((xq, sx), w_slots[i], out_slots[i]))
                for i in range(R)
            ]
            tr = time_cudagraph(
                fns, warmup_eager=2, warmup_graph=2, iters=_effective_iters(iters, R, 3), rounds=3,
                cold_bytes=R * (w_unit + o_bytes), l2_bytes=l2_bytes, sample_telemetry=False,
            )
            candidates["deep_gemm_fp8"] = float(tr.us)
    except Exception as e:  # noqa: BLE001
        candidates_errors["deep_gemm_fp8"] = f"{type(e).__name__}: {str(e)[:300]}"

    if not candidates:
        return {"ref_best_us": None, "ref_best_name": None, "candidates": {}, "candidates_errors": candidates_errors}
    best_name = min(candidates, key=lambda k: candidates[k])
    return {
        "ref_best_us": round(candidates[best_name], 4),
        "ref_best_name": best_name,
        "candidates": {k: round(v, 4) for k, v in candidates.items()},
        "candidates_errors": candidates_errors,
    }


# ===========================================================================
# Parent ABBA Orchestrator (zero torch / zero CUDA context in parent!)
# ===========================================================================
_DEFAULT_EXPECTTEST_OVERLAY = "/home/aniya/fso-work/overlays/expecttest"


def _resolve_overlay_paths(overlay_arg: str | None = None) -> list[str]:
    """Return existing PYTHONPATH overlay directories (e.g. expecttest==0.3.0)."""
    candidates: list[str] = []
    if overlay_arg:
        for item in overlay_arg.split(os.pathsep):
            item = item.strip()
            if item:
                candidates.append(os.path.abspath(os.path.expanduser(item)))
    for default_p in (
        _DEFAULT_EXPECTTEST_OVERLAY,
        os.path.abspath(os.path.expanduser("~/fso-work/overlays/expecttest")),
    ):
        if default_p not in candidates:
            candidates.append(default_p)
    out: list[str] = []
    for p in candidates:
        if os.path.isdir(p) and p not in out:
            out.append(p)
    return out


def _build_child_env(
    fso_path: str | None,
    arch: str,
    gpu_uuid: str | None,
    overlays: list[str] | None = None,
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
    py_paths: list[str] = []
    if fso_path is not None:
        py_paths.append(os.path.abspath(fso_path))
    ov_list = overlays if overlays is not None else _resolve_overlay_paths(None)
    for ov in ov_list:
        if os.path.isdir(ov) and ov not in py_paths:
            py_paths.append(ov)
    if py_paths:
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
    else:
        env.pop("PYTHONPATH", None)
    if gpu_uuid is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if arch == "sm100":
        env["FSO_BENCH_WARM_MS"] = "300"
    return env


def _run_probe(
    fso_path: str,
    arch: str,
    gpu_uuid: str | None,
    calibrate: bool,
    overlays: list[str] | None = None,
) -> dict:
    env = _build_child_env(fso_path, arch, gpu_uuid, overlays=overlays)
    cmd = [sys.executable, os.path.abspath(__file__), "--probe"]
    if calibrate:
        cmd.append("--calibrate")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed ({fso_path}, rc={proc.returncode}): {(proc.stderr or '')[-500:]}")
    line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), None)
    if not line:
        raise RuntimeError(f"probe produced no JSON ({fso_path}): {(proc.stderr or '')[-500:]}")
    return json.loads(line)


def _run_worker_once(
    fso_path: str,
    arch: str,
    gpu_uuid: str | None,
    payload: dict,
    timeout_s: int,
    overlays: list[str] | None = None,
) -> dict:
    env = _build_child_env(fso_path, arch, gpu_uuid, overlays=overlays)
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker"],
        input=json.dumps(payload) + "\n",
        env=env, capture_output=True, text=True, timeout=timeout_s,
    )
    line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), "")
    if not line.startswith("{"):
        return {"error": (proc.stderr or f"rc={proc.returncode}")[-350:]}
    return json.loads(line)


def _run_ref_once(
    arch: str,
    gpu_uuid: str | None,
    payload: dict,
    timeout_s: int,
    overlays: list[str] | None = None,
) -> dict:
    env = _build_child_env(None, arch, gpu_uuid, overlays=overlays)
    err_detail = None
    try:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--ref-worker"],
            input=json.dumps(payload) + "\n",
            env=env, capture_output=True, text=True, timeout=timeout_s,
        )
        line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), "")
        if line.startswith("{"):
            return json.loads(line)
        err_detail = (proc.stderr or f"rc={proc.returncode}").strip()[-300:]
    except Exception as e:  # noqa: BLE001
        err_detail = f"{type(e).__name__}: {str(e)[:300]}"
    return {
        "ref_best_us": None,
        "ref_best_name": None,
        "candidates": {},
        "candidates_errors": {"ref_worker": err_detail} if err_detail else {},
    }


def _render_markdown(report: dict) -> str:
    meta = report["meta"]
    smry = report["summary"]
    L = [
        f"# Interleaved ABBA Pointwise Cliff Verification — `{meta['arch']}` ({meta['device']})",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Protocol**: {meta['rounds']} strict interleaved **A-B-B-A** isolated-subprocess rounds (`030 -> V2 -> V2 -> 030` = {2 * meta['rounds']} samples/arm)",
        f"- **Calibration**: `copy_floor_gbps = {meta['copy_floor_gbps']:.1f} GB/s`, "
        f"`empty_graph_floor_us = {meta['empty_graph_floor_us']:.3f} µs/node` (single={meta['launch_floor']['single_call_graph_us']:.2f} µs), "
        f"`L2 = {meta['l2_bytes']/(1024*1024):.1f} MiB`",
        f"- **0.3.0**: `{meta['provenance_030'].get('fso_commit')}` (`{meta['provenance_030'].get('fso_path')}`)",
        f"- **V2**: `{meta['provenance_v2'].get('fso_commit')}` (`{meta['provenance_v2'].get('fso_path')}`)",
        f"- **Lock**: `flock_used={meta['lock'].get('flock_used')}` (`{meta['lock'].get('lock_wrapper')}`)",
        f"- **Summary**: `{smry['total']}` points — **PASS={smry['PASS']}**, **TIE={smry['TIE']}**, **FAIL={smry['FAIL']}**, **ERROR={smry['ERROR']}** (L2-hot/sanity-alarm invalid={smry['invalid_l2_hot']})",
        "",
        "| Task | Point | 0.3.0 µs (CI95) | V2 µs (CI95) | Speedup | Floor µs | Accept Roof% | Metric | L2 | Diag SM / Live MFU | Verdict |",
        "|:---|:---|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|",
    ]
    for p in report["points"]:
        if p.get("verdict") == "ERROR":
            L.append(f"| `{p['task']}` | `{p['point_id']}` | ERR | ERR | — | — | — | — | — | — | **ERROR** ({str(p.get('error', ''))[:60]}) |")
            continue
        c0 = p["t030_ci95"]
        c2 = p["tv2_ci95"]
        s0 = f"{p['t030_us']:.2f} (±{c0['ci95_half']:.2f})" if c0.get("ci95_half") is not None else f"{p['t030_us']:.2f}"
        s2 = f"{p['tv2_us']:.2f} (±{c2['ci95_half']:.2f})" if c2.get("ci95_half") is not None else f"{p['tv2_us']:.2f}"
        fl = f"{p['theoretical_floor_us']:.2f}" if p.get("theoretical_floor_us") is not None else "—"
        rp = f"{p['acceptance_roofline_pct']:.1f}%" if p.get("acceptance_roofline_pct") is not None else "INVALID"
        l2_s = "HOT" if p.get("l2_hot") else ("ALARM" if p.get("sanity_alarm") else "COLD")
        sm_s = f"{p['live_sm_mhz']:.0f}" if p.get("live_sm_mhz") is not None else "—"
        lm_s = f"{p['mfu_live_pct']:.1f}%" if p.get("mfu_live_pct") is not None else "—"
        v = p["verdict"]
        v_s = f"**{v}**" if v == "FAIL" else v
        L.append(
            f"| `{p['task']}` | `{p['point_id']}` | {s0} | {s2} | **{p['speedup']:.3f}×** | "
            f"{fl} | {rp} | `{p.get('acceptance_roofline_metric', '')}` | {l2_s} | {sm_s} MHz / {lm_s} | {v_s} |"
        )

    fails = [p for p in report["points"] if p.get("verdict") in ("FAIL", "ERROR") or (isinstance(p.get("speedup"), (int, float)) and p["speedup"] < 1.0)]
    if fails:
        L.append("")
        L.append("## Confirmed `< 1.00×` / `FAIL` Cliffs (Sorted by Worst Speedup)")
        L.append("")
        fails_sorted = sorted(fails, key=lambda x: x.get("speedup") if isinstance(x.get("speedup"), (int, float)) else -1.0)
        for p in fails_sorted:
            sp = f"{p['speedup']:.3f}×" if isinstance(p.get("speedup"), (int, float)) else "ERR"
            L.append(
                f"- `{p['task']}` / `{p['point_id']}`: **{sp}** (`0.3.0={p.get('t030_us')} µs`, `V2={p.get('tv2_us')} µs`, "
                f"`verdict={p.get('verdict')}`, `reason={p.get('verdict_reason')}`)"
            )
    L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("sm90", "sm100", "sm120"), help="Target architecture")
    ap.add_argument("--tasks", default="all", help="'all' or comma-separated task IDs")
    ap.add_argument("--rounds", type=int, default=3, help="Number of interleaved A-B-B-A rounds (default: 3)")
    ap.add_argument("--fso-030", help="Path to 0.3.0 python/ directory")
    ap.add_argument("--fso-v2", help="Path to V2 python/ directory")
    ap.add_argument("--output-dir", help="Directory to write abba_<arch>.json and abba_<arch>.md")
    ap.add_argument("--gpu-uuid", default=None, help="Optional CUDA_VISIBLE_DEVICES UUID")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--inner-repeats", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--no-ref", action="store_true", help="Skip same-session cuBLASLt/DeepGEMM reference probe")
    ap.add_argument(
        "--overlay",
        default="~/fso-work/overlays/expecttest",
        help="PYTHONPATH overlay directory for comparator deps (default: ~/fso-work/overlays/expecttest)",
    )
    ap.add_argument("--list-tasks", action="store_true", help="List available tasks and points for --arch and exit")
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--calibrate", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--ref-worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.probe:
        import torch
        import fish_scales_ops as fso

        cap = torch.cuda.get_device_capability(0)
        spec = get_gpu_spec()
        fso_file = os.path.dirname(os.path.abspath(fso.__file__))
        res = {
            "device": torch.cuda.get_device_name(0),
            "sm_major": int(cap[0]),
            "sm_minor": int(cap[1]),
            "l2_bytes": int(spec.l2_bytes),
            "peak_dram_gbps": float(spec.peak_dram_gbps),
            "peak_fp8_tflops": float(spec.peak_fp8_tflops),
            "peak_bf16_tflops": float(spec.peak_bf16_tflops),
            "boost_clk_mhz": float(spec.boost_clk_mhz),
            "torch_version": str(torch.__version__),
            "fso_version": getattr(fso, "__version__", None),
            "fso_file": fso_file,
            "build_info": collect_fso_build_info(fso),
            "provenance": resolve_provenance(fso_file),
        }
        if args.calibrate:
            res["copy_floor_gbps"] = round(float(measure_copy_floor_gbps()), 2)
            res["launch_floor"] = measure_empty_graph_launch_floor_us()
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return

    if args.worker:
        payload = json.loads(sys.stdin.read())
        try:
            res = _dispatch_worker(payload)
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return

    if args.ref_worker:
        payload = json.loads(sys.stdin.read())
        try:
            res = _ref_gemm_worker(payload)
        except Exception as e:
            res = {
                "ref_best_us": None,
                "ref_best_name": None,
                "candidates": {},
                "candidates_errors": {"ref_worker": f"{type(e).__name__}: {str(e)[:200]}"},
                "error": f"{type(e).__name__}: {str(e)[:200]}",
            }
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        return

    if not args.arch:
        ap.error("--arch sm90|sm100|sm120 is required")

    catalog = build_task_catalog(args.arch)
    if args.list_tasks:
        total = 0
        for tid, pts in catalog.items():
            total += len(pts)
            print(f"{tid:<24s} ({len(pts):2d} points): {', '.join(p['id'] for p in pts[:4])}" + (" ..." if len(pts) > 4 else ""))
        print(f"Total tasks: {len(catalog)}, total points: {total}")
        return

    if not args.fso_030 or not args.fso_v2 or not args.output_dir:
        ap.error("--fso-030, --fso-v2, and --output-dir are required")

    if args.tasks == "all":
        selected_tasks = list(catalog.keys())
    else:
        selected_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        unknown = [t for t in selected_tasks if t not in catalog]
        if unknown:
            ap.error(f"Unknown task(s) for {args.arch}: {unknown}. Available: {list(catalog.keys())}")

    os.makedirs(args.output_dir, exist_ok=True)
    machine = ARCH_TO_MACHINE[args.arch]
    lock_info = detect_flock_context(machine)
    overlays = _resolve_overlay_paths(args.overlay)

    print(f"[abba:{args.arch}] Probing 0.3.0 & calibrating copy_floor + empty_graph_floor...", flush=True)
    probe_030 = _run_probe(args.fso_030, args.arch, args.gpu_uuid, calibrate=True, overlays=overlays)
    print(f"[abba:{args.arch}] Probing V2...", flush=True)
    probe_v2 = _run_probe(args.fso_v2, args.arch, args.gpu_uuid, calibrate=False, overlays=overlays)

    copy_floor_gbps = float(probe_030["copy_floor_gbps"])
    launch_floor = probe_030["launch_floor"]
    empty_multi_us = float(launch_floor["multi_call_per_node_us"])
    l2_bytes = int(probe_030["l2_bytes"])
    peak_dram_gbps = float(probe_030["peak_dram_gbps"])
    boost_clk_mhz = float(probe_030["boost_clk_mhz"])

    print(
        f"[abba:{args.arch}] Device: {probe_030['device']} (sm_{probe_030['sm_major']}{probe_030['sm_minor']})  "
        f"L2={l2_bytes/(1024*1024):.1f} MiB  copy_floor={copy_floor_gbps:.1f} GB/s  "
        f"empty_graph_floor={empty_multi_us:.3f} µs/node  rounds={args.rounds} (A-B-B-A)\n"
        f"[abba:{args.arch}] 0.3.0 commit={probe_030['provenance'].get('fso_commit')}  "
        f"V2 commit={probe_v2['provenance'].get('fso_commit')}",
        flush=True,
    )

    all_points: list[tuple[str, dict]] = [
        (tid, pt) for tid in selected_tasks for pt in catalog[tid]
    ]
    json_path = os.path.join(args.output_dir, f"abba_{args.arch}.json")
    md_path = os.path.join(args.output_dir, f"abba_{args.arch}.md")

    report: dict[str, Any] = {
        "meta": {
            "arch": args.arch,
            "machine": machine,
            "hostname": socket.gethostname(),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "cmdline": full_cmdline(),
            "lock": lock_info,
            "device": probe_030["device"],
            "sm": int(probe_030["sm_major"]) * 10 + int(probe_030["sm_minor"]),
            "l2_bytes": l2_bytes,
            "peak_dram_gbps": peak_dram_gbps,
            "peak_fp8_tflops": probe_030["peak_fp8_tflops"],
            "peak_bf16_tflops": probe_030["peak_bf16_tflops"],
            "boost_clk_mhz": boost_clk_mhz,
            "copy_floor_gbps": copy_floor_gbps,
            "launch_floor": launch_floor,
            "empty_graph_floor_us": empty_multi_us,
            "rounds": int(args.rounds),
            "abba_order": ["030", "v2", "v2", "030"],
            "tasks": selected_tasks,
            "provenance_030": {**probe_030["provenance"], "build_info": probe_030["build_info"], "fso_version": probe_030["fso_version"]},
            "provenance_v2": {**probe_v2["provenance"], "build_info": probe_v2["build_info"], "fso_version": probe_v2["fso_version"]},
        },
        "summary": {"total": 0, "PASS": 0, "TIE": 0, "FAIL": 0, "ERROR": 0, "invalid_l2_hot": 0},
        "points": [],
    }

    def _save():
        pts = report["points"]
        report["summary"] = {
            "total": len(pts),
            "PASS": sum(1 for x in pts if x.get("verdict") == "PASS"),
            "TIE": sum(1 for x in pts if x.get("verdict") == "TIE"),
            "FAIL": sum(1 for x in pts if x.get("verdict") == "FAIL"),
            "ERROR": sum(1 for x in pts if x.get("verdict") == "ERROR"),
            "invalid_l2_hot": sum(1 for x in pts if x.get("invalid_measurement")),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(_render_markdown(report))

    t0 = time.time()
    for idx, (tid, pt) in enumerate(all_points):
        pid = pt["id"]
        worker_payload = {
            "point": pt,
            "iters": args.iters,
            "inner_repeats": args.inner_repeats,
            "l2_bytes": l2_bytes,
        }
        samples_030: list[float] = []
        samples_v2: list[float] = []
        rounds_detail: list[dict] = []
        v2_live_sms: list[float] = []
        v2_powers: list[float] = []
        v2_temps: list[float] = []
        last_v2: dict | None = None
        last_030: dict | None = None
        err_msg: str | None = None

        for r_idx in range(args.rounds):
            r_vals: dict[str, float] = {}
            for slot_key, arm_lbl, fso_p in (
                ("a1", "030", args.fso_030),
                ("b1", "v2", args.fso_v2),
                ("b2", "v2", args.fso_v2),
                ("a2", "030", args.fso_030),
            ):
                res = _run_worker_once(fso_p, args.arch, args.gpu_uuid, worker_payload, args.timeout, overlays=overlays)
                if "us" not in res:
                    err_msg = f"round {r_idx+1} {arm_lbl}({slot_key}): {res.get('error', 'no timing')}"
                    break
                us_val = float(res["us"])
                r_vals[slot_key] = us_val
                if arm_lbl == "030":
                    samples_030.append(us_val)
                    last_030 = res
                else:
                    samples_v2.append(us_val)
                    last_v2 = res
                    if isinstance(res.get("live_sm_mhz"), (int, float)):
                        v2_live_sms.append(float(res["live_sm_mhz"]))
                    if isinstance(res.get("power_w"), (int, float)):
                        v2_powers.append(float(res["power_w"]))
                    if isinstance(res.get("temp_c"), (int, float)):
                        v2_temps.append(float(res["temp_c"]))
            if err_msg:
                break
            a_mean = 0.5 * (r_vals["a1"] + r_vals["a2"])
            b_mean = 0.5 * (r_vals["b1"] + r_vals["b2"])
            rounds_detail.append({
                "round": r_idx + 1,
                "order": ["030", "v2", "v2", "030"],
                "a1_us": round(r_vals["a1"], 4),
                "b1_us": round(r_vals["b1"], 4),
                "b2_us": round(r_vals["b2"], 4),
                "a2_us": round(r_vals["a2"], 4),
                "paired_speedup": round(a_mean / b_mean, 4) if b_mean > 0 else None,
            })

        if err_msg or not last_v2 or not last_030:
            rec = {
                "task": tid,
                "point_id": pid,
                "op_kind": pt["kind"],
                "params": pt,
                "verdict": "ERROR",
                "verdict_reason": err_msg or "missing_samples",
                "error": err_msg,
                "rounds_detail": rounds_detail,
            }
            report["points"].append(rec)
            _save()
            print(f"[{idx+1:2d}/{len(all_points)}] {tid:<22s} {pid:<34s} ERR: {err_msg}", flush=True)
            continue

        ci0 = compute_ci95(samples_030)
        ci2 = compute_ci95(samples_v2)
        t030_us = float(ci0["median"])
        tv2_us = float(ci2["median"])

        # Optional same-session cuBLASLt / DeepGEMM reference for compute-bound dense GEMMs
        ref_info = {"ref_best_us": None, "ref_best_name": None, "candidates": {}, "candidates_errors": {}}
        if (not args.no_ref) and pt["kind"] == "dense_gemm" and int(pt["M"]) >= 256:
            ref_info = _run_ref_once(args.arch, args.gpu_uuid, worker_payload, args.timeout, overlays=overlays)

        live_sm_med = round(statistics.median(v2_live_sms), 1) if v2_live_sms else None
        power_med = round(statistics.median(v2_powers), 1) if v2_powers else None
        temp_med = round(statistics.median(v2_temps), 1) if v2_temps else None

        roof = evaluate_roofline(
            tv2_us,
            flops=float(last_v2.get("flops") or 0.0),
            io_bytes=float(last_v2.get("io_bytes") or 0.0),
            peak_tflops=last_v2.get("peak_tflops"),
            boost_clk_mhz=boost_clk_mhz,
            live_sm_mhz=live_sm_med,
            copy_floor_gbps=copy_floor_gbps,
            peak_dram_gbps=peak_dram_gbps,
            empty_graph_floor_us=empty_multi_us,
            cold_bytes=int(last_v2.get("cold_bytes") or 0),
            l2_bytes=l2_bytes,
            ref_best_us=ref_info.get("ref_best_us"),
        )
        verd = evaluate_pointwise_verdict(
            t030_us,
            tv2_us,
            t030_ci95=(ci0["ci95_lo"], ci0["ci95_hi"]),
            tv2_ci95=(ci2["ci95_lo"], ci2["ci95_hi"]),
            acceptance_roofline_pct=roof["acceptance_roofline_pct"],
            regime=roof["regime"],
            l2_hot=roof["l2_hot"],
            physical_sanity_ok=roof["physical_sanity_ok"],
            sanity_alarm=roof["sanity_alarm"],
        )

        rec = {
            "task": tid,
            "point_id": pid,
            "op_kind": pt["kind"],
            "params": pt,
            "rounds_detail": rounds_detail,
            "samples_030_us": [round(x, 4) for x in samples_030],
            "samples_v2_us": [round(x, 4) for x in samples_v2],
            "t030_us": round(t030_us, 4),
            "t030_ci95": ci0,
            "tv2_us": round(tv2_us, 4),
            "tv2_ci95": ci2,
            "copy_floor_gbps": copy_floor_gbps,
            "empty_graph_floor_us": empty_multi_us,
            "rotations": int(last_v2.get("rotations") or 1),
            "cold_bytes": int(last_v2.get("cold_bytes") or 0),
            "l2_bytes": l2_bytes,
            "replay_ok": last_v2.get("replay_ok"),
            "ref_best_name": ref_info.get("ref_best_name"),
            "ref_candidates": ref_info.get("candidates"),
            "ref_candidates_errors": ref_info.get("candidates_errors") or {},
            "power_w": power_med,
            "temp_c": temp_med,
            **roof,
            **verd,
        }
        if "eager_cpu_submit_us" in last_v2:
            rec["v2_eager_cpu_submit_us"] = last_v2["eager_cpu_submit_us"]
            rec["030_eager_cpu_submit_us"] = last_030.get("eager_cpu_submit_us")

        report["points"].append(rec)
        _save()
        rp_s = f"{rec['acceptance_roofline_pct']:5.1f}%" if rec.get("acceptance_roofline_pct") is not None else "  N/A "
        l2_s = "HOT " if rec.get("l2_hot") else ("ALRM" if rec.get("sanity_alarm") else "COLD")
        print(
            f"[{idx+1:2d}/{len(all_points)}] {tid:<22s} {pid:<34s} "
            f"030={t030_us:7.2f} V2={tv2_us:7.2f} spd={rec['speedup']:5.3f}x "
            f"roof={rp_s} {l2_s} {rec['verdict']:<4s} ({time.time()-t0:.0f}s)",
            flush=True,
        )

    _save()
    s = report["summary"]
    print(
        f"\n[abba:{args.arch}] DONE in {time.time()-t0:.1f}s: "
        f"PASS={s['PASS']} TIE={s['TIE']} FAIL={s['FAIL']} ERROR={s['ERROR']} (invalid_l2_hot={s['invalid_l2_hot']})\n"
        f"  JSON: {json_path}\n  MD  : {md_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
