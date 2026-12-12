#!/usr/bin/env python3
"""Offline Keel dispatch test-vector exporter & round-trip verifier.

Exports a deterministic JSON contract bundle directly from `Backend.plan()` across
SM90 (H200), SM100/SM103 (B300), and SM120 (RTX 5090), including:
  - `kernel_abi`: per-arch AOT manifest kernel specs (`name`, `family`, `route_fields`,
    `workspace_formula`, `reg_cap`)
  - `tuning_table_sha256`: SHA-256 digests of `tuned/sm{90a,100,120a}.json`
  - `workspace_layout`: canonical scratch-buffer contracts per op family
  - `dispatch_test_vectors`: `(arch, sm_count, M, N, K, dtype, epilogue, pdl, weights_ready)`
    -> canonical `LaunchPlan` (`kernel_id`, `grid`, `cluster`, `tile`, `split_k`,
    `workspace`, `pdl`, `weights_ready`, `epilogue`, `extra`)
  - `attention_decode_vectors`: SM120 paged-decode split-K `LaunchPlan` + honest workspace vectors

Zero GPU required: runs purely on CPU for Keel CI Python<->C++ routing parity checks.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import sys
from typing import Any, Iterator

ROOT = pathlib.Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT / "python"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import fish_scales_ops as fso  # noqa: E402
from build import aot_build  # noqa: E402
from fish_scales_ops._core import config as cfg_mod  # noqa: E402
from fish_scales_ops._core.device_ctx import DeviceContext  # noqa: E402
from fish_scales_ops._core.plan import clear_plan_caches, epilogue_label  # noqa: E402
from fish_scales_ops._ops.attention.sm120 import DecodeSM120  # noqa: E402
from fish_scales_ops._ops.dense import sm90 as sm90_dense_mod  # noqa: E402
from fish_scales_ops._ops.dense.sm90 import DenseSM90  # noqa: E402
from fish_scales_ops._ops.dense.sm100 import DenseSM100  # noqa: E402
from fish_scales_ops._ops.dense.sm120 import DenseSM120  # noqa: E402

SCHEMA_VERSION = 1

_TUNED_PATHS: dict[str, pathlib.Path] = {
    "sm_90a": ROOT / "tuned" / "sm90a.json",
    "sm_100f": ROOT / "tuned" / "sm100.json",
    "sm_120a": ROOT / "tuned" / "sm120a.json",
}

_CANONICAL_CTXS: dict[str, DeviceContext] = {
    "sm_90a": DeviceContext(0, 9, 0, 132, 232448, "NVIDIA H200"),
    "sm_103a": DeviceContext(0, 10, 3, 148, 232448, "NVIDIA B300"),
    "sm_120a": DeviceContext(0, 12, 0, 170, 101376, "NVIDIA GeForce RTX 5090"),
}


@contextlib.contextmanager
def _clean_routing_env(*, pdl: bool) -> Iterator[None]:
    """Deterministically set routing env vars (forcing clean default knobs + explicit PDL)."""
    keys = (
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
    )
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        if not pdl:
            os.environ["FSO_DISABLE_PDL"] = "1"
        cfg_mod._CFG = None
        sm90_dense_mod._SPLITK_MODE_RESOLVED = None
        sm90_dense_mod._SPLITK_S_RESOLVED = None
        sm90_dense_mod._SWIGLU_TRIGGER_RESOLVED = None
        clear_plan_caches()
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        cfg_mod._CFG = None
        sm90_dense_mod._SPLITK_MODE_RESOLVED = None
        sm90_dense_mod._SPLITK_S_RESOLVED = None
        sm90_dense_mod._SWIGLU_TRIGGER_RESOLVED = None
        clear_plan_caches()


def _collect_tuning_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for arch, path in sorted(_TUNED_PATHS.items()):
        out[arch] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _collect_kernel_abi() -> dict[str, list[dict[str, Any]]]:
    abi: dict[str, list[dict[str, Any]]] = {}
    for arch in ("sm_90a", "sm_100f", "sm_120a"):
        specs = sorted(aot_build._load_arch_kernels(arch), key=lambda s: s.name)
        abi[arch] = [
            {
                "name": s.name,
                "family": s.family,
                "tuning_family": s.tuning_family,
                "route_fields": list(s.route_fields),
                "workspace_formula": s.workspace_formula,
                "reg_cap": int(s.reg_cap),
            }
            for s in specs
        ]
    return abi


def _workspace_layout_contracts() -> dict[str, dict[str, Any]]:
    return {
        "dense_sm90": {
            "global_scratch_bytes": "0 (in-cluster DSMEM split-K reduction)",
            "alignment": 256,
            "needs_zero_init": False,
            "self_resetting": True,
            "allow_concurrent_reuse": True,
        },
        "dense_sm100": {
            "global_scratch_bytes": "0 (in-cluster DSMEM split-K reduction)",
            "alignment": 256,
            "needs_zero_init": False,
            "self_resetting": True,
            "allow_concurrent_reuse": True,
        },
        "dense_sm120_splitk_fp32": {
            "global_scratch_bytes": "split_k * M * N * 4",
            "alignment": 256,
            "needs_zero_init": False,
            "self_resetting": True,
            "allow_concurrent_reuse": True,
        },
        "dense_sm120_splitk_bf16p": {
            "global_scratch_bytes": "split_k * M * N * 2",
            "alignment": 256,
            "needs_zero_init": False,
            "self_resetting": True,
            "allow_concurrent_reuse": True,
        },
        "dense_sm120_hybrid_streamk": {
            "global_scratch_bytes": "grid_x * (131072 if tile_m == 256 else 65536)",
            "alignment": 256,
            "needs_zero_init": False,
            "self_resetting": True,
            "allow_concurrent_reuse": False,
        },
        "attention_sm120_decode_paged": {
            "global_scratch_bytes": "(B * H_q * (num_splits * (D + 2) + 1) * 4) if num_splits > 1 else 0",
            "regions": [
                {"name": "m_partial", "dtype": "float32", "shape": "[B, H_q, num_splits]"},
                {"name": "l_partial", "dtype": "float32", "shape": "[B, H_q, num_splits]"},
                {"name": "o_partial", "dtype": "float32", "shape": "[B, H_q, num_splits, D]"},
                {"name": "sync_counter", "dtype": "int32", "shape": "[B, H_q]", "zero_init": True},
            ],
            "alignment": 256,
            "needs_zero_init": True,
            "self_resetting": True,
            "allow_concurrent_reuse": False,
        },
        "attention_sm120_decode_paged_dynamic": {
            "global_scratch_bytes": "(max_ctas * 4 + 4 + H_q * partial_stride * (D + 2) + max(1, B) * H_q) * 4",
            "regions": [
                {"name": "work_table", "dtype": "int32", "shape": "[max_ctas, 4]", "zero_init": True},
                {"name": "plan_header", "dtype": "int32", "shape": "[4]", "zero_init": True},
                {"name": "m_partial", "dtype": "float32", "shape": "[H_q, partial_stride]"},
                {"name": "l_partial", "dtype": "float32", "shape": "[H_q, partial_stride]"},
                {"name": "o_partial", "dtype": "float32", "shape": "[H_q, partial_stride, D]"},
                {"name": "sync_counter", "dtype": "int32", "shape": "[max(1, B), H_q]", "zero_init": True},
            ],
            "alignment": 256,
            "needs_zero_init": True,
            "self_resetting": True,
            "allow_concurrent_reuse": False,
        },
    }


def _dense_backend_for_ctx(ctx: DeviceContext):
    if ctx.sm_major == 9:
        return DenseSM90(ctx)
    if ctx.sm_major == 10:
        return DenseSM100(ctx)
    if ctx.sm_major == 12:
        return DenseSM120(ctx)
    raise ValueError(f"Unsupported arch major {ctx.sm_major}")


def _build_dense_requests() -> list[dict[str, Any]]:
    reqs: list[dict[str, Any]] = []

    # --- SM90 (H200, 132 SMs) ---
    sm90_shapes = (
        (1, 2048, 4096),
        (4, 2560, 4096),
        (16, 4096, 4096),
        (32, 6144, 2560),
        (64, 2048, 4096),
        (96, 2560, 4096),
        (128, 6144, 2560),
        (256, 2560, 4096),
        (533, 5120, 1280),
        (1024, 4096, 4096),
        (2048, 2560, 9728),
        (4096, 8192, 4096),
    )
    sm90_epis = (
        (False, False, 0),
        (True, False, 0),
        (True, False, 1),
        (True, True, 1),
    )
    for M, N, K in sm90_shapes:
        for has_bias, has_res, act_code in sm90_epis:
            for pdl in (True, False):
                if not pdl and (has_bias or has_res or act_code):
                    continue
                reqs.append(
                    {
                        "arch": "sm_90a",
                        "sm_major": 9,
                        "sm_minor": 0,
                        "sm_count": 132,
                        "M": M,
                        "N": N,
                        "K": K,
                        "dtype": "bsfp8",
                        "bf16x": False,
                        "has_bias": has_bias,
                        "has_res": has_res,
                        "act_code": act_code,
                        "quantized": False,
                        "pdl": pdl,
                        "weights_ready": True,
                    }
                )

    # --- SM100 / SM103 (B300, 148 SMs) ---
    sm100_shapes = (
        (1, 2048, 4096),    # Reproduced B300 _sm100_dispatch bug cell -> sm100_sk_128x8_s4_id
        (4, 2048, 4096),
        (8, 2560, 4096),
        (16, 2048, 1024),
        (16, 192, 1024),    # Non-128-multiple N -> peak_128x64
        (32, 4096, 4096),
        (64, 4096, 2048),
        (128, 2560, 4096),
        (160, 6144, 2560),  # R1 identity route fix cell
        (256, 9216, 2048),  # R7 single cell
        (512, 2048, 1024),
        (1024, 4096, 4096),
        (2048, 2560, 9728), # R6 route fix cell
        (4096, 2560, 4096), # R7 single cell
        (4096, 2560, 9728), # R7 single cell
        (8192, 8192, 4096), # Large CLC / swizzle
    )
    sm100_epis = (
        (False, False, 0, False),
        (True, False, 0, False),
        (True, True, 0, False),
        (True, True, 1, False),
        (False, False, 0, True),
        (True, False, 1, True),
    )
    for M, N, K in sm100_shapes:
        for has_bias, has_res, act_code, quantized in sm100_epis:
            if quantized and (N % 128 != 0):
                continue
            for pdl in (True, False):
                if not pdl and (has_bias or has_res or act_code):
                    continue
                for weights_ready in (True, False):
                    if not weights_ready and (not pdl or has_bias or has_res or act_code):
                        continue
                    reqs.append(
                        {
                            "arch": "sm_103a",
                            "sm_major": 10,
                            "sm_minor": 3,
                            "sm_count": 148,
                            "M": M,
                            "N": N,
                            "K": K,
                            "dtype": "mxfp8",
                            "bf16x": False,
                            "has_bias": has_bias,
                            "has_res": has_res,
                            "act_code": act_code,
                            "quantized": quantized,
                            "pdl": pdl,
                            "weights_ready": weights_ready,
                        }
                    )

    # --- SM120 (RTX 5090, 170 SMs) ---
    sm120_mxfp8_shapes = (
        (1, 2048, 4096),
        (1, 2560, 4096),
        (4, 4096, 1024),
        (16, 2048, 2048),
        # Short MXFP8 DP. Cover both sides of the two-CTA/SM wave and both output modes.
        (32, 18432, 2560),
        (33, 11008, 128),
        (40, 12416, 2560),
        (48, 18432, 2560),
        (48, 9216, 2560),
        (56, 10240, 2560),
        (56, 10880, 2560),
        (56, 12416, 2560),
        (63, 21760, 8192),
        (63, 21888, 2560),
        (64, 18432, 2560),
        (32, 2560, 4096),
        (64, 2560, 4096),
        (78, 5120, 1280),
        (128, 2560, 4096),
        (160, 9728, 2560),
        (192, 12288, 2048),
        (256, 2560, 9728),
        (533, 5120, 1280),
        (1024, 4096, 4096),
        (2048, 2560, 9728),
        (4096, 4096, 4096),
    )
    for M, N, K in sm120_mxfp8_shapes:
        for bf16x, quantized, weights_ready in (
            (False, False, True),
            (False, False, False),
            (True, False, True),
            (False, True, True),
        ):
            for pdl in (True, False):
                if not pdl and (bf16x or quantized or not weights_ready):
                    continue
                reqs.append(
                    {
                        "arch": "sm_120a",
                        "sm_major": 12,
                        "sm_minor": 0,
                        "sm_count": 170,
                        "M": M,
                        "N": N,
                        "K": K,
                        "dtype": "mxfp8",
                        "bf16x": bf16x,
                        "has_bias": False,
                        "has_res": False,
                        "act_code": 0,
                        "quantized": quantized,
                        "pdl": pdl,
                        "weights_ready": weights_ready,
                    }
                )
    for M, N, K in ((16, 2048, 4096), (64, 2560, 9728), (512, 4096, 4096), (2048, 4096, 4096)):
        reqs.append(
            {
                "arch": "sm_120a",
                "sm_major": 12,
                "sm_minor": 0,
                "sm_count": 170,
                "M": M,
                "N": N,
                "K": K,
                "dtype": "bsfp8",
                "bf16x": False,
                "has_bias": False,
                "has_res": False,
                "act_code": 0,
                "quantized": False,
                "pdl": True,
                "weights_ready": True,
            }
        )
    reqs.append(
        {
            "arch": "sm_120a",
            "sm_major": 12,
            "sm_minor": 0,
            "sm_count": 170,
            "M": 128,
            "N": 2048,
            "K": 2048,
            "dtype": "bf16",
            "bf16x": False,
            "has_bias": False,
            "has_res": False,
            "act_code": 0,
            "quantized": False,
            "pdl": True,
            "weights_ready": True,
        }
    )
    return reqs


def _build_attention_decode_requests() -> list[dict[str, Any]]:
    reqs: list[dict[str, Any]] = []
    for D in (32, 64, 128, 256):
        for B, H_q, H_kv, max_blocks in (
            (1, 32, 8, 64),
            (1, 16, 2, 256),
            (4, 32, 8, 128),
            (16, 32, 8, 256),   # work_units=128 >= 0.75*170 -> split_k=1 -> workspace=0
            (64, 16, 4, 128),
        ):
            reqs.append(
                {
                    "arch": "sm_120a",
                    "sm_major": 12,
                    "sm_minor": 0,
                    "sm_count": 170,
                    "B": B,
                    "H_q": H_q,
                    "H_kv": H_kv,
                    "D": D,
                    "max_blocks": max_blocks,
                    "kv_split_k": None,
                    "page_size": 32,
                    "dynamic_split": False,
                    "max_ctas": None,
                    "pdl": True,
                }
            )
        for B, H_q, H_kv, max_blocks, max_ctas in (
            (4, 32, 8, 128, None),
            (16, 32, 2, 256, 340),
        ):
            reqs.append(
                {
                    "arch": "sm_120a",
                    "sm_major": 12,
                    "sm_minor": 0,
                    "sm_count": 170,
                    "B": B,
                    "H_q": H_q,
                    "H_kv": H_kv,
                    "D": D,
                    "max_blocks": max_blocks,
                    "kv_split_k": None,
                    "page_size": 32,
                    "dynamic_split": True,
                    "max_ctas": max_ctas,
                    "pdl": True,
                }
            )
    return reqs


def _eval_dense_request(req: dict[str, Any]) -> dict[str, Any]:
    ctx = DeviceContext(0, int(req["sm_major"]), int(req["sm_minor"]), int(req["sm_count"]), 232448, req["arch"])
    backend = _dense_backend_for_ctx(ctx)
    with _clean_routing_env(pdl=bool(req["pdl"])):
        lp = backend.plan(
            int(req["M"]),
            int(req["N"]),
            int(req["K"]),
            dtype=str(req["dtype"]),
            has_bias=bool(req["has_bias"]),
            has_res=bool(req["has_res"]),
            act_code=int(req["act_code"]),
            quantized=bool(req["quantized"]),
            bf16x=bool(req["bf16x"]),
            weights_ready=bool(req["weights_ready"]),
        )
    return lp.to_vector_dict()


def _eval_attn_decode_request(req: dict[str, Any]) -> dict[str, Any]:
    ctx = DeviceContext(0, int(req["sm_major"]), int(req["sm_minor"]), int(req["sm_count"]), 101376, req["arch"])
    dec = DecodeSM120(ctx)
    with _clean_routing_env(pdl=bool(req["pdl"])):
        lp = dec.plan(
            int(req["B"]),
            int(req["H_q"]),
            int(req["H_kv"]),
            int(req["D"]),
            max_blocks=req["max_blocks"],
            kv_split_k=req["kv_split_k"],
            page_size=int(req["page_size"]),
            dynamic_split=bool(req.get("dynamic_split", False)),
            max_ctas=req.get("max_ctas"),
        )
    return lp.to_vector_dict()


def export_bundle() -> dict[str, Any]:
    """Generate the complete deterministic Keel dispatch test-vector JSON bundle."""
    dense_vectors: list[dict[str, Any]] = []
    for req in _build_dense_requests():
        req_with_epi = dict(req)
        req_with_epi["epilogue"] = epilogue_label(
            req["has_bias"], req["has_res"], req["act_code"], quantized=req["quantized"]
        )
        dense_vectors.append({"request": req_with_epi, "expected": _eval_dense_request(req)})

    attn_vectors: list[dict[str, Any]] = []
    for req in _build_attention_decode_requests():
        attn_vectors.append({"request": dict(req), "expected": _eval_attn_decode_request(req)})

    return {
        "schema_version": SCHEMA_VERSION,
        "fso_version": str(fso.__version__),
        "tuning_table_sha256": _collect_tuning_hashes(),
        "kernel_abi": _collect_kernel_abi(),
        "workspace_layout": _workspace_layout_contracts(),
        "dispatch_test_vectors": dense_vectors,
        "attention_decode_vectors": attn_vectors,
    }


def verify_bundle(bundle: dict[str, Any]) -> tuple[int, list[str]]:
    """Verify every vector and hash in `bundle` against live `Backend.plan()`.

    Returns `(total_checked, errors)`.
    """
    errors: list[str] = []
    if bundle.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version mismatch: got {bundle.get('schema_version')!r}, expected {SCHEMA_VERSION}")

    live_hashes = _collect_tuning_hashes()
    if bundle.get("tuning_table_sha256") != live_hashes:
        errors.append(f"tuning_table_sha256 mismatch: bundle={bundle.get('tuning_table_sha256')} live={live_hashes}")

    checked = 0
    for idx, entry in enumerate(bundle.get("dispatch_test_vectors", [])):
        checked += 1
        got = _eval_dense_request(entry["request"])
        exp = entry["expected"]
        if got != exp:
            errors.append(f"dense vector #{idx} ({entry['request']}): got {got} != expected {exp}")

    for idx, entry in enumerate(bundle.get("attention_decode_vectors", [])):
        checked += 1
        got = _eval_attn_decode_request(entry["request"])
        exp = entry["expected"]
        if got != exp:
            errors.append(f"attn decode vector #{idx} ({entry['request']}): got {got} != expected {exp}")

    return checked, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export or verify Keel offline dispatch test vectors.")
    parser.add_argument("-o", "--output", type=pathlib.Path, help="Output JSON bundle path")
    parser.add_argument(
        "--verify",
        nargs="?",
        const=pathlib.Path("-"),
        default=None,
        type=pathlib.Path,
        help="Verify an existing JSON bundle (or freshly exported self-roundtrip if no path given) against live Backend.plan()",
    )
    args = parser.parse_args(argv)

    if args.verify is not None:
        if str(args.verify) == "-":
            bundle = json.loads(json.dumps(export_bundle()))
        else:
            bundle = json.loads(args.verify.read_text(encoding="utf-8"))
        checked, errors = verify_bundle(bundle)
        if errors:
            for e in errors[:20]:
                print(f"FAIL: {e}", file=sys.stderr)
            print(f"Verification failed: {len(errors)} mismatches across {checked} vectors", file=sys.stderr)
            return 1
        print(f"VERIFY_OK: {checked}/{checked} vectors matched live Backend.plan() 100%")
        return 0

    bundle = export_bundle()
    payload = json.dumps(bundle, indent=2, sort_keys=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(
            f"EXPORT_OK: wrote {len(bundle['dispatch_test_vectors'])} dense + "
            f"{len(bundle['attention_decode_vectors'])} attn decode vectors to {args.output}"
        )
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
