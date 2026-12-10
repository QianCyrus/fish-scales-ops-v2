#!/usr/bin/env python3
"""Head-to-head A/B runner for all FSO V1 (0.3.0) operator benchmarks vs FSO V2.

Runs ONLY pure operator benchmarks (no serving inference engines) with exact V1
workloads, shapes, seeds, Cold-L2 rotation, and CUDA-Graph timing, in isolated
subprocesses on the exact same GPU card for both 0.3.0 and V2.

Usage:
    python3 bench/run_v1_ab_suite.py \
        --machine h200 \
        --gpu-uuid GPU-5196f71e-adba-60e9-42b8-2b24cac33e76 \
        --fso-030-path /home/aniya/fish-scales-ops/python \
        --fso-v2-path /home/aniya/fish-scales-ops-v2/python \
        --out /tmp/fso_v1_ab
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _bench_common import (  # noqa: E402
    detect_flock_context,
    full_cmdline,
    resolve_provenance,
)

GEMM = os.path.join(HERE, "gemm", "python")
ATTN = os.path.join(HERE, "attention")


def _probe_arm_metadata(fso_path: str, gpu_uuid: str) -> dict:
    """Collect provenance + build_info for an FSO tree via isolated subprocess (zero CUDA in parent)."""
    abs_path = os.path.abspath(fso_path)
    prov = resolve_provenance(abs_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
    env["PYTHONPATH"] = abs_path
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import json, os, torch, fish_scales_ops as fso\n"
        "fn = getattr(fso, 'build_info', None)\n"
        "bi = fn() if callable(fn) else None\n"
        "print(json.dumps({\n"
        "  'fso_version': getattr(fso, '__version__', None),\n"
        "  'fso_file': os.path.dirname(os.path.abspath(fso.__file__)),\n"
        "  'build_info': bi if isinstance(bi, (dict, list, str, int, float, bool)) or bi is None else str(bi),\n"
        "  'torch_version': str(torch.__version__),\n"
        "}))\n"
    )
    meta: dict = {
        "fso_version": None,
        "fso_file": None,
        "build_info": None,
        "torch_version": None,
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env, capture_output=True, text=True, timeout=120,
        )
        line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), None)
        if line:
            meta.update(json.loads(line))
        elif proc.returncode != 0:
            meta["probe_error"] = (proc.stderr or f"rc={proc.returncode}")[-300:]
    except Exception as e:  # noqa: BLE001
        meta["probe_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return {**prov, **meta}


def get_steps(machine: str) -> list[dict]:
    """Exact V1 FSO-only operator benchmark steps per machine (zero inference engines)."""
    sm = {"h200": 90, "b300": 100, "5090": 120}[machine]
    steps: list[dict] = []

    # 1. Dense GEMM (Family A + Cubic, Family B, Family C)
    dense_py = os.path.join(GEMM, "bench_qwen3_4b_mlp.py")
    steps.extend([
        {"name": "dense_A", "script": dense_py,
         "args": ["--run", "--family", "qwen3-4b", "--skip-smm"],
         "out": f"gemm_sm{sm}_qwen3_4b.jsonl"},
        {"name": "dense_B", "script": dense_py,
         "args": ["--run", "--family", "qwen3-30a3", "--skip-smm"],
         "out": f"gemm_sm{sm}_qwen3_30a3_dense.jsonl"},
        {"name": "dense_C", "script": dense_py,
         "args": ["--run", "--family", "qwen3.5-35a3", "--skip-smm"],
         "out": f"gemm_sm{sm}_qwen3_35a3_dense.jsonl"},
    ])

    # 2. Dense MLP Forward (Qwen3-4B SwiGLU block: FSO dtypes + bf16 ref only)
    mlp_py = os.path.join(GEMM, "bench_qwen3_4b_mlp_forward.py")
    mlp_dtypes = "bf16,bsfp8" if machine == "h200" else "bf16,bsfp8,mxfp8"
    steps.append({
        "name": "mlp_fwd", "script": mlp_py,
        "args": ["--run", "--dtypes", mlp_dtypes],
        "out": f"gemm_sm{sm}_qwen3_4b_mlp_fwd.jsonl",
    })

    # 3. Issue #12 Dense Serving Projections & Epilogues (--roles covers fso_today, fso_epi, fso_epi_2b, fso_q_2b, fso_quant)
    i12_py = os.path.join(GEMM, "bench_issue12_dense.py")
    i12_args = ["--run", "--roles", "--machine", machine]
    if machine == "5090":
        i12_args += ["--llm-tp", "2"]
    else:
        i12_args += ["--llm-tp", "1"]
    steps.append({
        "name": "issue12_roles", "script": i12_py,
        "args": i12_args,
        "out": f"issue12_roles_{machine}.jsonl",
    })

    # 4. MoE Grouped GEMM + Full MoE Layer (all 9 official FSO suites)
    moe_b = os.path.join(GEMM, "bench_moe_qwen3_30a3.py")
    moe_c = os.path.join(GEMM, "bench_moe_qwen3_35a3.py")
    if machine == "h200":
        layer_impl = "fso_bsfp8_layer"
        uni_impl = "fso_bsfp8_layer"
        shared_impl = "fso_bsfp8_layer_shared"
    else:
        layer_impl = "fso_mxfp8_layer"
        uni_impl = "fso_mxfp8_grouped,fso_mxfp8_layer"
        shared_impl = "fso_mxfp8_layer_shared"

    steps.extend([
        {"name": "moe_30a3", "script": moe_b,
         "args": ["--run", "--impls", uni_impl],
         "out": f"perf_moe_qwen3_30a3_{machine}.jsonl"},
        {"name": "moe_35a3", "script": moe_c,
         "args": ["--run", "--impls", uni_impl],
         "out": f"perf_moe_qwen3_35a3_{machine}.jsonl"},
        {"name": "moe_35a3_shared", "script": moe_c,
         "args": ["--run", "--impls", shared_impl],
         "out": f"perf_moe_qwen3_35a3_shared_{machine}.jsonl"},
        {"name": "moe_skew_30a3", "script": moe_b,
         "args": ["--run", "--routing", "skew", "--impls", layer_impl],
         "out": f"perf_moe_qwen3_30a3_skew_{machine}.jsonl"},
        {"name": "moe_skew_35a3", "script": moe_c,
         "args": ["--run", "--routing", "skew", "--impls", layer_impl],
         "out": f"perf_moe_qwen3_35a3_skew_{machine}.jsonl"},
        {"name": "moe_padded_30a3", "script": moe_b,
         "args": ["--run", "--routing", "padded", "--impls", layer_impl],
         "out": f"perf_moe_qwen3_30a3_padded_{machine}.jsonl"},
        {"name": "moe_padded_35a3", "script": moe_c,
         "args": ["--run", "--routing", "padded", "--impls", layer_impl],
         "out": f"perf_moe_qwen3_35a3_padded_{machine}.jsonl"},
        {"name": "moe_ep2_30a3", "script": moe_b,
         "args": ["--run", "--routing", "ep", "--ep-size", "2", "--impls", layer_impl],
         "out": f"perf_moe_qwen3_30a3_ep2_{machine}.jsonl"},
        {"name": "moe_ep2_35a3", "script": moe_c,
         "args": ["--run", "--routing", "ep", "--ep-size", "2", "--impls", layer_impl],
         "out": f"perf_moe_qwen3_35a3_ep2_{machine}.jsonl"},
    ])

    # 5. Standalone Quantization & Router TopK
    quant_py = os.path.join(HERE, "bench_quant_v1.py")
    steps.append({
        "name": "quant", "script": quant_py,
        "args": ["--run"],
        "out": f"quant_{machine}.jsonl",
    })

    # 6. MXFP8 Attention (RTX 5090 sm_120 only)
    if machine == "5090":
        attn_ql = os.path.join(ATTN, "bench_qwen3_llama3.py")
        attn_ext = os.path.join(ATTN, "bench_extend_vs_flashinfer.py")
        attn_dec = os.path.join(ATTN, "bench_decode_table_5090.py")
        steps.extend([
            {"name": "attn_causal_and_decode", "script": attn_ql,
             "args": ["--mode", "both"],
             "out": "attn_qwen3_llama3_causal_decode_5090.jsonl"},
            {"name": "attn_noncausal_prefill", "script": attn_ql,
             "args": ["--mode", "prefill", "--non-causal"],
             "out": "attn_qwen3_llama3_noncausal_5090.jsonl"},
            {"name": "attn_extend_paged", "script": attn_ext,
             "args": ["--no-flashinfer", "--page-size", "32"],
             "out": "attn_extend_paged_5090.jsonl"},
            {"name": "attn_decode_table_5090", "script": attn_dec,
             "args": [],
             "out": "attn_decode_table_5090.jsonl"},
        ])

    # 7. CUPTI per-kernel breakdown (PDL on vs FSO_DISABLE_PDL=1): Audio Tower 32L + Qwen3.5-35B-A3B 40L
    cupti_py = os.path.join(HERE, "bench_cupti_breakdown.py")
    steps.append({
        "name": "cupti_breakdown",
        "script": cupti_py,
        "args": ["--machine", machine, "--llm-tp", "1"],
        "out": f"cupti_breakdown_{machine}.json",
    })

    return steps


def _run_step(step: dict, arm: str, fso_path: str, gpu_uuid: str, machine: str, out_dir: str, log_dir: str) -> dict:
    out_path = os.path.join(out_dir, step["out"])
    log_path = os.path.join(log_dir, f"{arm}_{step['name']}.log")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
    py_paths = [os.path.abspath(fso_path)]
    for ov in ("/home/aniya/fso-work/overlays/expecttest", os.path.abspath(os.path.expanduser("~/fso-work/overlays/expecttest"))):
        if os.path.isdir(ov) and ov not in py_paths:
            py_paths.append(ov)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if machine == "b300":
        env["FSO_BENCH_WARM_MS"] = "300"

    cmd = [sys.executable, step["script"]] + step["args"] + ["--out", out_path]
    t0 = time.time()
    ts_start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    print(f"[{ts_start}] [{machine}] [{arm}] START {step['name']} -> {out_path}", flush=True)
    with open(log_path, "w") as lf:
        lf.write(f"# CMD: {' '.join(cmd)}\n# PYTHONPATH={env['PYTHONPATH']}\n# GPU={gpu_uuid}\n\n")
        lf.flush()
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = time.time() - t0
    ts_end = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    print(f"[{ts_end}] [{machine}] [{arm}] DONE  {step['name']} rc={proc.returncode} ({elapsed:.1f}s)", flush=True)
    return {
        "step": step["name"],
        "arm": arm,
        "rc": proc.returncode,
        "elapsed_s": round(elapsed, 2),
        "cmd": " ".join(shlex.quote(x) for x in cmd),
        "out": out_path,
        "log": log_path,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", choices=("h200", "b300", "5090"), required=True)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--fso-030-path", required=True)
    ap.add_argument("--fso-v2-path", required=True)
    ap.add_argument("--out", required=True, help="Output directory for this machine's A/B run")
    ap.add_argument("--steps", default=None, help="Comma-separated subset of step names to run")
    ap.add_argument("--arms", default="030,v2", help="Which arms to run (default: 030,v2)")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dir_030 = os.path.join(args.out, "030")
    dir_v2 = os.path.join(args.out, "v2")
    log_dir = os.path.join(args.out, "logs")
    for d in (dir_030, dir_v2, log_dir):
        os.makedirs(d, exist_ok=True)

    lock_info = detect_flock_context(args.machine)
    prov_030 = _probe_arm_metadata(args.fso_030_path, args.gpu_uuid)
    prov_v2 = _probe_arm_metadata(args.fso_v2_path, args.gpu_uuid)
    ts_start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    manifest_path = os.path.join(args.out, "ab_manifest.json")

    def _write_manifest(runs_list: list[dict], parity_only: bool = False):
        failed = [r for r in runs_list if r["rc"] != 0]
        with open(manifest_path, "w") as f:
            json.dump({
                "machine": args.machine,
                "hostname": socket.gethostname(),
                "timestamp_utc": ts_start,
                "gpu_uuid": args.gpu_uuid,
                "cmdline": full_cmdline(),
                "lock": lock_info,
                "fso_030_path": os.path.abspath(args.fso_030_path),
                "fso_v2_path": os.path.abspath(args.fso_v2_path),
                "provenance": {
                    "030": prov_030,
                    "v2": prov_v2,
                },
                "parity_only": parity_only,
                "failed_count": len(failed),
                "runs": runs_list,
            }, f, indent=2)
        return failed

    print(
        f"[{args.machine}] Provenance 0.3.0: commit={prov_030.get('fso_commit')} "
        f"so_count={len(prov_030.get('so_sha256') or {})} build_info={prov_030.get('build_info')}\n"
        f"[{args.machine}] Provenance V2   : commit={prov_v2.get('fso_commit')} "
        f"so_count={len(prov_v2.get('so_sha256') or {})} build_info={prov_v2.get('build_info')}\n"
        f"[{args.machine}] Lock context    : flock_used={lock_info.get('flock_used')} "
        f"wrapper={lock_info.get('lock_wrapper')}",
        flush=True,
    )

    # Step 0: Correctness parity FIRST
    if not args.skip_parity:
        parity_out = os.path.join(args.out, "parity.json")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
        env.pop("PYTHONPATH", None)
        env["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = [
            sys.executable, os.path.join(HERE, "verify_parity_030_vs_v2.py"),
            "--fso-030-path", os.path.abspath(args.fso_030_path),
            "--fso-v2-path", os.path.abspath(args.fso_v2_path),
            "--out", parity_out,
        ]
        print(f"[{args.machine}] Running correctness parity gate (0.3.0 vs V2)...", flush=True)
        with open(os.path.join(log_dir, "parity.log"), "w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        with open(os.path.join(log_dir, "parity.log")) as lf:
            print(lf.read(), flush=True)
        if proc.returncode != 0:
            _write_manifest([], parity_only=args.parity_only)
            print(f"[{args.machine}] PARITY GATE FAILED (rc={proc.returncode})! Stopping.", file=sys.stderr)
            sys.exit(proc.returncode)
        if args.parity_only:
            _write_manifest([], parity_only=True)
            return

    steps = get_steps(args.machine)
    if args.steps:
        want = set(args.steps.split(","))
        unknown = want - {s["name"] for s in steps}
        if unknown:
            ap.error(f"Unknown steps for {args.machine}: {sorted(unknown)}")
        steps = [s for s in steps if s["name"] in want]

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_cfg = {
        "030": (args.fso_030_path, dir_030),
        "v2": (args.fso_v2_path, dir_v2),
    }

    summary = []
    # Run each step back-to-back (0.3.0 immediately followed by V2) to minimize any thermal/clock drift!
    for step in steps:
        for arm in arms:
            fso_path, out_dir = arm_cfg[arm]
            rec = _run_step(step, arm, fso_path, args.gpu_uuid, args.machine, out_dir, log_dir)
            summary.append(rec)

    failed_runs = _write_manifest(summary, parity_only=False)
    print(f"[{args.machine}] All steps finished. Manifest: {manifest_path}", flush=True)
    if failed_runs:
        print(
            f"\n[{args.machine}] WARNING: {len(failed_runs)}/{len(summary)} step(s) exited with non-zero rc:",
            file=sys.stderr, flush=True,
        )
        for fr in failed_runs:
            print(
                f"  - step={fr['step']} arm={fr['arm']} rc={fr['rc']} log={fr['log']}",
                file=sys.stderr, flush=True,
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
