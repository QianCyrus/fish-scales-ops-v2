#!/usr/bin/env python3
"""RTX 5090 (sm_120) MFU & Cold-DRAM MBU benchmark harness for fish-scales-ops.

Works identically against both fish-scales-ops 0.3.0 (/home/aniya/fso-030-kit/python)
and fso_v2 (/home/aniya/fso_v2/python) via --fso-path, isolating every cell in a
fresh worker subprocess with strict PYTHONPATH pinning.

Measurement rigor (RTX 5090 / sm_120 whitepaper ceilings):
  - Dense FP8/MXFP8 peak @ 2407 MHz : 838.0 TFLOPS  (mfu_pct_2407 = TF / 838.0 * 100)
  - GDDR7 DRAM bandwidth peak       : 1792.0 GB/s   (mbu_pct_dram = GB/s / 1792.0 * 100)
  - L2 cache size                   : 96 MiB (100,663,296 B)
  - Cold-DRAM regime (--cold-dram)  : rotates weight / input / KV pools across R >= 2
    distinct GPU buffers spanning >= max(160 MiB, 2 * L2) = 192 MiB so replays stream
    from genuine GDDR7 DRAM rather than L2.
  - L2-hot regime (--l2-hot)        : single buffer copy (R = 1); mbu_pct_dram is
    always serialized as null so L2-cached bandwidth is never misreported as DRAM MBU.
  - Post-timing replay verification (--verify-replay): after timing the captured CUDA
    Graph, mutates captured input buffers in-place with fresh random data (including
    MoE topk_ids), replays the exact same captured graph, asserts the output changed,
    and asserts strict elementwise parity against fresh eager execution.
  - Live GPU SM clock sampling via nvidia-smi during the timed replay window.

Usage:
  python3 bench/run_perf_sm120.py \\
      --fso-path /home/aniya/fso_v2/python \\
      --suites quant,dense,moe,attention,cubic \\
      --cold-dram --verify-replay \\
      --out /tmp/fso_v2_sm120.jsonl
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

# ---------------------------------------------------------------------------
# RTX 5090 (sm_120) hardware reference constants
# ---------------------------------------------------------------------------

SM120_PEAK_TFLOPS_2407 = 838.0
SM120_PEAK_GBPS_DRAM = 1792.0
SM120_L2_BYTES_DEFAULT = 96 * 1024 * 1024  # 100,663,296 bytes
COLD_DRAM_MIN_POOL_MIB_DEFAULT = 160
MIB = 1024 * 1024

ALL_SUITES = ("quant", "dense", "moe", "attention", "cubic")
CELL_MARKER = "__FSO_SM120_CELL__ "
PROBE_MARKER = "__FSO_SM120_PROBE__ "

# ---------------------------------------------------------------------------
# Canonical RTX 5090 workload matrix (pure Python, zero torch dependency)
# ---------------------------------------------------------------------------

QUANT_OPS = (
    # (op_key, l2_hot_M, l2_hot_K, cold_M, cold_K)
    ("q128x128", 4096, 4096, 16384, 4096),
    ("q1x128_packed", 4096, 4096, 16384, 4096),
    ("q1x32_packed", 4096, 4096, 16384, 4096),
    ("silu_chunk_mul_quantize_1x32", 4096, 8192, 16384, 8192),
)

DENSE_DECODE_SHAPES = (
    (1, 2560, 4096),
    (1, 6144, 2560),
    (4, 2560, 9728),
    (16, 2560, 4096),
    (1, 19456, 2560),
    (32, 2560, 9728),
)

DENSE_PREFILL_SHAPES = (
    (512, 19456, 2560),
    (1024, 4096, 4096),
    (2048, 6144, 2560),
    (4096, 4096, 4096),
)

CUBIC_SIZES = (1024, 2048, 4096, 6144, 8192)

MOE_FAMILIES = (
    # (tag, E, topk, H, I, M_list)
    ("famB", 128, 8, 2048, 768, (1, 8, 64, 512, 4096)),   # Qwen3-30B-A3B
    ("famC", 256, 8, 2048, 512, (1, 16, 64, 512, 2048)),  # Qwen3.5-35B-A3B
)

ATTENTION_PREFILL_CASES = (
    # (B, S, Hq, Hkv, D, causal)
    (4, 2048, 32, 8, 64, True),
    (4, 2048, 32, 8, 128, True),
    (4, 2048, 32, 8, 128, False),
    (4, 2048, 32, 8, 256, True),
)

ATTENTION_PAGED_PREFILL_CASES = (
    # (B, Q, KV, Hq, Hkv, D, page_size, causal)
    (4, 512, 2048, 32, 8, 128, 64, True),
)

ATTENTION_PAGED_DECODE_CASES = (
    # (B, KV, Hq, Hkv, D, page_size)
    (16, 4096, 32, 8, 128, 64),
    (16, 4096, 32, 8, 256, 64),
)


def build_cell_plan(
    suites: list[str] | tuple[str, ...],
    regimes: list[str] | tuple[str, ...],
    cell_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic list of benchmark cell specifications."""
    cells: list[dict[str, Any]] = []
    rx = re.compile(cell_filter) if cell_filter else None

    for suite in suites:
        if suite == "quant":
            for regime in regimes:
                for op_key, hm, hk, cm, ck in QUANT_OPS:
                    m, k = (cm, ck) if regime == "cold_dram" else (hm, hk)
                    cells.append(
                        {
                            "suite": "quant",
                            "cell": f"{op_key}_{m}x{k}",
                            "cache_regime": regime,
                            "op": op_key,
                            "M": m,
                            "K": k,
                        }
                    )
        elif suite == "dense":
            for regime in regimes:
                for m, n, k in DENSE_DECODE_SHAPES:
                    for mode in ("bf16x", "2b"):
                        cells.append(
                            {
                                "suite": "dense",
                                "cell": f"decode_{mode}_{m}x{n}x{k}",
                                "cache_regime": regime,
                                "op": f"decode_{mode}",
                                "M": m,
                                "N": n,
                                "K": k,
                            }
                        )
                for m, n, k in DENSE_PREFILL_SHAPES:
                    for mode in ("mxfp8", "linear_quantized"):
                        cells.append(
                            {
                                "suite": "dense",
                                "cell": f"prefill_{mode}_{m}x{n}x{k}",
                                "cache_regime": regime,
                                "op": f"prefill_{mode}",
                                "M": m,
                                "N": n,
                                "K": k,
                            }
                        )
        elif suite == "cubic":
            for regime in regimes:
                for s in CUBIC_SIZES:
                    for mode in ("mxfp8", "bsfp8"):
                        cells.append(
                            {
                                "suite": "cubic",
                                "cell": f"cubic_{mode}_{s}",
                                "cache_regime": regime,
                                "op": f"cubic_{mode}",
                                "M": s,
                                "N": s,
                                "K": s,
                            }
                        )
        elif suite == "moe":
            for regime in regimes:
                for fam, e, topk, h, inter, ms in MOE_FAMILIES:
                    for m in ms:
                        cells.append(
                            {
                                "suite": "moe",
                                "cell": f"moe_{fam}_E{e}_H{h}_I{inter}_M{m}",
                                "cache_regime": regime,
                                "op": "moe_layer",
                                "family": fam,
                                "E": e,
                                "topk": topk,
                                "H": h,
                                "I": inter,
                                "M": m,
                            }
                        )
        elif suite == "attention":
            for regime in regimes:
                for b, s, hq, hkv, d, causal in ATTENTION_PREFILL_CASES:
                    ctag = "causal" if causal else "noncausal"
                    cells.append(
                        {
                            "suite": "attention",
                            "cell": f"prefill_b{b}_s{s}_h{hq}_{hkv}_d{d}_{ctag}",
                            "cache_regime": regime,
                            "op": "attn_prefill",
                            "B": b,
                            "S": s,
                            "Hq": hq,
                            "Hkv": hkv,
                            "D": d,
                            "causal": causal,
                        }
                    )
                for b, q, kv, hq, hkv, d, ps, causal in ATTENTION_PAGED_PREFILL_CASES:
                    cells.append(
                        {
                            "suite": "attention",
                            "cell": f"paged_prefill_b{b}_q{q}_kv{kv}_h{hq}_{hkv}_d{d}_ps{ps}",
                            "cache_regime": regime,
                            "op": "attn_paged_prefill",
                            "B": b,
                            "Q": q,
                            "KV": kv,
                            "Hq": hq,
                            "Hkv": hkv,
                            "D": d,
                            "ps": ps,
                            "causal": causal,
                        }
                    )
                for b, kv, hq, hkv, d, ps in ATTENTION_PAGED_DECODE_CASES:
                    cells.append(
                        {
                            "suite": "attention",
                            "cell": f"paged_decode_b{b}_kv{kv}_h{hq}_{hkv}_d{d}_ps{ps}",
                            "cache_regime": regime,
                            "op": "attn_paged_decode",
                            "B": b,
                            "KV": kv,
                            "Hq": hq,
                            "Hkv": hkv,
                            "D": d,
                            "ps": ps,
                        }
                    )
        else:
            raise ValueError(f"Unknown suite {suite!r}; expected subset of {ALL_SUITES}")

    if rx is not None:
        cells = [c for c in cells if rx.search(c["cell"])]
    return cells


def compute_cold_rotations(
    active_unit_bytes: int,
    l2_bytes: int,
    min_pool_bytes: int = COLD_DRAM_MIN_POOL_MIB_DEFAULT * MIB,
    max_copies: int = 256,
    full_copy_bytes: int | None = None,
    vram_budget_bytes: int | None = None,
) -> int:
    """Compute buffer rotation count R >= 2 so R * active_unit_bytes >= max(min_pool_bytes, 2 * L2)."""
    target = max(int(min_pool_bytes), 2 * int(l2_bytes))
    unit = max(int(active_unit_bytes), 1)
    r = max(2, min(max_copies, int(math.ceil(target / unit))))
    if full_copy_bytes and vram_budget_bytes and full_copy_bytes > 0:
        cap = max(1, int(vram_budget_bytes // full_copy_bytes))
        r = min(r, cap)
    return max(1, r)


def resolve_git_commit(path: str | None) -> str:
    """Resolve short git commit SHA for a package path (or fallback to this repo)."""
    candidates = []
    if path:
        p = os.path.abspath(path)
        candidates.extend([p, os.path.dirname(p)])
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.extend([here, os.path.dirname(here)])

    for d in candidates:
        if not d or not os.path.isdir(d):
            continue
        try:
            res = subprocess.run(
                ["git", "-C", d, "rev-parse", "--short=12", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:  # noqa: BLE001
            continue
    return "unknown"


def _utc_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Live nvidia-smi SM clock sampler (worker side, only used on CUDA hosts)
# ---------------------------------------------------------------------------


def _resolve_nvidia_smi_target(torch_mod: Any) -> str | None:
    """Return an nvidia-smi -i target (UUID or index) for logical CUDA device 0."""
    try:
        props = torch_mod.cuda.get_device_properties(0)
        uuid = getattr(props, "uuid", None)
        if uuid is not None:
            u = str(uuid).strip()
            if u:
                return u if u.startswith("GPU-") else f"GPU-{u}"
    except Exception:  # noqa: BLE001
        pass
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        first = cvd.split(",")[0].strip()
        if first:
            return first
    return "0"


def _query_sm_clock_once(nvidia_smi: str, target: str | None) -> float | None:
    cmd = [nvidia_smi]
    if target:
        cmd += ["-i", target]
    cmd += ["--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        if r.returncode != 0 and target and target.startswith("GPU-"):
            # Fallback to CUDA_VISIBLE_DEVICES first token or 0 if UUID query unsupported
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            fb = cvd.split(",")[0].strip() if cvd else "0"
            r = subprocess.run(
                [nvidia_smi, "-i", fb, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
            )
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                tok = line.strip()
                if tok:
                    return float(tok)
    except Exception:  # noqa: BLE001
        return None
    return None


class SmClockSampler:
    """Samples real GPU SM clocks (MHz) via nvidia-smi during the timed window."""

    def __init__(self, target: str | None, interval_ms: int = 50):
        self.nvidia_smi = shutil.which("nvidia-smi")
        self.target = target
        self.interval_ms = max(20, int(interval_ms))
        self.samples: list[float] = []
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        if not self.nvidia_smi:
            return
        cmd = [self.nvidia_smi]
        if self.target:
            cmd += ["-i", self.target]
        cmd += [
            "--query-gpu=clocks.sm",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except Exception:  # noqa: BLE001
            self._proc = None
            return

        def _reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._stop.is_set():
                    break
                tok = line.strip()
                if not tok:
                    continue
                try:
                    self.samples.append(float(tok))
                except ValueError:
                    continue

        self._thread = threading.Thread(target=_reader, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[float | None, int]:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                try:
                    self._proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2)
        if not self.samples and self.nvidia_smi:
            one = _query_sm_clock_once(self.nvidia_smi, self.target)
            if one is not None:
                self.samples.append(one)
        if not self.samples:
            return None, 0
        return round(statistics.median(self.samples), 1), len(self.samples)


# ---------------------------------------------------------------------------
# Worker-side CUDA helpers & replay parity verification
# ---------------------------------------------------------------------------


def _clone_preserve_layout(t: Any) -> Any:
    import torch

    out = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


def _tensor_nbytes(t: Any) -> int:
    return int(t.numel() * t.element_size())


def _clone_out(out: Any) -> Any:
    if isinstance(out, tuple):
        return tuple(_clone_preserve_layout(x) for x in out)
    return _clone_preserve_layout(out)


def _tensor_bit_equal(a: Any, b: Any) -> bool:
    import torch

    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    it = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    ac = a.contiguous() if not a.is_contiguous() else a
    bc = b.contiguous() if not b.is_contiguous() else b
    return bool(torch.equal(ac.view(it), bc.view(it)))


def _outputs_bit_equal(a: Any, b: Any) -> bool:
    ta = a if isinstance(a, tuple) else (a,)
    tb = b if isinstance(b, tuple) else (b,)
    if len(ta) != len(tb):
        return False
    return all(_tensor_bit_equal(x, y) for x, y in zip(ta, tb))


def _verify_replay_outputs(pre_out: Any, post_out: Any, eager_out: Any) -> tuple[bool, bool, str | None]:
    """Verify post-mutation graph replay changed output and matches fresh eager execution.

    Returns (replay_ok, replay_exact, error_msg).
    """
    import torch
    import torch.nn.functional as F

    if _outputs_bit_equal(pre_out, post_out):
        return False, False, "replay output unchanged after in-place input mutation (stale capture / cache hack)"

    ta = post_out if isinstance(post_out, tuple) else (post_out,)
    tb = eager_out if isinstance(eager_out, tuple) else (eager_out,)
    if len(ta) != len(tb):
        return False, False, f"output tuple length mismatch: {len(ta)} vs {len(tb)}"

    all_exact = True
    for idx, (a, b) in enumerate(zip(ta, tb)):
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            return False, False, f"out[{idx}] meta mismatch: {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}"
        if a.is_floating_point():
            af = a.float()
            bf = b.float()
            if not bool(torch.isfinite(af).all()):
                return False, False, f"out[{idx}] contains non-finite values after replay"
            if not bool(torch.isfinite(bf).all()):
                return False, False, f"out[{idx}] eager ref contains non-finite values"

        if _tensor_bit_equal(a, b):
            continue
        all_exact = False

        # Non-float or FP8 quantized outputs must be strictly bit-exact.
        if not a.is_floating_point() or a.dtype == torch.float8_e4m3fn:
            diff = int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item())
            return False, False, f"out[{idx}] ({a.dtype}) not bit-exact: {diff}/{a.numel()} differing elements"

        # Floating-point outputs (e.g. bf16): allow <= 1-ULP split-K reduction order diff,
        # while catching any real mismatch immediately.
        af = a.float()
        bf = b.float()
        max_abs = float((af - bf).abs().max().item())
        scale = max(float(bf.abs().max().item()), 1e-6)
        max_rel = max_abs / scale
        cos = float(F.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item())
        close = bool(torch.allclose(af, bf, rtol=1e-2, atol=1e-2))
        if not (close and cos >= 0.9999):
            return (
                False,
                False,
                f"out[{idx}] replay vs eager mismatch: max_abs={max_abs:.4e} max_rel={max_rel:.4e} cos={cos:.6f}",
            )

    return True, all_exact, None


def _dvfs_warm_spin(warm_ms: int) -> None:
    if warm_ms <= 0:
        return
    import torch

    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    t0 = time.monotonic()
    while (time.monotonic() - t0) * 1000.0 < warm_ms:
        a = a @ a * 1e-3
    torch.cuda.synchronize()


def _make_moe_routing(m: int, e: int, topk: int, seed: int) -> tuple[Any, Any]:
    """Uniform top-k routing draw without replacement (matches bench_moe_qwen3_30a3.py)."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.stack([torch.randperm(e, generator=g)[:topk] for _ in range(m)])
    w = torch.softmax(torch.randn(m, topk, generator=g, dtype=torch.float32), dim=-1)
    return ids.to("cuda", dtype=torch.int32).contiguous(), w.to("cuda", dtype=torch.float32).contiguous()


def _build_paged_kv_ragged(attn_mod: Any, k_list: list[Any], v_list: list[Any], page_size: int, device: Any):
    import torch

    h_kv, d = k_list[0].size(1), k_list[0].size(2)
    last_lens, padded_k, padded_v, pages_per_b = [], [], [], []
    for k_bf16, v_bf16 in zip(k_list, v_list):
        s = k_bf16.size(0)
        n_pages = max((s + page_size - 1) // page_size, 1)
        s_pad = n_pages * page_size
        if s_pad > s:
            k_full = torch.cat([k_bf16, torch.zeros(s_pad - s, h_kv, d, dtype=k_bf16.dtype, device=device)], dim=0)
            v_full = torch.cat([v_bf16, torch.zeros(s_pad - s, h_kv, d, dtype=v_bf16.dtype, device=device)], dim=0)
        else:
            k_full, v_full = k_bf16, v_bf16
        last_lens.append(s - (n_pages - 1) * page_size if s > 0 else 0)
        padded_k.append(k_full.reshape(1, s_pad, h_kv, d))
        padded_v.append(v_full.reshape(1, s_pad, h_kv, d))
        pages_per_b.append(n_pages)

    all_k = torch.cat([kf.reshape(-1, h_kv, d) for kf in padded_k], dim=0)
    all_v = torch.cat([vf.reshape(-1, h_kv, d) for vf in padded_v], dim=0)
    k_chan_scale = attn_mod.compute_k_chan_scale(all_k)
    v_chan_scale = attn_mod.compute_v_chan_scale(all_v)

    k_caches, v_caches = [], []
    for kf, vf in zip(padded_k, padded_v):
        kq, _, vq, _ = attn_mod.quantize_kv_to_paged(
            kf, vf, page_size, k_chan_scale=k_chan_scale, v_chan_scale=v_chan_scale
        )
        k_caches.append(kq.squeeze(0))
        v_caches.append(vq.squeeze(0))

    k_pool = torch.cat(k_caches, dim=0).contiguous()
    v_pool = torch.cat(v_caches, dim=0).contiguous()
    paged_kv_indices = torch.arange(k_pool.size(0), dtype=torch.int32, device=device)
    paged_kv_indptr = torch.zeros(len(pages_per_b) + 1, dtype=torch.int32, device=device)
    paged_kv_indptr[1:] = torch.tensor(pages_per_b, dtype=torch.int32, device=device).cumsum(0)
    last_page_len = torch.tensor(last_lens, dtype=torch.int32, device=device)
    return k_pool, k_chan_scale, v_pool, v_chan_scale, paged_kv_indices, paged_kv_indptr, last_page_len


# ---------------------------------------------------------------------------
# Per-suite workload builders
# ---------------------------------------------------------------------------


def _build_quant_cell(fso: Any, cell: dict[str, Any], dev: Any, l2_bytes: int, min_pool_bytes: int, vram_budget: int):
    import torch

    op = cell["op"]
    m, k = int(cell["M"]), int(cell["K"])
    cold = cell["cache_regime"] == "cold_dram"
    seed = m * 31 + k * 7 + len(op)
    g = torch.Generator(device=dev).manual_seed(seed)
    x0 = (torch.randn((m, k), generator=g, device=dev) * 1.5).to(torch.bfloat16).contiguous()

    def _call(inp: Any):
        if op == "q128x128":
            return fso.compat.quantize_128x128_fp8(inp, use_ue8m0=True)
        if op == "q1x128_packed":
            return fso.compat.quantize_1x128_fp8_packed(inp)
        if op == "q1x32_packed":
            return fso.compat.quantize_1x32_fp8(inp)
        if op == "silu_chunk_mul_quantize_1x32":
            return fso.compat.silu_chunk_mul_quantize_1x32_fp8(inp)
        raise ValueError(f"Unknown quant op {op!r}")

    q0, s0 = _call(x0)
    torch.cuda.synchronize()
    nbytes = _tensor_nbytes(x0) + _tensor_nbytes(q0) + _tensor_nbytes(s0)
    del q0, s0

    if cold:
        rotations = compute_cold_rotations(
            active_unit_bytes=nbytes,
            l2_bytes=l2_bytes,
            min_pool_bytes=min_pool_bytes,
            full_copy_bytes=nbytes,
            vram_budget_bytes=vram_budget,
        )
    else:
        rotations = 1

    xs = [x0] + [x0.clone() for _ in range(rotations - 1)]
    assert len({t.data_ptr() for t in xs}) == rotations
    fns = [(lambda inp=t: _call(inp)) for t in xs]

    def mutate_fn() -> None:
        gm = torch.Generator(device=dev).manual_seed(seed + 100003)
        x_new = (torch.randn((m, k), generator=gm, device=dev) * 2.25 + 0.35).to(torch.bfloat16)
        xs[0].copy_(x_new)

    return {
        "fns": fns,
        "mutate_fn": mutate_fn,
        "flops": None,
        "nbytes": nbytes,
        "pool_bytes": rotations * nbytes,
        "rotations": rotations,
        "hold_all_outputs": cold,  # Keep R distinct output buffers so writes also miss L2
    }


def _build_dense_cell(fso: Any, cell: dict[str, Any], dev: Any, l2_bytes: int, min_pool_bytes: int, vram_budget: int):
    import torch

    op = cell["op"]
    m, n, k = int(cell["M"]), int(cell["N"]), int(cell["K"])
    cold = cell["cache_regime"] == "cold_dram"
    seed = m * 1009 + n * 17 + k
    g = torch.Generator(device=dev).manual_seed(seed)

    x = (torch.randn((m, k), generator=g, device=dev) * 0.25).to(torch.bfloat16).contiguous()
    w = (torch.randn((n, k), generator=g, device=dev) / math.sqrt(k)).to(torch.bfloat16).contiguous()
    dw0 = fso.dense.prepare_weight(w, format="mxfp8")
    del w

    w_copy_bytes = _tensor_nbytes(dw0.weight) + _tensor_nbytes(dw0.scale)
    if cold:
        rotations = compute_cold_rotations(
            active_unit_bytes=w_copy_bytes,
            l2_bytes=l2_bytes,
            min_pool_bytes=min_pool_bytes,
            full_copy_bytes=w_copy_bytes,
            vram_budget_bytes=vram_budget,
        )
    else:
        rotations = 1

    dws = [dw0] + [
        dataclasses.replace(
            dw0,
            weight=_clone_preserve_layout(dw0.weight),
            scale=_clone_preserve_layout(dw0.scale),
        )
        for _ in range(rotations - 1)
    ]
    assert len({d.weight.data_ptr() for d in dws}) == rotations

    flops = 2.0 * m * n * k
    if op == "decode_bf16x":
        y0 = fso.dense.linear(x, dws[0])
        torch.cuda.synchronize()
        nbytes = _tensor_nbytes(x) + w_copy_bytes + _tensor_nbytes(y0)
        del y0
        fns = [(lambda dw=d: fso.dense.linear(x, dw)) for d in dws]

        def mutate_fn() -> None:
            gm = torch.Generator(device=dev).manual_seed(seed + 100003)
            x_new = (torch.randn((m, k), generator=gm, device=dev) * 0.35 - 0.1).to(torch.bfloat16)
            x.copy_(x_new)
    else:
        xq, sx = fso.dense.quantize_activation(x)
        if op in ("decode_2b", "prefill_mxfp8"):
            y0 = fso.dense.linear(xq, dws[0], x_scale=sx)
            torch.cuda.synchronize()
            nbytes = _tensor_nbytes(xq) + _tensor_nbytes(sx) + w_copy_bytes + _tensor_nbytes(y0)
            del y0
            fns = [(lambda dw=d: fso.dense.linear(xq, dw, x_scale=sx)) for d in dws]
        elif op == "prefill_linear_quantized":
            yq0, ys0 = fso.dense.linear_quantized(xq, dws[0], x_scale=sx)
            torch.cuda.synchronize()
            nbytes = (
                _tensor_nbytes(xq)
                + _tensor_nbytes(sx)
                + w_copy_bytes
                + _tensor_nbytes(yq0)
                + _tensor_nbytes(ys0)
            )
            del yq0, ys0
            fns = [(lambda dw=d: fso.dense.linear_quantized(xq, dw, x_scale=sx)) for d in dws]
        else:
            raise ValueError(f"Unknown dense op {op!r}")

        def mutate_fn() -> None:
            gm = torch.Generator(device=dev).manual_seed(seed + 100003)
            x_new = (torch.randn((m, k), generator=gm, device=dev) * 0.35 - 0.1).to(torch.bfloat16)
            xq_new, sx_new = fso.dense.quantize_activation(x_new)
            xq.copy_(xq_new)
            sx.copy_(sx_new)

    return {
        "fns": fns,
        "mutate_fn": mutate_fn,
        "flops": flops,
        "nbytes": nbytes,
        "pool_bytes": rotations * w_copy_bytes,
        "rotations": rotations,
        "hold_all_outputs": False,
    }


def _build_cubic_cell(fso: Any, cell: dict[str, Any], dev: Any, l2_bytes: int, min_pool_bytes: int, vram_budget: int):
    import torch

    op = cell["op"]
    s = int(cell["M"])
    cold = cell["cache_regime"] == "cold_dram"
    seed = s * 1009 + s * 17 + s
    g = torch.Generator(device=dev).manual_seed(seed)

    x = (torch.randn((s, s), generator=g, device=dev) * 0.1).to(torch.bfloat16).contiguous()
    w = (torch.randn((s, s), generator=g, device=dev) / math.sqrt(s)).to(torch.bfloat16).contiguous()

    if op == "cubic_mxfp8":
        xq, sx = fso.compat.quantize_1x32_fp8(x)
        wq0, sw0 = fso.compat.quantize_1x32_fp8(w)
        del w
        w_copy_bytes = _tensor_nbytes(wq0) + _tensor_nbytes(sw0)
        rotations = (
            compute_cold_rotations(
                active_unit_bytes=w_copy_bytes,
                l2_bytes=l2_bytes,
                min_pool_bytes=min_pool_bytes,
                full_copy_bytes=w_copy_bytes,
                vram_budget_bytes=vram_budget,
            )
            if cold
            else 1
        )
        weights = [(wq0, sw0)] + [
            (_clone_preserve_layout(wq0), _clone_preserve_layout(sw0)) for _ in range(rotations - 1)
        ]
        assert len({wq.data_ptr() for wq, _ in weights}) == rotations
        y0 = fso.compat.linear_mxfp8(xq, weights[0][0], sx, weights[0][1])
        torch.cuda.synchronize()
        nbytes = _tensor_nbytes(xq) + _tensor_nbytes(sx) + w_copy_bytes + _tensor_nbytes(y0)
        del y0
        fns = [(lambda wq=a, sw=b: fso.compat.linear_mxfp8(xq, wq, sx, sw)) for a, b in weights]

        def mutate_fn() -> None:
            gm = torch.Generator(device=dev).manual_seed(seed + 100003)
            x_new = (torch.randn((s, s), generator=gm, device=dev) * 0.15 + 0.05).to(torch.bfloat16)
            xq_new, sx_new = fso.compat.quantize_1x32_fp8(x_new)
            xq.copy_(xq_new)
            sx.copy_(sx_new)
    elif op == "cubic_bsfp8":
        xq, sx_f32 = fso.compat.quantize_1x128_fp8(x, use_ue8m0=True)
        sx = fso.compat.repack_fp8_act_scales(sx_f32)
        del sx_f32
        wq0, sw0_f32 = fso.compat.quantize_128x128_fp8(w, use_ue8m0=True)
        sw0 = fso.compat.repack_fp8_wgt_scales(sw0_f32)
        del w, sw0_f32
        w_copy_bytes = _tensor_nbytes(wq0) + _tensor_nbytes(sw0)
        rotations = (
            compute_cold_rotations(
                active_unit_bytes=w_copy_bytes,
                l2_bytes=l2_bytes,
                min_pool_bytes=min_pool_bytes,
                full_copy_bytes=w_copy_bytes,
                vram_budget_bytes=vram_budget,
            )
            if cold
            else 1
        )
        weights = [(wq0, sw0)] + [
            (_clone_preserve_layout(wq0), _clone_preserve_layout(sw0)) for _ in range(rotations - 1)
        ]
        assert len({wq.data_ptr() for wq, _ in weights}) == rotations
        y0 = fso.compat.linear_fp8(xq, weights[0][0], sx, weights[0][1])
        torch.cuda.synchronize()
        nbytes = _tensor_nbytes(xq) + _tensor_nbytes(sx) + w_copy_bytes + _tensor_nbytes(y0)
        del y0
        fns = [(lambda wq=a, sw=b: fso.compat.linear_fp8(xq, wq, sx, sw)) for a, b in weights]

        def mutate_fn() -> None:
            gm = torch.Generator(device=dev).manual_seed(seed + 100003)
            x_new = (torch.randn((s, s), generator=gm, device=dev) * 0.15 + 0.05).to(torch.bfloat16)
            xq_new, sx_f32_new = fso.compat.quantize_1x128_fp8(x_new, use_ue8m0=True)
            sx_new = fso.compat.repack_fp8_act_scales(sx_f32_new)
            xq.copy_(xq_new)
            sx.copy_(sx_new)
    else:
        raise ValueError(f"Unknown cubic op {op!r}")

    return {
        "fns": fns,
        "mutate_fn": mutate_fn,
        "flops": 2.0 * s * s * s,
        "nbytes": nbytes,
        "pool_bytes": rotations * w_copy_bytes,
        "rotations": rotations,
        "hold_all_outputs": False,
    }


def _build_moe_cell(fso: Any, cell: dict[str, Any], dev: Any, l2_bytes: int, min_pool_bytes: int, vram_budget: int):
    import torch

    e = int(cell["E"])
    topk = int(cell["topk"])
    h = int(cell["H"])
    inter = int(cell["I"])
    m = int(cell["M"])
    cold = cell["cache_regime"] == "cold_dram"
    seed = m * 1009 + e * 17 + inter

    g = torch.Generator(device=dev).manual_seed(seed)
    hidden = (torch.randn((m, h), generator=g, device=dev) * 0.1).to(torch.bfloat16).contiguous()
    w13 = (torch.randn((e, 2 * inter, h), generator=g, device=dev) / math.sqrt(h)).to(torch.bfloat16).contiguous()
    w2 = (torch.randn((e, h, inter), generator=g, device=dev) / math.sqrt(inter)).to(torch.bfloat16).contiguous()
    topk_ids, topk_w = _make_moe_routing(m, e, topk, seed=m * 7919 + 3)

    ex0 = fso.moe.prepare_experts(w13, w2, format="mxfp8")
    del w13, w2
    torch.cuda.empty_cache()

    counts = torch.bincount(topk_ids.flatten().long(), minlength=e)
    active_experts = int((counts > 0).sum().item())
    full_w_bytes = (
        _tensor_nbytes(ex0.w13)
        + _tensor_nbytes(ex0.sw13)
        + _tensor_nbytes(ex0.w2)
        + _tensor_nbytes(ex0.sw2)
    )
    active_w_bytes = int(full_w_bytes * active_experts // e)

    if cold:
        rotations = compute_cold_rotations(
            active_unit_bytes=active_w_bytes,
            l2_bytes=l2_bytes,
            min_pool_bytes=min_pool_bytes,
            full_copy_bytes=full_w_bytes,
            vram_budget_bytes=vram_budget,
        )
    else:
        rotations = 1

    experts_list = [ex0] + [
        dataclasses.replace(
            ex0,
            w13=_clone_preserve_layout(ex0.w13),
            sw13=_clone_preserve_layout(ex0.sw13),
            w2=_clone_preserve_layout(ex0.w2),
            sw2=_clone_preserve_layout(ex0.sw2),
        )
        for _ in range(rotations - 1)
    ]
    assert len({ex.w13.data_ptr() for ex in experts_list}) == rotations

    y0 = fso.moe.layer(hidden, experts_list[0], topk_ids, topk_w)
    torch.cuda.synchronize()
    flops = 2.0 * m * topk * (2 * inter * h + h * inter)
    nbytes = active_w_bytes + _tensor_nbytes(hidden) + _tensor_nbytes(y0)
    del y0

    fns = [(lambda ex=ex_r: fso.moe.layer(hidden, ex, topk_ids, topk_w)) for ex_r in experts_list]

    def mutate_fn() -> None:
        gm = torch.Generator(device=dev).manual_seed(seed + 100003)
        h_new = (torch.randn((m, h), generator=gm, device=dev) * 0.2 + 0.05).to(torch.bfloat16)
        ids_new, w_new = _make_moe_routing(m, e, topk, seed=m * 7919 + 99991)
        hidden.copy_(h_new)
        topk_ids.copy_(ids_new)
        topk_w.copy_(w_new)

    return {
        "fns": fns,
        "mutate_fn": mutate_fn,
        "flops": flops,
        "nbytes": nbytes,
        "pool_bytes": rotations * active_w_bytes,
        "rotations": rotations,
        "hold_all_outputs": False,
        "extra": {"active_experts": active_experts},
    }


def _build_attention_cell(
    fso: Any, cell: dict[str, Any], dev: Any, l2_bytes: int, min_pool_bytes: int, vram_budget: int
):
    import torch

    op = cell["op"]
    attn = fso.attention
    cold = cell["cache_regime"] == "cold_dram"

    if op == "attn_prefill":
        b = int(cell["B"])
        s = int(cell["S"])
        hq = int(cell["Hq"])
        hkv = int(cell["Hkv"])
        d = int(cell["D"])
        causal = bool(cell["causal"])
        sc = 1.0 / math.sqrt(d)
        seed = b * 31 + s * 13 + hq + d + int(causal)
        g = torch.Generator(device=dev).manual_seed(seed)

        q = (torch.randn((b, s, hq, d), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        k = (torch.randn((b, s, hkv, d), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        v = (torch.randn((b, s, hkv, d), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        qf, qsc = attn.pre_quantize_q(q)
        kf0, ksc0 = attn.pre_quantize_k(k)
        vf0, vsc0 = attn.pre_quantize_v(v)
        del q, k, v

        kv_copy_bytes = (
            _tensor_nbytes(kf0) + _tensor_nbytes(ksc0) + _tensor_nbytes(vf0) + _tensor_nbytes(vsc0)
        )
        rotations = (
            compute_cold_rotations(
                active_unit_bytes=kv_copy_bytes,
                l2_bytes=l2_bytes,
                min_pool_bytes=min_pool_bytes,
                full_copy_bytes=kv_copy_bytes,
                vram_budget_bytes=vram_budget,
            )
            if cold
            else 1
        )
        kvs = [(kf0, ksc0, vf0, vsc0)] + [
            (kf0.clone(), ksc0.clone(), vf0.clone(), vsc0.clone()) for _ in range(rotations - 1)
        ]
        assert len({item[0].data_ptr() for item in kvs}) == rotations

        o0 = attn.mxfp8_fwd(qf, qsc, kf0, ksc0, vf0, vsc0, softmax_scale=sc, causal=causal)
        torch.cuda.synchronize()
        flops = 4.0 * b * hq * s * s * d * (0.5 if causal else 1.0)
        nbytes = _tensor_nbytes(qf) + _tensor_nbytes(qsc) + kv_copy_bytes + _tensor_nbytes(o0)
        del o0

        fns = [
            (lambda kf=a, ks=b_, vf=c, vs=d_: attn.mxfp8_fwd(qf, qsc, kf, ks, vf, vs, softmax_scale=sc, causal=causal))
            for a, b_, c, d_ in kvs
        ]

        def mutate_fn() -> None:
            gm = torch.Generator(device=dev).manual_seed(seed + 100003)
            qf_new = (torch.randn(qf.shape, generator=gm, device=dev) * 0.75).to(torch.float8_e4m3fn)
            qsc_new = torch.randint(122, 128, qsc.shape, generator=gm, device=dev, dtype=torch.uint8)
            qf.copy_(qf_new)
            qsc.copy_(qsc_new)

        return {
            "fns": fns,
            "mutate_fn": mutate_fn,
            "flops": flops,
            "nbytes": nbytes,
            "pool_bytes": rotations * kv_copy_bytes,
            "rotations": rotations,
            "hold_all_outputs": False,
        }

    if op == "attn_paged_prefill":
        b = int(cell["B"])
        ql = int(cell["Q"])
        kvl = int(cell["KV"])
        hq = int(cell["Hq"])
        hkv = int(cell["Hkv"])
        d = int(cell["D"])
        ps = int(cell["ps"])
        causal = bool(cell["causal"])
        sc = 1.0 / math.sqrt(d)
        seed = b * 31 + ql * 17 + kvl + d
        g = torch.Generator(device=dev).manual_seed(seed)

        q_list = [(torch.randn((ql, hq, d), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(b)]
        k_list = [(torch.randn((kvl, hkv, d), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(b)]
        v_list = [(torch.randn((kvl, hkv, d), generator=g, device=dev) * 0.5).to(torch.bfloat16) for _ in range(b)]
        q_full = torch.cat(q_list, dim=0).contiguous()
        qo_ind = torch.arange(0, (b + 1) * ql, ql, dtype=torch.int32, device=dev)
        qf, qsc = attn.quantize_q_ragged(q_full, hq)
        kp0, kcs0, vp0, vcs0, kvi, kvind, kvlast = _build_paged_kv_ragged(attn, k_list, v_list, ps, dev)
        del q_list, k_list, v_list, q_full

        kv_copy_bytes = _tensor_nbytes(kp0) + _tensor_nbytes(vp0) + _tensor_nbytes(kcs0) + _tensor_nbytes(vcs0)
        rotations = (
            compute_cold_rotations(
                active_unit_bytes=kv_copy_bytes,
                l2_bytes=l2_bytes,
                min_pool_bytes=min_pool_bytes,
                full_copy_bytes=kv_copy_bytes,
                vram_budget_bytes=vram_budget,
            )
            if cold
            else 1
        )
        kvs = [(kp0, kcs0, vp0, vcs0)] + [
            (kp0.clone(), kcs0.clone(), vp0.clone(), vcs0.clone()) for _ in range(rotations - 1)
        ]
        assert len({item[0].data_ptr() for item in kvs}) == rotations

        plan = attn.plan_paged_prefill(qo_indptr_cpu=qo_ind.detach().cpu(), num_q_heads=hq, device=dev)
        o0 = plan.run(qf, qsc, kp0, kcs0, vp0, vcs0, qo_ind, kvi, kvind, kvlast, softmax_scale=sc, causal=causal)
        torch.cuda.synchronize()
        eff_pairs = (ql * (kvl - ql) + 0.5 * ql * (ql + 1)) if causal else (ql * kvl)
        flops = 4.0 * b * hq * eff_pairs * d
        nbytes = _tensor_nbytes(qf) + _tensor_nbytes(qsc) + kv_copy_bytes + _tensor_nbytes(o0)
        del o0

        fns = [
            (
                lambda kp=a, kcs=b_, vp=c, vcs=d_: plan.run(
                    qf, qsc, kp, kcs, vp, vcs, qo_ind, kvi, kvind, kvlast, softmax_scale=sc, causal=causal
                )
            )
            for a, b_, c, d_ in kvs
        ]

        def mutate_fn() -> None:
            gm = torch.Generator(device=dev).manual_seed(seed + 100003)
            q_new = (torch.randn((b * ql, hq, d), generator=gm, device=dev) * 0.75 + 0.1).to(torch.bfloat16)
            qf_new, qsc_new = attn.quantize_q_ragged(q_new, hq)
            qf.copy_(qf_new)
            qsc.copy_(qsc_new)

        return {
            "fns": fns,
            "mutate_fn": mutate_fn,
            "flops": flops,
            "nbytes": nbytes,
            "pool_bytes": rotations * kv_copy_bytes,
            "rotations": rotations,
            "hold_all_outputs": False,
        }

    if op == "attn_paged_decode":
        b = int(cell["B"])
        kvl = int(cell["KV"])
        hq = int(cell["Hq"])
        hkv = int(cell["Hkv"])
        d = int(cell["D"])
        ps = int(cell["ps"])
        sc = 1.0 / math.sqrt(d)
        seed = b * 31 + kvl * 13 + hq + d
        g = torch.Generator(device=dev).manual_seed(seed)

        num_pages = kvl // ps
        q_b = (torch.randn((b, hq, d), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        k_b = (torch.randn((b, kvl, hkv, d), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        v_b = (torch.randn((b, kvl, hkv, d), generator=g, device=dev) * 0.5).to(torch.bfloat16)

        k_cache, kcs0, v_cache, vcs0 = attn.quantize_kv_to_paged(k_b, v_b, ps)
        kp0 = k_cache.reshape(b * num_pages, ps, hkv, d).contiguous()
        vp0 = v_cache.reshape(b * num_pages, d, hkv, ps).contiguous()
        del k_b, v_b, k_cache, v_cache
        torch.cuda.empty_cache()

        bt = torch.arange(b * num_pages, dtype=torch.int32, device=dev).reshape(b, num_pages).contiguous()
        sl = torch.full((b,), kvl, dtype=torch.int32, device=dev)
        qf, qsc = attn.quantize_q_grouped(q_b, hkv)
        del q_b

        kv_copy_bytes = _tensor_nbytes(kp0) + _tensor_nbytes(vp0) + _tensor_nbytes(kcs0) + _tensor_nbytes(vcs0)
        rotations = (
            compute_cold_rotations(
                active_unit_bytes=kv_copy_bytes,
                l2_bytes=l2_bytes,
                min_pool_bytes=min_pool_bytes,
                full_copy_bytes=kv_copy_bytes,
                vram_budget_bytes=vram_budget,
            )
            if cold
            else 1
        )
        kvs = [(kp0, kcs0, vp0, vcs0)] + [
            (kp0.clone(), kcs0.clone(), vp0.clone(), vcs0.clone()) for _ in range(rotations - 1)
        ]
        assert len({item[0].data_ptr() for item in kvs}) == rotations

        plan = attn.plan_decode_paged(B=b, H_q=hq, H_kv=hkv, D=d, max_blocks=num_pages, device=dev)
        o0 = plan.run(qf, qsc, kp0, kcs0, vp0, vcs0, bt, sl, softmax_scale=sc)
        torch.cuda.synchronize()
        flops = 4.0 * b * kvl * hq * d
        nbytes = _tensor_nbytes(qf) + _tensor_nbytes(qsc) + kv_copy_bytes + _tensor_nbytes(o0)
        del o0

        fns = [
            (lambda kp=a, kcs=b_, vp=c, vcs=d_: plan.run(qf, qsc, kp, kcs, vp, vcs, bt, sl, softmax_scale=sc))
            for a, b_, c, d_ in kvs
        ]

        def mutate_fn() -> None:
            gm = torch.Generator(device=dev).manual_seed(seed + 100003)
            q_new = (torch.randn((b, hq, d), generator=gm, device=dev) * 0.75 + 0.1).to(torch.bfloat16)
            qf_new, qsc_new = attn.quantize_q_grouped(q_new, hkv)
            qf.copy_(qf_new)
            qsc.copy_(qsc_new)

        return {
            "fns": fns,
            "mutate_fn": mutate_fn,
            "flops": flops,
            "nbytes": nbytes,
            "pool_bytes": rotations * kv_copy_bytes,
            "rotations": rotations,
            "hold_all_outputs": False,
        }

    raise ValueError(f"Unknown attention op {op!r}")


# ---------------------------------------------------------------------------
# CUDA Graph timing + live SM clock sampling + post-timing replay verification
# ---------------------------------------------------------------------------


def _time_cudagraph_and_verify(
    bundle: dict[str, Any],
    *,
    warmup: int,
    repeats: int,
    iters: int,
    warm_ms: int,
    verify_replay: bool,
) -> dict[str, Any]:
    import torch

    fns = bundle["fns"]
    rotations = int(bundle["rotations"])
    hold_all = bool(bundle["hold_all_outputs"])
    mutate_fn = bundle["mutate_fn"]

    holder: dict[str, Any] = {"out0": None, "outs": None}

    def fn_all() -> None:
        if hold_all:
            outs = [f() for f in fns]
            holder["outs"] = outs
            holder["out0"] = outs[0]
        else:
            holder["out0"] = fns[0]()
            for f in fns[1:]:
                _ = f()

    _dvfs_warm_spin(warm_ms)

    # 1. Eager warmup (populates caches & allocator pools)
    for _ in range(warmup):
        fn_all()
    holder["out0"] = None
    holder["outs"] = None
    torch.cuda.synchronize()

    # 2. Side-stream warmup (PyTorch CUDA-Graph convention)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn_all()
    torch.cuda.current_stream().wait_stream(s)
    holder["out0"] = None
    holder["outs"] = None
    torch.cuda.synchronize()

    # 3. Single CUDA-Graph capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn_all()
    torch.cuda.synchronize()

    # 4. One untimed replay to calibrate adaptive iteration count
    c0 = torch.cuda.Event(enable_timing=True)
    c1 = torch.cuda.Event(enable_timing=True)
    c0.record()
    g.replay()
    c1.record()
    torch.cuda.synchronize()
    one_ms = max(float(c0.elapsed_time(c1)), 0.01)

    if iters > 0:
        eff_iters = iters
    else:
        # Target >= 25 ms per repeat so events & 50 ms clock sampling stay clean
        eff_iters = max(5, min(200, int(math.ceil(25.0 / one_ms))))

    # 5. Timed replay rounds with concurrent nvidia-smi SM clock sampling
    sampler = SmClockSampler(_resolve_nvidia_smi_target(torch), interval_ms=50)
    sampler.start()
    us_rounds: list[float] = []
    try:
        for _ in range(repeats):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(eff_iters):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            per_copy_us = (float(e0.elapsed_time(e1)) * 1000.0) / (eff_iters * rotations)
            us_rounds.append(round(per_copy_us, 4))
    finally:
        sm_clock_mhz, sm_clock_samples = sampler.stop()

    graph_us = round(float(statistics.median(us_rounds)), 4)

    # 6. Post-timing in-place input mutation replay verification (NVlabs/kda defense)
    replay_ok: bool | None = None
    replay_exact: bool | None = None
    replay_error: str | None = None
    if verify_replay:
        pre_out0 = _clone_out(holder["out0"])
        mutate_fn()
        g.replay()
        torch.cuda.synchronize()
        post_out0 = _clone_out(holder["out0"])
        eager_out0 = fns[0]()
        torch.cuda.synchronize()
        replay_ok, replay_exact, replay_error = _verify_replay_outputs(pre_out0, post_out0, eager_out0)

    return {
        "graph_us": graph_us,
        "us_rounds": us_rounds,
        "iters": eff_iters,
        "sm_clock_mhz": sm_clock_mhz,
        "sm_clock_samples": sm_clock_samples,
        "replay_ok": replay_ok,
        "replay_exact": replay_exact,
        "replay_error": replay_error,
    }


# ---------------------------------------------------------------------------
# Subprocess entrypoints: --probe and --worker
# ---------------------------------------------------------------------------


def _import_verified_fso(fso_path: str | None) -> Any:
    import fish_scales_ops as fso

    if fso_path:
        want = os.path.realpath(fso_path)
        got = os.path.realpath(fso.__file__)
        if not got.startswith(want + os.sep) and got != want:
            raise RuntimeError(
                f"fish_scales_ops imported from {got!r}, expected under --fso-path {want!r}"
            )
    return fso


def _run_probe(args: argparse.Namespace) -> int:
    import torch

    fso = _import_verified_fso(args.fso_path)
    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    build_info: dict[str, Any] = {}
    if hasattr(fso, "build_info"):
        try:
            bi = fso.build_info()
            if isinstance(bi, dict):
                build_info = bi
        except Exception:  # noqa: BLE001
            build_info = {}

    git_commit = resolve_git_commit(args.fso_path)
    if git_commit == "unknown" and build_info.get("commit"):
        git_commit = str(build_info["commit"])[:12]

    driver_version = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            r = subprocess.run(
                [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if r.returncode == 0 and r.stdout.strip():
                driver_version = r.stdout.strip().splitlines()[0].strip()
        except Exception:  # noqa: BLE001
            driver_version = None

    info = {
        "device_name": str(props.name),
        "sm": f"sm_{cap[0]}{cap[1]}",
        "sm_count": int(props.multi_processor_count),
        "l2_bytes": int(getattr(props, "L2_cache_size", SM120_L2_BYTES_DEFAULT)),
        "total_vram_bytes": int(props.total_memory),
        "torch_version": str(torch.__version__),
        "driver_version": driver_version,
        "fso_file": os.path.realpath(fso.__file__),
        "fso_version": str(getattr(fso, "__version__", "unknown")),
        "fso_build_info": build_info,
        "git_commit": git_commit,
    }
    print(PROBE_MARKER + json.dumps(info), flush=True)
    return 0


def _run_worker(args: argparse.Namespace) -> int:
    import torch

    cell = json.loads(args.cell_json)
    fso = _import_verified_fso(args.fso_path)
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(getattr(props, "L2_cache_size", SM120_L2_BYTES_DEFAULT))
    vram_budget = int(0.65 * props.total_memory)
    min_pool_bytes = int(args.cold_min_mib) * MIB

    git_commit = args.git_commit or resolve_git_commit(args.fso_path)
    if git_commit == "unknown" and hasattr(fso, "build_info"):
        try:
            bi = fso.build_info()
            if isinstance(bi, dict) and bi.get("commit"):
                git_commit = str(bi["commit"])[:12]
        except Exception:  # noqa: BLE001
            pass

    builders = {
        "quant": _build_quant_cell,
        "dense": _build_dense_cell,
        "cubic": _build_cubic_cell,
        "moe": _build_moe_cell,
        "attention": _build_attention_cell,
    }
    suite = cell["suite"]
    bundle = builders[suite](fso, cell, dev, l2_bytes, min_pool_bytes, vram_budget)
    timing = _time_cudagraph_and_verify(
        bundle,
        warmup=args.warmup,
        repeats=args.repeats,
        iters=args.iters,
        warm_ms=args.warm_ms,
        verify_replay=args.verify_replay,
    )

    graph_us = timing["graph_us"]
    flops = bundle["flops"]
    nbytes = int(bundle["nbytes"])
    regime = cell["cache_regime"]

    tflops = round(flops / (graph_us * 1e6), 3) if (flops is not None and graph_us > 0) else None
    mfu_pct_2407 = round((tflops / SM120_PEAK_TFLOPS_2407) * 100.0, 2) if tflops is not None else None
    gbps = round(nbytes / (graph_us * 1e3), 2) if (nbytes > 0 and graph_us > 0) else None
    # Anti-hack invariant: NEVER report DRAM MBU for l2_hot cells.
    mbu_pct_dram = (
        round((gbps / SM120_PEAK_GBPS_DRAM) * 100.0, 2)
        if (regime == "cold_dram" and gbps is not None)
        else None
    )

    record: dict[str, Any] = {
        "suite": suite,
        "cell": cell["cell"],
        "cache_regime": regime,
        "graph_us": graph_us,
        "tflops": tflops,
        "mfu_pct_2407": mfu_pct_2407,
        "gbps": gbps,
        "mbu_pct_dram": mbu_pct_dram,
        "sm_clock_mhz": timing["sm_clock_mhz"],
        "replay_ok": timing["replay_ok"],
        "git_commit": git_commit,
        # Audit metadata
        "rotations": int(bundle["rotations"]),
        "pool_bytes": int(bundle["pool_bytes"]),
        "flops": flops,
        "nbytes": nbytes,
        "us_rounds": timing["us_rounds"],
        "iters": timing["iters"],
        "sm_clock_samples": timing["sm_clock_samples"],
        "replay_exact": timing["replay_exact"],
    }
    if timing["replay_error"]:
        record["replay_error"] = timing["replay_error"]
    if bundle.get("extra"):
        record.update(bundle["extra"])

    print(CELL_MARKER + json.dumps(record), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Parent orchestrator (no torch import / no CUDA context)
# ---------------------------------------------------------------------------


def _worker_env(fso_path: str | None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if fso_path:
        env["PYTHONPATH"] = os.path.abspath(fso_path)
    return env


def _format_live_line(idx: int, total: int, rec: dict[str, Any]) -> str:
    suite = rec["suite"]
    cell = rec["cell"]
    regime = rec["cache_regime"]
    if rec.get("error"):
        return f"[{idx:02d}/{total:02d}] {suite:9s} {cell:44s} {regime:9s} ERROR: {rec['error'][:90]}"
    us = rec["graph_us"]
    tf_s = f"{rec['tflops']:6.1f} TF ({rec['mfu_pct_2407']:5.1f}%)" if rec["tflops"] is not None else "       —        "
    bw_s = f"{rec['gbps']:6.1f} GB/s" if rec["gbps"] is not None else "     —     "
    mbu_s = f"({rec['mbu_pct_dram']:5.1f}%)" if rec["mbu_pct_dram"] is not None else "(  —  )"
    clk_s = f"{rec['sm_clock_mhz']:6.0f}MHz" if rec["sm_clock_mhz"] is not None else "    —   "
    if rec["replay_ok"] is True:
        rep_s = "EXACT" if rec.get("replay_exact") else "PASS "
    elif rec["replay_ok"] is False:
        rep_s = "FAIL!"
    else:
        rep_s = "  —  "
    return (
        f"[{idx:02d}/{total:02d}] {suite:9s} {cell:44s} {regime:9s} "
        f"{us:8.2f}us  {tf_s}  {bw_s} {mbu_s}  {clk_s}  rep={rep_s}"
    )


def _run_orchestrator(args: argparse.Namespace) -> int:
    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s not in ALL_SUITES:
            raise SystemExit(f"Unknown suite {s!r}; valid suites: {', '.join(ALL_SUITES)}")

    regimes: list[str] = []
    if args.cold_dram:
        regimes.append("cold_dram")
    if args.l2_hot:
        regimes.append("l2_hot")
    if not regimes:
        regimes = ["cold_dram"]

    cells = build_cell_plan(suites, regimes, cell_filter=args.cell_filter)
    if not cells:
        raise SystemExit("No cells selected (check --suites / --cell-filter).")

    if args.list or args.dry_run:
        print(
            f"# Plan: {len(cells)} cells | suites={','.join(suites)} | regimes={','.join(regimes)} "
            f"| verify_replay={args.verify_replay} | fso_path={args.fso_path or '<env>'}"
        )
        for i, c in enumerate(cells, 1):
            print(f"  [{i:02d}/{len(cells):02d}] {c['suite']:9s} {c['cache_regime']:9s} {c['cell']}")
        return 0

    env = _worker_env(args.fso_path)
    script = os.path.abspath(__file__)

    # Probe device and verified fso installation in a clean subprocess
    probe_cmd = [sys.executable, script, "--probe"]
    if args.fso_path:
        probe_cmd += ["--fso-path", args.fso_path]
    pr = subprocess.run(probe_cmd, env=env, capture_output=True, text=True, timeout=60)
    probe_line = next((l for l in pr.stdout.splitlines() if l.startswith(PROBE_MARKER)), None)
    if pr.returncode != 0 or probe_line is None:
        sys.stderr.write(f"Probe failed (rc={pr.returncode}):\n{pr.stdout}\n{pr.stderr}\n")
        return 1
    probe = json.loads(probe_line[len(PROBE_MARKER):])

    meta: dict[str, Any] = {
        "kind": "meta",
        "schema_version": 1,
        "timestamp_utc": _utc_iso(),
        "machine": args.machine,
        "device_name": probe["device_name"],
        "sm": probe["sm"],
        "sm_count": probe["sm_count"],
        "l2_bytes": probe["l2_bytes"],
        "peak_tflops_2407": SM120_PEAK_TFLOPS_2407,
        "peak_gbps_dram": SM120_PEAK_GBPS_DRAM,
        "cold_dram_min_pool_mib": int(args.cold_min_mib),
        "fso_path": os.path.abspath(args.fso_path) if args.fso_path else probe["fso_file"],
        "fso_file": probe["fso_file"],
        "fso_version": probe["fso_version"],
        "fso_build_info": probe["fso_build_info"],
        "git_commit": probe["git_commit"],
        "torch_version": probe["torch_version"],
        "driver_version": probe["driver_version"],
        "suites": suites,
        "regimes": regimes,
        "verify_replay": bool(args.verify_replay),
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "iters": int(args.iters),
    }

    print(
        f"# RTX 5090 SM120 Bench | {meta['device_name']} ({meta['sm']}, L2={meta['l2_bytes'] // MIB} MiB) "
        f"| fso={meta['fso_version']} ({meta['git_commit']}) | {len(cells)} cells"
    )
    print(
        f"# Ceilings: {SM120_PEAK_TFLOPS_2407} TF @ 2407 MHz | {SM120_PEAK_GBPS_DRAM} GB/s GDDR7 "
        f"| regimes={','.join(regimes)} | verify_replay={args.verify_replay}"
    )

    out_f = None
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        out_f = open(args.out, "w", encoding="utf-8")
        out_f.write(json.dumps(meta) + "\n")
        out_f.flush()

    n_errors = 0
    n_replay_fail = 0
    try:
        for i, cell in enumerate(cells, 1):
            wcmd = [
                sys.executable,
                script,
                "--worker",
                "--cell-json",
                json.dumps(cell),
                "--warmup",
                str(args.warmup),
                "--repeats",
                str(args.repeats),
                "--iters",
                str(args.iters),
                "--cold-min-mib",
                str(args.cold_min_mib),
                "--warm-ms",
                str(args.warm_ms),
                "--git-commit",
                probe["git_commit"],
            ]
            if args.fso_path:
                wcmd += ["--fso-path", args.fso_path]
            if args.verify_replay:
                wcmd.append("--verify-replay")

            try:
                wr = subprocess.run(wcmd, env=env, capture_output=True, text=True, timeout=args.timeout)
                cline = next((l for l in wr.stdout.splitlines() if l.startswith(CELL_MARKER)), None)
                if wr.returncode != 0 or cline is None:
                    err_lines = [l for l in (wr.stderr or wr.stdout).splitlines() if l.strip()]
                    err_msg = err_lines[-1] if err_lines else f"worker exited with rc={wr.returncode}"
                    rec: dict[str, Any] = {
                        "suite": cell["suite"],
                        "cell": cell["cell"],
                        "cache_regime": cell["cache_regime"],
                        "graph_us": None,
                        "tflops": None,
                        "mfu_pct_2407": None,
                        "gbps": None,
                        "mbu_pct_dram": None,
                        "sm_clock_mhz": None,
                        "replay_ok": False if args.verify_replay else None,
                        "git_commit": probe["git_commit"],
                        "error": err_msg[:400],
                    }
                    n_errors += 1
                else:
                    rec = json.loads(cline[len(CELL_MARKER):])
                    if rec.get("replay_ok") is False:
                        n_replay_fail += 1
            except subprocess.TimeoutExpired:
                rec = {
                    "suite": cell["suite"],
                    "cell": cell["cell"],
                    "cache_regime": cell["cache_regime"],
                    "graph_us": None,
                    "tflops": None,
                    "mfu_pct_2407": None,
                    "gbps": None,
                    "mbu_pct_dram": None,
                    "sm_clock_mhz": None,
                    "replay_ok": False if args.verify_replay else None,
                    "git_commit": probe["git_commit"],
                    "error": f"worker timeout after {args.timeout}s",
                }
                n_errors += 1

            print(_format_live_line(i, len(cells), rec), flush=True)
            if rec.get("replay_ok") is False and rec.get("replay_error"):
                print(f"    REPLAY_FAIL: {rec['replay_error']}", flush=True)
            if out_f is not None:
                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
    finally:
        if out_f is not None:
            out_f.close()

    if args.out:
        print(f"\nWrote {len(cells)} cells -> {args.out}")
    if n_errors or n_replay_fail:
        print(f"FINISHED WITH FAILURES: errors={n_errors}, replay_failures={n_replay_fail}", file=sys.stderr)
        return 1
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="RTX 5090 (sm_120) MFU & Cold-DRAM MBU benchmark harness for fish-scales-ops."
    )
    ap.add_argument(
        "--fso-path",
        type=str,
        default=None,
        help="Path to fish_scales_ops Python root (e.g. /home/aniya/fso_v2/python or /home/aniya/fso-030-kit/python).",
    )
    ap.add_argument("--out", type=str, default=None, help="Output JSONL path.")
    ap.add_argument(
        "--suites",
        type=str,
        default=",".join(ALL_SUITES),
        help=f"Comma-separated suites to run (default: {','.join(ALL_SUITES)}).",
    )
    ap.add_argument(
        "--cold-dram",
        action="store_true",
        help="Run cold-DRAM regime rotating buffer pools > max(160 MiB, 2*L2). Enabled by default if --l2-hot is not passed.",
    )
    ap.add_argument(
        "--l2-hot",
        action="store_true",
        help="Also (or exclusively) run single-copy L2-hot graph regime (mbu_pct_dram is always recorded as null).",
    )
    ap.add_argument(
        "--verify-replay",
        action="store_true",
        help="After graph timing, mutate inputs in-place with fresh random data, replay graph, and assert elementwise parity vs fresh eager.",
    )
    ap.add_argument("--machine", type=str, default="5090", help="Machine label recorded in metadata (default: 5090).")
    ap.add_argument("--cell-filter", type=str, default=None, help="Optional regex filter on cell name.")
    ap.add_argument("--warmup", type=int, default=15, help="Eager warmup iterations before graph capture (default: 15).")
    ap.add_argument("--repeats", type=int, default=3, help="Timed replay rounds for median (default: 3).")
    ap.add_argument(
        "--iters",
        type=int,
        default=0,
        help="Graph replays per timed round (default: 0 = auto-sized to >= 25 ms/round, clamped [5, 200]).",
    )
    ap.add_argument(
        "--cold-min-mib",
        type=int,
        default=COLD_DRAM_MIN_POOL_MIB_DEFAULT,
        help=f"Minimum rotated pool size in MiB for cold-DRAM (default: {COLD_DRAM_MIN_POOL_MIB_DEFAULT}; actual floor is max(this, 2*L2)).",
    )
    ap.add_argument("--warm-ms", type=int, default=0, help="Optional DVFS settle spin ms before timing (default: 0).")
    ap.add_argument("--timeout", type=int, default=600, help="Per-cell subprocess timeout in seconds (default: 600).")
    ap.add_argument("--list", action="store_true", help="Print planned cell list without running on GPU.")
    ap.add_argument("--dry-run", action="store_true", help="Alias for --list (no GPU touched).")
    # Internal subprocess flags
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--cell-json", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--git-commit", type=str, default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.probe:
        return _run_probe(args)
    if args.worker:
        return _run_worker(args)
    return _run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
