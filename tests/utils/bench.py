"""Gold-standard GPU kernel benchmark utility following ``gpu-kernel-perf/SKILL.md``.

Key invariants:
- Multi-arch ``GPU_SPECS`` table (sm_120a RTX 5090, sm_103a B300, sm_100a B200, sm_90a H200).
- Mandatory Cold-L2 buffer rotation for memory-bound workloads (``>= 2x L2`` floor, ``3x L2`` target);
  ``mbu_spec_pct`` and ``mbu_copy_floor_pct`` are strictly ``None`` whenever ``l2_hot=True``.
- All CUDA Graph warmup, capture, replay, events (``e0.record(s)``/``e1.record(s)``), and post-timing
  in-place mutation replay verification execute strictly inside ``with torch.cuda.stream(s):``.
- Live SM clock / power / temperature telemetry via ``pynvml`` with ``nvidia-smi -i <UUID> -lms 50``
  fallback respecting ``CUDA_VISIBLE_DEVICES``.
- Same-session Cold-Copy-Floor calibration via ``measure_copy_floor_gbps()``.
- Physical Sanity Alarm when ``mfu_live_pct > 95`` or ``mbu_copy_floor_pct > 100``.
- Never invokes ``flock`` or ``gpulock`` internally.
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import shutil
import statistics
import subprocess
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from .check import cosine_sim, rel_l2

MIB = 1024 * 1024


@dataclasses.dataclass(frozen=True)
class GpuSpec:
    arch: str
    name: str
    sm_major: int
    sm_minor: int
    sm_count: int
    boost_clk_mhz: float
    peak_fp8_tflops: float
    peak_fp8_f32_tflops: float
    peak_bf16_tflops: float
    peak_dram_gbps: float
    l2_bytes: int
    link_ceiling_gbps: float


GPU_SPECS: dict[str, GpuSpec] = {
    "sm_120a": GpuSpec(
        arch="sm_120a",
        name="NVIDIA GeForce RTX 5090",
        sm_major=12,
        sm_minor=0,
        sm_count=170,
        boost_clk_mhz=2407.0,
        peak_fp8_tflops=838.0,
        peak_fp8_f32_tflops=419.0,
        peak_bf16_tflops=209.5,
        peak_dram_gbps=1792.0,
        l2_bytes=96 * MIB,
        link_ceiling_gbps=55.6,
    ),
    "sm_103a": GpuSpec(
        arch="sm_103a",
        name="NVIDIA B300 SXM6",
        sm_major=10,
        sm_minor=3,
        sm_count=148,
        boost_clk_mhz=2032.0,
        peak_fp8_tflops=4927.3,
        peak_fp8_f32_tflops=4927.3,
        peak_bf16_tflops=2463.65,
        peak_dram_gbps=8000.0,
        l2_bytes=int(126.5 * MIB),
        link_ceiling_gbps=900.0,
    ),
    "sm_100a": GpuSpec(
        arch="sm_100a",
        name="NVIDIA B200 SXM",
        sm_major=10,
        sm_minor=0,
        sm_count=148,
        boost_clk_mhz=1837.0,
        peak_fp8_tflops=4454.5,
        peak_fp8_f32_tflops=4454.5,
        peak_bf16_tflops=2227.2,
        peak_dram_gbps=8000.0,
        l2_bytes=126 * MIB,
        link_ceiling_gbps=900.0,
    ),
    "sm_90a": GpuSpec(
        arch="sm_90a",
        name="NVIDIA H200 SXM",
        sm_major=9,
        sm_minor=0,
        sm_count=132,
        boost_clk_mhz=1980.0,
        peak_fp8_tflops=1979.0,
        peak_fp8_f32_tflops=1979.0,
        peak_bf16_tflops=989.0,
        peak_dram_gbps=4800.0,
        l2_bytes=50 * MIB,
        link_ceiling_gbps=450.0,
    ),
}


def get_gpu_spec(device=None) -> GpuSpec:
    """Resolve ``GpuSpec`` for the active CUDA device, adjusting live L2 / SM count when available."""
    if not torch.cuda.is_available():
        return GPU_SPECS["sm_120a"]
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    major, minor = torch.cuda.get_device_capability(idx)
    props = torch.cuda.get_device_properties(idx)
    live_sm = int(props.multi_processor_count)
    live_l2 = int(getattr(props, "L2_cache_size", 0) or 0)
    dev_name = str(props.name)

    if major == 12:
        base = GPU_SPECS["sm_120a"]
    elif major == 10 and minor >= 3:
        base = GPU_SPECS["sm_103a"]
    elif major == 10:
        base = GPU_SPECS["sm_100a"]
    elif major == 9:
        base = GPU_SPECS["sm_90a"]
        if "H100" in dev_name and "H200" not in dev_name:
            base = dataclasses.replace(base, name=dev_name, peak_dram_gbps=3350.0)
    else:
        return GpuSpec(
            arch=f"sm_{major}{minor}",
            name=dev_name,
            sm_major=major,
            sm_minor=minor,
            sm_count=live_sm,
            boost_clk_mhz=1800.0,
            peak_fp8_tflops=1000.0,
            peak_fp8_f32_tflops=1000.0,
            peak_bf16_tflops=500.0,
            peak_dram_gbps=2000.0,
            l2_bytes=live_l2 or (64 * MIB),
            link_ceiling_gbps=100.0,
        )

    sm_scale = (live_sm / base.sm_count) if (live_sm > 0 and base.sm_count > 0 and live_sm != base.sm_count) else 1.0
    return dataclasses.replace(
        base,
        name=dev_name,
        sm_major=major,
        sm_minor=minor,
        sm_count=live_sm or base.sm_count,
        peak_fp8_tflops=round(base.peak_fp8_tflops * sm_scale, 2),
        peak_fp8_f32_tflops=round(base.peak_fp8_f32_tflops * sm_scale, 2),
        peak_bf16_tflops=round(base.peak_bf16_tflops * sm_scale, 2),
        l2_bytes=live_l2 if live_l2 > 0 else base.l2_bytes,
    )


def compute_cold_rotations(
    unit_bytes: int,
    l2_bytes: int,
    target_mult: float = 3.0,
    min_mult: float = 2.0,
    max_r: int = 256,
    *,
    full_copy_bytes: int | None = None,
    vram_budget_bytes: int | None = None,
) -> int:
    """Compute buffer rotation count ``R`` so ``R * unit_bytes >= target_mult * l2_bytes``."""
    unit = max(int(unit_bytes), 1)
    l2 = max(int(l2_bytes), 1)
    target_bytes = float(target_mult) * l2
    r = max(2, min(int(max_r), int(math.ceil(target_bytes / unit))))

    if full_copy_bytes and vram_budget_bytes and full_copy_bytes > 0:
        cap = max(1, int(vram_budget_bytes // int(full_copy_bytes)))
        min_r = min(int(max_r), max(1, int(math.ceil(float(min_mult) * l2 / unit))))
        if cap < r:
            r = max(min(r, cap), 1)
        if r < min_r and cap >= min_r:
            r = min_r
    return max(1, r)


def clone_preserve_layout(t: torch.Tensor) -> torch.Tensor:
    """Clone ``t`` while preserving exact shape and non-contiguous strides (e.g. N-fastest scales)."""
    out = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


def _resolve_nvidia_smi_target(device=None) -> str | None:
    if torch.cuda.is_available():
        idx = torch.cuda.current_device() if device is None else (
            int(device.index) if isinstance(device, torch.device) and device.index is not None else int(device)
        )
        try:
            props = torch.cuda.get_device_properties(idx)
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


@dataclasses.dataclass
class TelemetrySummary:
    sm_mhz: float | None = None
    max_sm_mhz: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    temp_c: float | None = None
    num_samples: int = 0


class SmTelemetrySampler:
    """Concurrent GPU SM clock / power / temp sampler (pynvml with nvidia-smi fallback)."""

    def __init__(self, device=None, interval_ms: int = 50) -> None:
        self.device = device
        self.interval_ms = max(20, int(interval_ms))
        self.target = _resolve_nvidia_smi_target(device)
        self.nvidia_smi = shutil.which("nvidia-smi")

        self._sm_samples: list[float] = []
        self._max_sm_samples: list[float] = []
        self._pwr_samples: list[float] = []
        self._plim_samples: list[float] = []
        self._temp_samples: list[float] = []

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._nvml = None
        self._nvml_handle = None

    def _try_init_nvml(self) -> bool:
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            handle = None
            if self.target and self.target.startswith("GPU-"):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(self.target.encode("utf-8"))
                except Exception:  # noqa: BLE001
                    handle = None
            if handle is None:
                idx = 0
                if torch.cuda.is_available() and isinstance(self.device, torch.device) and self.device.index is not None:
                    idx = int(self.device.index)
                elif isinstance(self.device, int):
                    idx = self.device
                cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                if cvd:
                    parts = [p.strip() for p in cvd.split(",") if p.strip()]
                    if idx < len(parts):
                        tok = parts[idx]
                        if tok.startswith("GPU-"):
                            handle = pynvml.nvmlDeviceGetHandleByUUID(tok.encode("utf-8"))
                        elif tok.isdigit():
                            handle = pynvml.nvmlDeviceGetHandleByIndex(int(tok))
                if handle is None:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            self._nvml = pynvml
            self._nvml_handle = handle
            return True
        except Exception:  # noqa: BLE001
            self._nvml = None
            self._nvml_handle = None
            return False

    def _record_sample(
        self,
        sm: float | None,
        max_sm: float | None,
        pwr: float | None,
        plim: float | None,
        temp: float | None,
    ) -> None:
        if sm is not None and math.isfinite(sm) and sm > 0:
            self._sm_samples.append(sm)
        if max_sm is not None and math.isfinite(max_sm) and max_sm > 0:
            self._max_sm_samples.append(max_sm)
        if pwr is not None and math.isfinite(pwr) and pwr >= 0:
            self._pwr_samples.append(pwr)
        if plim is not None and math.isfinite(plim) and plim > 0:
            self._plim_samples.append(plim)
        if temp is not None and math.isfinite(temp) and temp > 0:
            self._temp_samples.append(temp)

    def start(self) -> None:
        if self._try_init_nvml():
            def _nvml_loop() -> None:
                nv = self._nvml
                h = self._nvml_handle
                while not self._stop.is_set():
                    try:
                        sm = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
                        max_sm = float(nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM))
                        pwr = float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0
                        plim = float(nv.nvmlDeviceGetEnforcedPowerLimit(h)) / 1000.0
                        temp = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
                        self._record_sample(sm, max_sm, pwr, plim, temp)
                    except Exception:  # noqa: BLE001
                        pass
                    self._stop.wait(self.interval_ms / 1000.0)

            self._thread = threading.Thread(target=_nvml_loop, daemon=True)
            self._thread.start()
            return

        if not self.nvidia_smi:
            return

        cmd = [self.nvidia_smi]
        if self.target:
            cmd += ["-i", self.target]
        cmd += [
            "--query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
            )
        except Exception:  # noqa: BLE001
            self._proc = None
            return

        def _smi_reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._stop.is_set():
                    break
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) < 5:
                    continue
                vals: list[float | None] = []
                for p in parts[:5]:
                    try:
                        vals.append(float(p))
                    except ValueError:
                        vals.append(None)
                self._record_sample(vals[0], vals[1], vals[2], vals[3], vals[4])

        self._thread = threading.Thread(target=_smi_reader, daemon=True)
        self._thread.start()

    def stop(self) -> TelemetrySummary:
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
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
            self._nvml = None

        if not self._sm_samples and self.nvidia_smi:
            try:
                cmd = [self.nvidia_smi]
                if self.target:
                    cmd += ["-i", self.target]
                cmd += [
                    "--query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ]
                out = subprocess.check_output(cmd, text=True, timeout=3).strip().splitlines()[0]
                parts = [p.strip() for p in out.split(",")]
                if len(parts) >= 5:
                    vals = []
                    for p in parts[:5]:
                        try:
                            vals.append(float(p))
                        except ValueError:
                            vals.append(None)
                    self._record_sample(vals[0], vals[1], vals[2], vals[3], vals[4])
            except Exception:  # noqa: BLE001
                pass

        return TelemetrySummary(
            sm_mhz=round(statistics.median(self._sm_samples), 1) if self._sm_samples else None,
            max_sm_mhz=round(statistics.median(self._max_sm_samples), 1) if self._max_sm_samples else None,
            power_w=round(statistics.median(self._pwr_samples), 1) if self._pwr_samples else None,
            power_limit_w=round(statistics.median(self._plim_samples), 1) if self._plim_samples else None,
            temp_c=round(statistics.median(self._temp_samples), 1) if self._temp_samples else None,
            num_samples=len(self._sm_samples),
        )


def measure_copy_floor_gbps(device=None, min_bytes: int = 512 * MIB) -> float:
    """Measure same-session Cold-L2 D2D copy floor bandwidth in GB/s."""
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    buf_bytes = min(int(min_bytes), max(256 * MIB, int(free_bytes * 0.25)))
    n_elems = buf_bytes // 4
    actual_bytes = n_elems * 4
    src = torch.empty((n_elems,), dtype=torch.float32, device=dev).uniform_()
    dst = torch.empty_like(src)

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    times_s: list[float] = []
    with torch.cuda.stream(s):
        for _ in range(5):
            dst.copy_(src)
        s.synchronize()
        for _ in range(9):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s)
            dst.copy_(src)
            e1.record(s)
            e1.synchronize()
            times_s.append(e0.elapsed_time(e1) * 1e-3)
    torch.cuda.current_stream(dev).wait_stream(s)
    del src, dst
    torch.cuda.empty_cache()

    med_s = statistics.median(times_s)
    return (2.0 * actual_bytes / 1e9) / med_s


def _clone_out(out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return clone_preserve_layout(out)
    if isinstance(out, tuple):
        return tuple(_clone_out(x) for x in out)
    if isinstance(out, list):
        return [_clone_out(x) for x in out]
    return out


def _tensors_bit_equal(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            return False
        if a.numel() == 0:
            return True
        it = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        ac = a if a.is_contiguous() else a.contiguous()
        bc = b if b.is_contiguous() else b.contiguous()
        return bool(torch.equal(ac.view(it), bc.view(it)))
    ta = a if isinstance(a, (tuple, list)) else (a,)
    tb = b if isinstance(b, (tuple, list)) else (b,)
    if len(ta) != len(tb):
        return False
    return all(_tensors_bit_equal(x, y) for x, y in zip(ta, tb))


def _verify_mutation_replay(
    pre_out: Any,
    post_out: Any,
    eager_out: Any,
    *,
    require_changed: bool = True,
) -> tuple[bool, str | None]:
    if require_changed and _tensors_bit_equal(pre_out, post_out):
        return False, "replay output unchanged after in-place input mutation (stale capture)"
    if not _tensors_bit_equal(pre_out, eager_out) and _tensors_bit_equal(pre_out, post_out):
        return False, "replay output unchanged after in-place input mutation (stale capture)"
    ta = post_out if isinstance(post_out, (tuple, list)) else (post_out,)
    tb = eager_out if isinstance(eager_out, (tuple, list)) else (eager_out,)
    if len(ta) != len(tb):
        return False, f"output tuple length mismatch {len(ta)} vs {len(tb)}"
    for idx, (a, b) in enumerate(zip(ta, tb)):
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            return False, f"out[{idx}] meta mismatch {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}"
        if a.is_floating_point():
            if not bool(torch.isfinite(a.float()).all()):
                return False, f"out[{idx}] non-finite after replay"
            if not bool(torch.isfinite(b.float()).all()):
                return False, f"out[{idx}] non-finite in eager ref"
        if _tensors_bit_equal(a, b):
            continue
        if not a.is_floating_point() or a.dtype == torch.float8_e4m3fn:
            return False, f"out[{idx}] ({a.dtype}) not bit-exact between replay and eager"
        rl2 = rel_l2(a, b)
        cos = cosine_sim(a, b)
        if not math.isfinite(rl2) or not math.isfinite(cos) or rl2 > 1e-3 or cos < 0.99999:
            return (
                False,
                f"out[{idx}] replay vs eager rl2={rl2:.4e} (max 1e-3) cos={cos:.6f} (min 0.99999)",
            )
    return True, None


def _verify_graph_mutation_replay(
    g: torch.cuda.CUDAGraph,
    s: torch.cuda.Stream,
    outs_holder: list[Any],
    fn_list: Sequence[Callable[[], Any]],
    mutate_verify_fn: Callable[[], None],
    *,
    label: str = "",
) -> tuple[bool, str | None]:
    """Mutate inputs in-place, replay graph, and verify ALL rotation slots ``0..rotations-1``."""
    pre_outs: list[Any] = [_clone_out(o) for o in outs_holder]
    mutate_verify_fn()
    g.replay()
    s.synchronize()
    post_outs: list[Any] = [_clone_out(o) for o in outs_holder]
    prefix = f"{label} " if label else ""
    for slot_idx, fn_i in enumerate(fn_list):
        pre_o = pre_outs[slot_idx]
        post_o = post_outs[slot_idx]
        pre_outs[slot_idx] = None
        post_outs[slot_idx] = None
        eager_o = fn_i()
        s.synchronize()
        ok, err = _verify_mutation_replay(
            pre_o, post_o, eager_o, require_changed=(slot_idx == 0)
        )
        if not ok:
            return False, f"{prefix}slot[{slot_idx}/{len(fn_list)}]: {err}"
    return True, None


@dataclasses.dataclass
class TimingResult:
    us: float
    rounds_us: list[float]
    rotations: int
    cold_bytes: int
    l2_bytes: int
    l2_hot: bool
    telemetry: TelemetrySummary
    replay_ok: bool | None = None
    replay_error: str | None = None


def time_cudagraph(
    fns: Callable[[], Any] | Sequence[Callable[[], Any]],
    *,
    warmup_eager: int = 5,
    warmup_graph: int = 3,
    iters: int = 50,
    rounds: int = 3,
    before_round_fn: Callable[[], None] | None = None,
    mutate_verify_fn: Callable[[], None] | None = None,
    cold_bytes: int = 0,
    l2_bytes: int = 0,
    sample_telemetry: bool = True,
    device=None,
) -> TimingResult:
    """Time ``fns`` via CUDA Graph strictly inside ``with torch.cuda.stream(s):``."""
    fn_list = [fns] if callable(fns) else list(fns)
    if not fn_list:
        raise ValueError("fns must contain at least one callable")
    rotations = len(fn_list)

    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))

    outs_holder: list[Any] = []
    rounds_us: list[float] = []
    replay_ok: bool | None = None
    replay_error: str | None = None
    telemetry = TelemetrySummary()

    with torch.cuda.stream(s):
        for _ in range(warmup_eager):
            for f in fn_list:
                _ = f()
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            outs_holder = [f() for f in fn_list]
        s.synchronize()

        for _ in range(warmup_graph):
            g.replay()
        s.synchronize()

        sampler = SmTelemetrySampler(dev, interval_ms=50) if sample_telemetry else None
        if sampler is not None:
            sampler.start()
        try:
            for _ in range(rounds):
                if before_round_fn is not None:
                    before_round_fn()
                    s.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record(s)
                for _ in range(iters):
                    g.replay()
                e1.record(s)
                e1.synchronize()
                per_call_us = (float(e0.elapsed_time(e1)) * 1000.0) / (iters * rotations)
                rounds_us.append(round(per_call_us, 4))
        finally:
            if sampler is not None:
                telemetry = sampler.stop()

        if mutate_verify_fn is not None:
            replay_ok, replay_error = _verify_graph_mutation_replay(
                g, s, outs_holder, fn_list, mutate_verify_fn
            )
            if not replay_ok:
                raise AssertionError(f"CUDA Graph replay verification failed: {replay_error}")

    torch.cuda.current_stream(dev).wait_stream(s)
    med_us = float(statistics.median(rounds_us))
    l2_hot = bool(l2_bytes > 0 and cold_bytes < 2 * l2_bytes)

    return TimingResult(
        us=round(med_us, 4),
        rounds_us=rounds_us,
        rotations=rotations,
        cold_bytes=int(cold_bytes),
        l2_bytes=int(l2_bytes),
        l2_hot=l2_hot,
        telemetry=telemetry,
        replay_ok=replay_ok,
        replay_error=replay_error,
    )


@dataclasses.dataclass
class BenchResult:
    workload: str
    us: float
    flops: float = 0.0
    nbytes: float = 0.0
    l2_hot: bool = False
    rotations: int = 1
    cold_bytes: int = 0
    gpu_spec: GpuSpec | None = None
    live_sm_mhz: float | None = None
    power_w: float | None = None
    temp_c: float | None = None
    copy_floor_gbps: float | None = None
    busbw_gbps: float | None = None
    baseline_us: float | None = None
    baseline_label: str = "0.3.0"
    replay_ok: bool | None = None
    notes: str = ""

    @property
    def tflops(self) -> float | None:
        if self.flops <= 0 or self.us <= 0:
            return None
        return float(self.flops) / (float(self.us) * 1e6)

    @property
    def gbps(self) -> float | None:
        if self.nbytes <= 0 or self.us <= 0:
            return None
        return float(self.nbytes) / (float(self.us) * 1e3)

    @property
    def mfu_boost_pct(self) -> float | None:
        tf = self.tflops
        if tf is None or self.gpu_spec is None or self.gpu_spec.peak_fp8_tflops <= 0:
            return None
        return 100.0 * tf / self.gpu_spec.peak_fp8_tflops

    @property
    def mfu_live_pct(self) -> float | None:
        tf = self.tflops
        if (
            tf is None
            or self.gpu_spec is None
            or self.live_sm_mhz is None
            or self.live_sm_mhz <= 0
            or self.gpu_spec.boost_clk_mhz <= 0
        ):
            return None
        live_peak = self.gpu_spec.peak_fp8_tflops * (self.live_sm_mhz / self.gpu_spec.boost_clk_mhz)
        return 100.0 * tf / live_peak if live_peak > 0 else None

    @property
    def mbu_spec_pct(self) -> float | None:
        if self.l2_hot:
            return None
        bw = self.gbps
        if bw is None or self.gpu_spec is None or self.gpu_spec.peak_dram_gbps <= 0:
            return None
        return 100.0 * bw / self.gpu_spec.peak_dram_gbps

    @property
    def mbu_copy_floor_pct(self) -> float | None:
        if self.l2_hot:
            return None
        bw = self.gbps
        if bw is None or self.copy_floor_gbps is None or self.copy_floor_gbps <= 0:
            return None
        return 100.0 * bw / self.copy_floor_gbps

    @property
    def speedup(self) -> float | None:
        if self.baseline_us is None or self.baseline_us <= 0 or self.us <= 0:
            return None
        return self.baseline_us / self.us

    def sanity_warnings(self) -> list[str]:
        msgs: list[str] = []
        if self.mfu_live_pct is not None and self.mfu_live_pct > 95.0:
            msgs.append(
                f"PHYSICAL SANITY ALARM ({self.workload}): mfu_live_pct={self.mfu_live_pct:.1f}% > 95%"
            )
        if self.mbu_spec_pct is not None and self.mbu_spec_pct > 100.0:
            msgs.append(
                f"PHYSICAL SANITY ALARM ({self.workload}): mbu_spec_pct={self.mbu_spec_pct:.1f}% > 100%"
            )
        return msgs

    def check_physical_sanity(self, *, raise_on_alarm: bool = False) -> None:
        msgs = self.sanity_warnings()
        for m in msgs:
            if raise_on_alarm:
                raise AssertionError(m)
            warnings.warn(m, RuntimeWarning, stacklevel=2)
        # Informational notice when read-dominant kernels legitimately exceed 1:1 copy_floor
        # while remaining strictly below 100% hardware DRAM Spec (e.g. GDDR7 read/write asymmetry).
        if not msgs and self.mbu_copy_floor_pct is not None and self.mbu_copy_floor_pct > 100.0:
            warnings.warn(
                f"INFO ({self.workload}): mbu_copy_floor_pct={self.mbu_copy_floor_pct:.1f}% > 100% "
                f"(mbu_spec_pct={self.mbu_spec_pct:.1f}% <= 100%; read-dominant GDDR/HBM asymmetry)",
                RuntimeWarning,
                stacklevel=2,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload": self.workload,
            "us": round(self.us, 3),
            "tflops": round(self.tflops, 2) if self.tflops is not None else None,
            "gbps": round(self.gbps, 1) if self.gbps is not None else None,
            "mfu_boost_pct": round(self.mfu_boost_pct, 1) if self.mfu_boost_pct is not None else None,
            "mfu_live_pct": round(self.mfu_live_pct, 1) if self.mfu_live_pct is not None else None,
            "mbu_spec_pct": round(self.mbu_spec_pct, 1) if self.mbu_spec_pct is not None else None,
            "mbu_copy_floor_pct": round(self.mbu_copy_floor_pct, 1) if self.mbu_copy_floor_pct is not None else None,
            "busbw_gbps": round(self.busbw_gbps, 2) if self.busbw_gbps is not None else None,
            "live_sm_mhz": self.live_sm_mhz,
            "power_w": self.power_w,
            "temp_c": self.temp_c,
            "copy_floor_gbps": round(self.copy_floor_gbps, 1) if self.copy_floor_gbps is not None else None,
            "l2_hot": self.l2_hot,
            "rotations": self.rotations,
            "cold_bytes": self.cold_bytes,
            "baseline_us": round(self.baseline_us, 3) if self.baseline_us is not None else None,
            "speedup": round(self.speedup, 3) if self.speedup is not None else None,
            "replay_ok": self.replay_ok,
            "notes": self.notes,
        }


def make_bench_result(
    workload: str,
    timing: TimingResult,
    *,
    flops: float = 0.0,
    nbytes: float = 0.0,
    gpu_spec: GpuSpec | None = None,
    copy_floor_gbps: float | None = None,
    baseline_us: float | None = None,
    baseline_label: str = "0.3.0",
    notes: str = "",
) -> BenchResult:
    """Build a ``BenchResult`` from a ``TimingResult`` and emit physical sanity warnings if tripped."""
    res = BenchResult(
        workload=workload,
        us=timing.us,
        flops=flops,
        nbytes=nbytes,
        l2_hot=timing.l2_hot,
        rotations=timing.rotations,
        cold_bytes=timing.cold_bytes,
        gpu_spec=gpu_spec,
        live_sm_mhz=timing.telemetry.sm_mhz,
        power_w=timing.telemetry.power_w,
        temp_c=timing.telemetry.temp_c,
        copy_floor_gbps=copy_floor_gbps,
        baseline_us=baseline_us,
        baseline_label=baseline_label,
        replay_ok=timing.replay_ok,
        notes=notes,
    )
    res.check_physical_sanity(raise_on_alarm=False)
    return res


def bench_abba(
    fns_a: Callable[[], Any] | Sequence[Callable[[], Any]],
    fns_b: Callable[[], Any] | Sequence[Callable[[], Any]],
    *,
    warmup_eager: int = 5,
    warmup_graph: int = 3,
    iters: int = 50,
    rounds: int = 4,
    mutate_verify_fn: Callable[[], None] | None = None,
    mutate_verify_fn_a: Callable[[], None] | None = None,
    mutate_verify_fn_b: Callable[[], None] | None = None,
    cold_bytes: int = 0,
    l2_bytes: int = 0,
    device=None,
) -> tuple[TimingResult, TimingResult]:
    """Interleaved A-B-B-A CUDA Graph benchmark canceling thermal/clock drift."""
    list_a = [fns_a] if callable(fns_a) else list(fns_a)
    list_b = [fns_b] if callable(fns_b) else list(fns_b)
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))

    us_a: list[float] = []
    us_b: list[float] = []
    outs_a: list[Any] = []
    outs_b: list[Any] = []
    replay_ok_a: bool | None = None
    replay_err_a: str | None = None
    replay_ok_b: bool | None = None
    replay_err_b: str | None = None
    telemetry = TelemetrySummary()

    with torch.cuda.stream(s):
        for _ in range(warmup_eager):
            for f in list_a:
                _ = f()
            for f in list_b:
                _ = f()
        s.synchronize()

        ga = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga, stream=s):
            outs_a = [f() for f in list_a]
        gb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gb, stream=s):
            outs_b = [f() for f in list_b]
        s.synchronize()

        for _ in range(warmup_graph):
            ga.replay()
            gb.replay()
        s.synchronize()

        sampler = SmTelemetrySampler(dev, interval_ms=50)
        sampler.start()
        try:
            for r in range(rounds):
                seq = (("a", ga, len(list_a)), ("b", gb, len(list_b))) if (r % 2 == 0) else (
                    ("b", gb, len(list_b)),
                    ("a", ga, len(list_a)),
                )
                for tag, g, rot in seq:
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(s)
                    for _ in range(iters):
                        g.replay()
                    e1.record(s)
                    e1.synchronize()
                    val = round((float(e0.elapsed_time(e1)) * 1000.0) / (iters * rot), 4)
                    (us_a if tag == "a" else us_b).append(val)
        finally:
            telemetry = sampler.stop()

        mut_a = mutate_verify_fn_a if mutate_verify_fn_a is not None else mutate_verify_fn
        mut_b = mutate_verify_fn_b if mutate_verify_fn_b is not None else mutate_verify_fn
        if mut_a is not None:
            replay_ok_a, replay_err_a = _verify_graph_mutation_replay(
                ga, s, outs_a, list_a, mut_a, label="arm A"
            )
            if not replay_ok_a:
                raise AssertionError(f"CUDA Graph replay verification failed: {replay_err_a}")
        if mut_b is not None:
            replay_ok_b, replay_err_b = _verify_graph_mutation_replay(
                gb, s, outs_b, list_b, mut_b, label="arm B"
            )
            if not replay_ok_b:
                raise AssertionError(f"CUDA Graph replay verification failed: {replay_err_b}")

    torch.cuda.current_stream(dev).wait_stream(s)
    l2_hot = bool(l2_bytes > 0 and cold_bytes < 2 * l2_bytes)
    res_a = TimingResult(
        us=round(float(statistics.median(us_a)), 4),
        rounds_us=us_a,
        rotations=len(list_a),
        cold_bytes=int(cold_bytes),
        l2_bytes=int(l2_bytes),
        l2_hot=l2_hot,
        telemetry=telemetry,
        replay_ok=replay_ok_a,
        replay_error=replay_err_a,
    )
    res_b = TimingResult(
        us=round(float(statistics.median(us_b)), 4),
        rounds_us=us_b,
        rotations=len(list_b),
        cold_bytes=int(cold_bytes),
        l2_bytes=int(l2_bytes),
        l2_hot=l2_hot,
        telemetry=telemetry,
        replay_ok=replay_ok_b,
        replay_error=replay_err_b,
    )
    return res_a, res_b


def _row_to_dict(r: BenchResult | dict[str, Any]) -> dict[str, Any]:
    return r.to_dict() if isinstance(r, BenchResult) else dict(r)


def _fmt_cell(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "Y" if v else "N"
    if isinstance(v, float):
        return f"{v:.2f}" if abs(v) < 1000.0 else f"{v:.1f}"
    return str(v)


def format_markdown_table(rows: Sequence[BenchResult | dict[str, Any]]) -> str:
    """Format benchmark rows into an aligned GitHub-Flavored Markdown table."""
    dicts = [_row_to_dict(r) for r in rows]
    if not dicts:
        return "_No benchmark rows._"
    cols = [
        "workload",
        "us",
        "tflops",
        "mfu_boost_pct",
        "mfu_live_pct",
        "gbps",
        "busbw_gbps",
        "mbu_spec_pct",
        "mbu_copy_floor_pct",
        "live_sm_mhz",
        "speedup",
    ]
    present = [c for c in cols if any(d.get(c) is not None for d in dicts)]
    if not present:
        present = list(dicts[0].keys())

    str_rows = [[_fmt_cell(d.get(c)) for c in present] for d in dicts]
    widths = [max(len(c), *(len(sr[i]) for sr in str_rows)) for i, c in enumerate(present)]
    header = "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(present)) + " |"
    sep = "| " + " | ".join(
        ("-" * widths[i]) if i == 0 else ("-" * max(2, widths[i] - 1) + ":")
        for i in range(len(present))
    ) + " |"
    lines = [header, sep]
    for sr in str_rows:
        lines.append(
            "| "
            + " | ".join(
                sr[i].ljust(widths[i]) if i == 0 else sr[i].rjust(widths[i])
                for i in range(len(present))
            )
            + " |"
        )
    return "\n".join(lines)


def format_issue_comparison_table(rows: Sequence[dict[str, Any] | tuple[str, Any, Any]]) -> str:
    """Render exact 3-column GitHub comparison table: ``Workload | 0.3.0 | V2``."""
    parsed: list[tuple[str, str, str]] = []
    for row in rows:
        if isinstance(row, dict):
            wl = str(row.get("workload") or row.get("Workload") or "")
            v030 = str(row.get("0.3.0") if "0.3.0" in row else row.get("v030", "—"))
            v2 = str(row.get("V2") if "V2" in row else row.get("v2", "—"))
            parsed.append((wl, v030, v2))
        else:
            parsed.append((str(row[0]), str(row[1]), str(row[2])))

    headers = ("Workload", "0.3.0", "V2")
    w0 = max(len(headers[0]), *(len(r[0]) for r in parsed)) if parsed else len(headers[0])
    w1 = max(len(headers[1]), *(len(r[1]) for r in parsed)) if parsed else len(headers[1])
    w2 = max(len(headers[2]), *(len(r[2]) for r in parsed)) if parsed else len(headers[2])
    lines = [
        f"| {headers[0].ljust(w0)} | {headers[1].rjust(w1)} | {headers[2].rjust(w2)} |",
        f"| {'-' * w0} | {'-' * (w1 - 1)}: | {'-' * (w2 - 1)}: |",
    ]
    for a, b, c in parsed:
        lines.append(f"| {a.ljust(w0)} | {b.rjust(w1)} | {c.rjust(w2)} |")
    return "\n".join(lines)


def write_csv(rows: Sequence[BenchResult | dict[str, Any]], path: str | os.PathLike[str]) -> Path:
    """Write benchmark rows to CSV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    dicts = [_row_to_dict(r) for r in rows]
    if not dicts:
        p.write_text("", encoding="utf-8")
        return p
    fieldnames = list(dicts[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for d in dicts:
            writer.writerow(d)
    return p


def write_jsonl(rows: Sequence[BenchResult | dict[str, Any]], path: str | os.PathLike[str]) -> Path:
    """Write benchmark rows to JSONL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    dicts = [_row_to_dict(r) for r in rows]
    with open(p, "w", encoding="utf-8") as f:
        for d in dicts:
            f.write(json.dumps(d) + "\n")
    return p


__all__ = [
    "GpuSpec",
    "GPU_SPECS",
    "get_gpu_spec",
    "compute_cold_rotations",
    "clone_preserve_layout",
    "TelemetrySummary",
    "SmTelemetrySampler",
    "measure_copy_floor_gbps",
    "TimingResult",
    "time_cudagraph",
    "BenchResult",
    "make_bench_result",
    "bench_abba",
    "format_markdown_table",
    "format_issue_comparison_table",
    "write_csv",
    "write_jsonl",
]
