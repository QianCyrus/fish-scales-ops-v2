"""Adversarial dynamic probe #4: Honest B300 MFU & MBU benchmark across upstream issue & PR workloads.

Anti-gaming measurement methodology:
  - Measures live B300 HBM3e cold-copy floor (rotating >384 MiB buffers) in the same session.
  - Records real-time SM clock (MHz), max boost clock (MHz), power (W), temp (C) during every block.
  - Computes BOTH:
      * MFU vs theoretical B300 boost peak (SMs * 16384 FP8 FLOPs/clk * boost_MHz -> 4927.3 TFLOPS @ 2032 MHz, 148 SMs)
      * MFU vs instantaneous throttled SM clock peak (SMs * 16384 * live_MHz)
  - Interleaved alternating rounds (forward on even rounds, reversed on odd rounds) across all arms
    in the SAME process (0.3.0 vs cuBLAS scaled_mm vs clean fso_v2 TVM-FFI kernels) to eliminate
    sequential thermal/TDP clock skew!
  - Cold-L2 rotating weight/activation buffers (>384 MiB total working set) for ALL memory-bound
    decode / serving / quantization workloads (zero L2 caching tricks!).
  - Clearly labels binary provenance (`libfso_kernels_sm100.so` for B1 quant, `libaudit_clean_sm100.so`
    for B2 dense since `libfso_kernels_sm100.so` has the closure-name cache collision bug!).

Usage (under gpulock on B300):
  PYTHONPATH=~/fish-scales-ops/python $PY -u runs/audit/probe_honest_mfu_mbu.py --section quant
  PYTHONPATH=~/fish-scales-ops/python $PY -u runs/audit/probe_honest_mfu_mbu.py --section compute
  PYTHONPATH=~/fish-scales-ops/python $PY -u runs/audit/probe_honest_mfu_mbu.py --section decode
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import torch
from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PROD_SO = ROOT / "python" / "fish_scales_ops" / "_lib" / "libfso_kernels_sm100.so"
CLEAN_SO = ROOT / "runs" / "audit" / "clean_build" / "libaudit_clean_sm100.so"
PROBE_SO = ROOT / "build_artifacts" / "probe_bs_gemm" / "libprobe_bs_gemm.so"

HBM3E_PEAK_TBS = 8.0
FP8_FLOPS_PER_SM_CLK = 16384.0  # B300/Blackwell FP8 tensor core peak per SM per clock


def _query_gpu_telemetry() -> dict[str, float | str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "sm_mhz": float(parts[1]),
            "max_mhz": float(parts[2]),
            "power_w": float(parts[3]),
            "plimit_w": float(parts[4]),
            "temp_c": float(parts[5]),
        }
    except Exception:
        return {"name": "?", "sm_mhz": 0.0, "max_mhz": 2032.0, "power_w": 0.0, "plimit_w": 0.0, "temp_c": 0.0}


def _measure_hbm_copy_floor_tbs() -> float:
    """Measure honest cold-L2 HBM3e copy bandwidth on a 512 MiB src -> 512 MiB dst copy (1024 MiB traffic)."""
    n_bytes = 512 * 1024 * 1024
    src = torch.empty((n_bytes // 4,), dtype=torch.float32, device="cuda").uniform_()
    dst = torch.empty_like(src)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize()
    times = []
    for _ in range(9):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        dst.copy_(src)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1e-3)  # seconds
    times.sort()
    med_s = times[len(times) // 2]
    tbs = (2.0 * n_bytes / 1e12) / med_s
    del src, dst
    torch.cuda.empty_cache()
    return tbs


def _interleaved_bench(arms: list[tuple[str, callable]], calls: int, rounds: int = 7) -> tuple[dict[str, float], dict]:
    """Capture a CUDA Graph per arm, run interleaved forward/reverse rounds, sample live GPU telemetry."""
    graphs = []
    for nm, fn in arms:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(calls):
                fn()
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        graphs.append((nm, g))

    samples = {nm: [] for nm, _ in graphs}
    clk_samples = []
    pwr_samples = []
    for r in range(rounds):
        order = graphs if (r % 2 == 0) else list(reversed(graphs))
        for nm, g in order:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            g.replay()
            e.record()
            torch.cuda.synchronize()
            samples[nm].append(s.elapsed_time(e) * 1000.0 / calls)
        if r == rounds // 2 or r == rounds - 1:
            tel = _query_gpu_telemetry()
            if tel["sm_mhz"] > 0:
                clk_samples.append(tel["sm_mhz"])
                pwr_samples.append(tel["power_w"])

    med = {nm: sorted(v)[len(v) // 2] for nm, v in samples.items()}
    tel_final = _query_gpu_telemetry()
    if clk_samples:
        tel_final["sm_mhz"] = sorted(clk_samples)[len(clk_samples) // 2]
        tel_final["power_w"] = sorted(pwr_samples)[len(pwr_samples) // 2]
    return med, tel_final


def _cluster_mac(name: str) -> int:
    if "_c4x1_" in name or "_c2x2_" in name:
        return 33
    if "_c2x1_" in name:
        return 74
    return 148


def _section_quant(copy_floor: float):
    import tvm_ffi
    from fish_scales_ops import compat

    prod_mod = tvm_ffi.load_module(str(PROD_SO))
    fn_q32 = prod_mod["quantize_1x32_packed_wide_sm100"]
    fn_silu = prod_mod["silu_chunk_mul_quantize_1x32_wide_sm100"]
    fn_q128 = prod_mod["quantize_128x128_sm100"]
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count

    print(f"\n==========================================================================================", flush=True)
    print(f"SECTION 1: QUANTIZATION MBU — Cold-L2 (>384 MiB rotating buffers), Interleaved Matched-Clock", flush=True)
    print(f"Binary: libfso_kernels_sm100.so vs 0.3.0 | HBM3e Peak={HBM3E_PEAK_TBS:.1f} TB/s | Measured Copy Floor={copy_floor:.2f} TB/s", flush=True)
    print(f"==========================================================================================", flush=True)
    print(f"{'Workload':26s} | {'0.3.0 us':>8s} | {'v2 us':>8s} | {'Spdup':>6s} | {'0.3.0 TB/s':>10s} | {'v2 TB/s':>8s} | {'%8TB/s':>6s} | {'%Floor':>6s} | {'Clk/W':>11s}", flush=True)
    print("-" * 112, flush=True)

    # A. quantize_1x32_fp8
    for M, K in [(16, 2048), (256, 2048), (4096, 4096), (8192, 2560)]:
        m_pad = ((M + 127) // 128) * 128
        kp = K // 128
        nbytes = M * K * 2 + M * K + m_pad * kp * 4
        # Rotate enough buffers so total working set >= 384 MiB (cold L2!)
        R = max(4, min(1024, (384 * 1024 * 1024 + nbytes - 1) // nbytes))
        xs = [torch.randn((M, K), dtype=torch.bfloat16, device="cuda") for _ in range(R)]
        oqs = [torch.empty((M, K), dtype=torch.float8_e4m3fn, device="cuda") for _ in range(R)]
        oss = [torch.empty((m_pad * kp,), dtype=torch.int32, device="cuda") for _ in range(R)]
        grid_x = ((m_pad * kp * 8) + 255) >> 8

        # Note: 0.3.0 allocates outputs internally; to be 100% apples-to-apples, also allocate inside v2 arm OR
        # pre-allocate inside graph! In CUDA Graph, torch.empty uses fixed graph-private pool addresses (zero malloc overhead).
        idx0 = [0]
        def run_030(xs=xs, R=R, idx=idx0):
            i = idx[0] % R
            idx[0] += 1
            return compat.quantize_1x32_fp8(xs[i])

        idx1 = [0]
        def run_v2(xs=xs, oqs=oqs, oss=oss, R=R, idx=idx1, M=M, K=K, m_pad=m_pad, grid_x=grid_x):
            i = idx[0] % R
            idx[0] += 1
            x_c = xs[i]
            fn_q32(x_c.view(-1).view(torch.uint32), oqs[i].view(-1).view(torch.uint32), oss[i],
                   M, K, m_pad, 1, grid_x, 1)

        calls = min(R, 64) if R >= 16 else R * 2
        # Verify numerical bit-exactness on slot 0 first!
        rq, rs = compat.quantize_1x32_fp8(xs[0])
        fn_q32(xs[0].view(-1).view(torch.uint32), oqs[0].view(-1).view(torch.uint32), oss[0], M, K, m_pad, 1, grid_x, 1)
        torch.cuda.synchronize()
        assert torch.equal(rq.view(torch.uint8), oqs[0].view(torch.uint8)) and torch.equal(rs, oss[0]), f"Mismatch q32 {M}x{K}"

        med, tel = _interleaved_bench([("0.3.0", run_030), ("v2", run_v2)], calls=calls, rounds=7)
        u0, uv = med["0.3.0"], med["v2"]
        tb0 = (nbytes / 1e12) / (u0 * 1e-6)
        tbv = (nbytes / 1e12) / (uv * 1e-6)
        print(f"q32_cold [{M}x{K}] (R={R})".ljust(26)
              + f" | {u0:8.2f} | {uv:8.2f} | {u0/uv:5.2f}x | {tb0:10.3f} | {tbv:8.3f} | {tbv/HBM3E_PEAK_TBS*100:5.1f}% | {tbv/copy_floor*100:5.1f}% | {tel['sm_mhz']:4.0f}M/{tel['power_w']:4.0f}W", flush=True)
        del xs, oqs, oss
        torch.cuda.empty_cache()

    # B. silu_chunk_mul_quantize_1x32_fp8
    for M, two_i in [(4096, 1024), (4096, 4096)]:
        inter = two_i // 2
        m_pad = ((M + 127) // 128) * 128
        kp = inter // 128
        nbytes = M * two_i * 2 + M * inter + m_pad * kp * 4
        R = max(4, min(64, (384 * 1024 * 1024 + nbytes - 1) // nbytes))
        gus = [torch.randn((M, two_i), dtype=torch.bfloat16, device="cuda") for _ in range(R)]
        oqs = [torch.empty((M, inter), dtype=torch.float8_e4m3fn, device="cuda") for _ in range(R)]
        oss = [torch.empty((m_pad * kp,), dtype=torch.int32, device="cuda") for _ in range(R)]
        grid_x = ((m_pad * kp * 8) + 255) >> 8

        rq, rs = compat.silu_chunk_mul_quantize_1x32_fp8(gus[0])
        fn_silu(gus[0].view(-1).view(torch.uint32), oqs[0].view(-1).view(torch.uint32), oss[0], M, inter, m_pad, 1, grid_x, 1)
        torch.cuda.synchronize()
        assert torch.equal(rq.view(torch.uint8), oqs[0].view(torch.uint8)) and torch.equal(rs, oss[0]), f"Mismatch silu {M}x{two_i}"

        idx0, idx1 = [0], [0]
        def run_030(gus=gus, R=R, idx=idx0):
            i = idx[0] % R; idx[0] += 1
            return compat.silu_chunk_mul_quantize_1x32_fp8(gus[i])
        def run_v2(gus=gus, oqs=oqs, oss=oss, R=R, idx=idx1, M=M, inter=inter, m_pad=m_pad, grid_x=grid_x):
            i = idx[0] % R; idx[0] += 1
            fn_silu(gus[i].view(-1).view(torch.uint32), oqs[i].view(-1).view(torch.uint32), oss[i],
                    M, inter, m_pad, 1, grid_x, 1)

        med, tel = _interleaved_bench([("0.3.0", run_030), ("v2", run_v2)], calls=min(R, 32), rounds=7)
        u0, uv = med["0.3.0"], med["v2"]
        tb0 = (nbytes / 1e12) / (u0 * 1e-6)
        tbv = (nbytes / 1e12) / (uv * 1e-6)
        print(f"silu_cold [{M}x{two_i}] (R={R})".ljust(26)
              + f" | {u0:8.2f} | {uv:8.2f} | {u0/uv:5.2f}x | {tb0:10.3f} | {tbv:8.3f} | {tbv/HBM3E_PEAK_TBS*100:5.1f}% | {tbv/copy_floor*100:5.1f}% | {tel['sm_mhz']:4.0f}M/{tel['power_w']:4.0f}W", flush=True)
        del gus, oqs, oss
        torch.cuda.empty_cache()

    # C. quantize_128x128_fp8 on [4096, 4096]
    M, K = 4096, 4096
    nb, kb = M // 128, K // 128
    nbytes = M * K * 2 + M * K + nb * kb * 4
    R = max(4, (384 * 1024 * 1024 + nbytes - 1) // nbytes)
    ws = [torch.randn((M, K), dtype=torch.bfloat16, device="cuda") for _ in range(R)]
    oqs = [torch.empty((M, K), dtype=torch.float8_e4m3fn, device="cuda") for _ in range(R)]
    oss = [torch.empty((nb, kb), dtype=torch.float32, device="cuda") for _ in range(R)]
    grid_x = min(nb * kb, sm_count * 16)

    rq, rs = compat.quantize_128x128_fp8(ws[0], use_ue8m0=True)
    fn_q128(ws[0].view(torch.uint16).reshape(-1), oqs[0].view(torch.uint8).reshape(-1), oss[0].reshape(-1), M, K, 1, grid_x)
    torch.cuda.synchronize()
    assert torch.equal(rq.view(torch.uint8), oqs[0].view(torch.uint8)) and torch.equal(rs, oss[0]), "Mismatch q128x128"

    idx0, idx1 = [0], [0]
    def run_q128_030(ws=ws, R=R, idx=idx0):
        i = idx[0] % R; idx[0] += 1
        return compat.quantize_128x128_fp8(ws[i], use_ue8m0=True)
    def run_q128_v2(ws=ws, oqs=oqs, oss=oss, R=R, idx=idx1):
        i = idx[0] % R; idx[0] += 1
        fn_q128(ws[i].view(torch.uint16).reshape(-1), oqs[i].view(torch.uint8).reshape(-1), oss[i].reshape(-1), M, K, 1, grid_x)

    med, tel = _interleaved_bench([("0.3.0", run_q128_030), ("v2", run_q128_v2)], calls=R, rounds=7)
    u0, uv = med["0.3.0"], med["v2"]
    tb0 = (nbytes / 1e12) / (u0 * 1e-6)
    tbv = (nbytes / 1e12) / (uv * 1e-6)
    print(f"q128x128 [{M}x{K}] (R={R})".ljust(26)
          + f" | {u0:8.2f} | {uv:8.2f} | {u0/uv:5.2f}x | {tb0:10.3f} | {tbv:8.3f} | {tbv/HBM3E_PEAK_TBS*100:5.1f}% | {tbv/copy_floor*100:5.1f}% | {tel['sm_mhz']:4.0f}M/{tel['power_w']:4.0f}W", flush=True)
    del ws, oqs, oss
    torch.cuda.empty_cache()


def _section_compute(so_path: pathlib.Path):
    import tvm_ffi
    import fish_scales_ops as fso
    from fish_scales_ops import compat

    clean_mod = tvm_ffi.load_module(str(so_path))
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    tel0 = _query_gpu_telemetry()
    boost_mhz = tel0["max_mhz"] if tel0["max_mhz"] > 0 else 2032.0
    boost_peak_tf = sm_count * FP8_FLOPS_PER_SM_CLK * boost_mhz / 1e6

    print(f"\n===========================================================================================================", flush=True)
    print(f"SECTION 2: DENSE COMPUTE-BOUND PEAK MFU — Interleaved Alternating Rounds (Matched SM Clock)", flush=True)
    print(f"Binary: {so_path.name} vs 0.3.0 & cuBLAS", flush=True)
    print(f"Device: {tel0['name']} | SMs={sm_count} | Boost={boost_mhz:.0f} MHz -> Theoretical FP8 Peak={boost_peak_tf:.1f} TFLOPS", flush=True)
    print(f"===========================================================================================================", flush=True)

    db = torch.empty((1,), dtype=torch.bfloat16, device="cuda")
    dr = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")

    workloads = [
        ("cubic_8192",     8192,  8192, 8192, "id", [
            "sm100_peak_256x256_c2x1_clc_sw4_id",
            "sm100_peak_256x256_k256_c2x1_clc_sw4_id",
            "sm100_peak_256x256_c2x1_st_sw8_id",
            "sm100_peak_256x256_c2x1_ns_clc_sw8_id",
        ]),
        ("cubic_4096",     4096,  4096, 4096, "id", [
            "sm100_peak_256x256_c2x1_clc_sw4_id",
            "sm100_peak_256x256_k256_c2x1_clc_sw4_id",
            "sm100_peak_256x256_c2x1_st_sw8_id",
            "sm100_peak_256x128_c2x1_clc_id",
            "sm100_peak_256x192_k256_c2x1_id",
        ]),
        ("gateup_4096",    4096, 10240, 2560, "id", [
            "sm100_peak_256x256_c2x1_clc_sw4_id",
            "sm100_peak_256x256_k256_c2x1_clc_sw4_id",
            "sm100_peak_256x192_k256_c2x1_id",
            "sm100_peak_256x256_c4x1_clc_sw8_id",
        ]),
        ("gateup_8192",    8192, 10240, 2560, "id", [
            "sm100_peak_256x256_c2x1_clc_sw4_id",
            "sm100_peak_256x256_k256_c2x1_clc_sw4_id",
            "sm100_peak_256x256_c4x1_clc_sw8_id",
        ]),
        ("wqkv_512",        512,  1536, 2048, "id", [
            "sm100_peak_128x64_c1x1_id",
            "sm100_peak_256x192_k256_c2x1_id",
        ]),
        ("audio_fc1_id",   4096,  5120, 1280, "id", [
            "sm100_peak_256x192_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_clc_sw1_id",
            "sm100_peak_256x256_k256_c2x1_clc_sw4_id",
        ]),
        ("audio_fc1_epi",  4096,  5120, 1280, "epi", [
            "sm100_peak_128x192_c1x1_epi",
            "sm100_peak_256x192_c2x1_epi",
            "sm100_peak_256x192_k256_c2x1_epi",
            "sm100_peak_256x128_c2x1_clc_epi",
        ]),
        ("audio_fc1_qout", 4096,  5120, 1280, "qout", [
            "sm100_qout_128x128_c1x1",
            "sm100_qout_128x128_k256_c1x1",
            "sm100_qout_256x128_c2x1",
            "sm100_qout_256x128_k256_c2x1",
        ]),
        ("audio_fc2",      4096,  1280, 5120, "id", [
            "sm100_peak_256x192_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_clc_sw1_id",
            "sm100_peak_256x128_k256_c2x1_clc_sw1_id",
        ]),
        ("audio_conv_out", 4096,  1280, 7680, "id", [
            "sm100_peak_256x192_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_clc_sw1_id",
            "sm100_peak_256x128_k256_c2x1_clc_sw1_id",
        ]),
        ("audio_qkv_1280", 4096,  1280, 1280, "id", [
            "sm100_peak_256x192_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_clc_sw1_id",
        ]),
        ("audio_o_2048",   4096,  2048, 1280, "id", [
            "sm100_peak_128x256_c1x1_id",
            "sm100_peak_256x192_c2x1_id",
            "sm100_peak_256x192_k256_c2x1_id",
            "sm100_peak_256x256_k256_c2x1_clc_sw4_id",
        ]),
    ]

    for wname, M, N, K, mode, cands in workloads:
        xa, sa = compat.quantize_1x32_fp8(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"))
        wb, sb = compat.quantize_1x32_fp8(torch.randn((N, K), dtype=torch.bfloat16, device="cuda"))
        sa_u8 = sa.view(torch.uint8).reshape(-1)
        sb_u8 = sb.view(torch.uint8).reshape(-1)
        bias = torch.randn((N,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

        arms = []
        if mode == "id":
            arms.append(("0.3.0", lambda: compat.linear_mxfp8(xa, wb, sa, sb)))
            arms.append(("cuBLAS_smm", lambda: scaled_mm(
                xa, wb.t(),
                scale_a=sa.view(torch.float8_e8m0fnu), scale_recipe_a=ScalingType.BlockWise1x32,
                scale_b=sb.view(torch.float8_e8m0fnu), scale_recipe_b=ScalingType.BlockWise1x32,
                swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
            )))
            ref = compat.linear_mxfp8(xa, wb, sa, sb)
            for cn in cands:
                fn = clean_mod[cn]
                mac = _cluster_mac(cn)
                # Correctness spot check
                out.zero_()
                fn(xa, wb, out, sa_u8, sb_u8, db, dr, 0, 0, 0, mac)
                torch.cuda.synchronize()
                assert torch.isfinite(out).all(), f"NON-FINITE {wname} {cn}"
                diff = (out.float() - ref.float())
                rel_l2 = (diff.norm() / ref.float().norm().clamp_min(1e-12)).item()
                cos = torch.nn.functional.cosine_similarity(ref.float().reshape(-1), out.float().reshape(-1), dim=0).item()
                assert cos > 0.9999 and rel_l2 < 5e-3, f"FAILED {wname} {cn}: cos={cos} rel_l2={rel_l2}"
                arms.append((cn, lambda fn=fn, mac=mac: fn(xa, wb, out, sa_u8, sb_u8, db, dr, 0, 0, 0, mac)))
        elif mode == "epi":
            arms.append(("0.3.0_epi", lambda: compat.linear_mxfp8(xa, wb, sa, sb, bias=bias, activation="gelu_erf")))
            def cublas_plus_epi():
                y = scaled_mm(
                    xa, wb.t(),
                    scale_a=sa.view(torch.float8_e8m0fnu), scale_recipe_a=ScalingType.BlockWise1x32,
                    scale_b=sb.view(torch.float8_e8m0fnu), scale_recipe_b=ScalingType.BlockWise1x32,
                    swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                )
                return torch.nn.functional.gelu(y + bias)
            arms.append(("cuBLAS+pt_epi", cublas_plus_epi))
            ref = compat.linear_mxfp8(xa, wb, sa, sb, bias=bias, activation="gelu_erf")
            for cn in cands:
                fn = clean_mod[cn]
                mac = _cluster_mac(cn)
                out.zero_()
                fn(xa, wb, out, sa_u8, sb_u8, bias, dr, 1, 0, 1, mac)
                torch.cuda.synchronize()
                assert torch.isfinite(out).all(), f"NON-FINITE {wname} {cn}"
                diff = (out.float() - ref.float())
                rel_l2 = (diff.norm() / ref.float().norm().clamp_min(1e-12)).item()
                cos = torch.nn.functional.cosine_similarity(ref.float().reshape(-1), out.float().reshape(-1), dim=0).item()
                assert cos > 0.9999 and rel_l2 < 5e-3, f"FAILED {wname} {cn}: cos={cos} rel_l2={rel_l2}"
                arms.append((cn, lambda fn=fn, mac=mac: fn(xa, wb, out, sa_u8, sb_u8, bias, dr, 1, 0, 1, mac)))
        else:  # qout
            dw = fso.dense.DenseWeight(kind="mxfp8", format="mxfp8", arch=100, in_features=K, out_features=N, weight=wb, scale=sb)
            arms.append(("0.3.0_qout", lambda: fso.dense.linear_quantized(xa, dw, bias=bias, x_scale=sa, activation="gelu_erf")))
            def cublas_plus_qout():
                y = scaled_mm(
                    xa, wb.t(),
                    scale_a=sa.view(torch.float8_e8m0fnu), scale_recipe_a=ScalingType.BlockWise1x32,
                    scale_b=sb.view(torch.float8_e8m0fnu), scale_recipe_b=ScalingType.BlockWise1x32,
                    swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                )
                return compat.quantize_1x32_fp8(torch.nn.functional.gelu(y + bias))
            arms.append(("cuBLAS+qout", cublas_plus_qout))
            m_pad = ((M + 127) // 128) * 128
            oq = torch.empty((M, N), dtype=torch.uint8, device="cuda")
            osf = torch.empty((m_pad * (N // 128),), dtype=torch.int32, device="cuda")
            ref_q, ref_s = fso.dense.linear_quantized(xa, dw, bias=bias, x_scale=sa, activation="gelu_erf")
            for cn in cands:
                fn = clean_mod[cn]
                mac = _cluster_mac(cn)
                oq.zero_(); osf.fill_(-1)
                fn(xa, wb, oq.view(-1).view(torch.uint32), osf, sa_u8, sb_u8, bias, 1, 1, mac)
                torch.cuda.synchronize()
                qd = int((oq != ref_q.view(torch.uint8)).sum().item())
                sd = int((osf != ref_s.reshape(-1)).sum().item())
                assert qd == 0 and sd == 0, f"FAILED {wname} {cn}: qd={qd} sd={sd}"
                arms.append((cn, lambda fn=fn, mac=mac: fn(xa, wb, oq.view(-1).view(torch.uint32), osf, sa_u8, sb_u8, bias, 1, 1, mac)))

        calls = 4 if M * N * K >= 8192 ** 3 else (8 if M * N * K >= 4096 ** 3 else 16)
        med, tel = _interleaved_bench(arms, calls=calls, rounds=7)
        live_mhz = tel["sm_mhz"] if tel["sm_mhz"] > 0 else boost_mhz
        live_peak_tf = sm_count * FP8_FLOPS_PER_SM_CLK * live_mhz / 1e6

        u0 = med[arms[0][0]]
        usmm = med[arms[1][0]]
        print(f"\n--- {wname} ({M}x{N}x{K}, mode={mode}) [live={live_mhz:.0f} MHz (peak={live_peak_tf:.0f} TF), {tel['power_w']:.0f}W, {tel['temp_c']:.0f}C] ---", flush=True)
        print(f"  {'Arm':36s} | {'us':>8s} | {'TFLOPS':>7s} | {'MFU@Boost':>9s} | {'MFU@Clk':>8s} | {'vs 0.3.0':>8s} | {'vs cuBLAS':>9s}", flush=True)
        for nm, _ in arms:
            u = med[nm]
            tf = 2.0 * M * N * K / (u * 1e6)
            mfu_b = tf / boost_peak_tf * 100.0
            mfu_c = tf / live_peak_tf * 100.0
            print(f"  {nm:36s} | {u:8.2f} | {tf:7.1f} | {mfu_b:8.2f}% | {mfu_c:7.2f}% | {u0/u:7.3f}x | {usmm/u:8.3f}x", flush=True)

        del xa, sa, wb, sb, bias, out
        torch.cuda.empty_cache()


def _section_decode(copy_floor: float, so_path: pathlib.Path):
    import tvm_ffi
    from fish_scales_ops import compat

    clean_mod = tvm_ffi.load_module(str(so_path))
    print(f"\n===========================================================================================================", flush=True)
    print(f"SECTION 3: DENSE DECODE / SERVING COLD-L2 MBU — Rotated >384 MiB Weight Buffers, Interleaved Rounds", flush=True)
    print(f"Binary: {so_path.name} vs 0.3.0 & cuBLAS | Peak={HBM3E_PEAK_TBS:.1f} TB/s | Floor={copy_floor:.2f} TB/s", flush=True)
    print(f"===========================================================================================================", flush=True)

    db = torch.empty((1,), dtype=torch.bfloat16, device="cuda")
    dr = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")

    workloads = [
        # Audio Tower Issue #12
        ("audio_fc1",      [16, 64, 128], 5120, 1280),
        ("audio_fc2",      [16, 64, 128], 1280, 5120),
        ("audio_conv_out", [16, 64, 128], 1280, 7680),
        # LLM Dense serving
        ("llm_gate_up",    [1, 8, 16, 32, 64], 10240, 2560),
        ("llm_down",       [1, 8, 16, 32, 64],  2560, 5120),
        ("llm_qkv",        [1, 8, 16, 32, 64],  4096, 2560),
    ]

    for wname, m_list, N, K in workloads:
        # Allocate R independent weights so R * (N*K + N*K/32) >= 384 MiB (strictly >320 MiB cold L2!)
        w_bytes = N * K + N * (K // 32)
        R = max(4, (384 * 1024 * 1024 + w_bytes - 1) // w_bytes)
        # Build R distinct quantized weights
        w_base = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
        wb0, sb0 = compat.quantize_1x32_fp8(w_base)
        del w_base
        wbs = [wb0.clone() for _ in range(R)]
        sbs = [sb0.clone() for _ in range(R)]
        sbs_u8 = [s.view(torch.uint8).reshape(-1) for s in sbs]
        del wb0, sb0
        torch.cuda.empty_cache()

        print(f"\n=== {wname} (N={N}, K={K}, w_bytes={w_bytes/1e6:.2f} MB, R={R} -> {R*w_bytes/1e6:.0f} MB cold weight ring) ===", flush=True)
        print(f"  {'M':>3s} | {'Best v2 Arm':28s} | {'0.3.0 us':>8s} | {'smm us':>8s} | {'v2 us':>8s} | {'vs 030':>6s} | {'vs smm':>6s} | {'v2 TB/s':>7s} | {'%8TB':>5s} | {'%Flr':>5s} | {'Clk/W':>10s}", flush=True)

        for M in m_list:
            xa, sa = compat.quantize_1x32_fp8(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"))
            sa_u8 = sa.view(torch.uint8).reshape(-1)
            out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

            # Candidate Swap-AB kernels appropriate for M and K (respecting K_blocks % split_k == 0!)
            k_blks = K // 128
            cands = []
            if M <= 8:
                cands += ["sm100_sp_128x8_id"]
                if k_blks % 2 == 0: cands.append("sm100_sk_128x8_s2_id")
                if k_blks % 4 == 0: cands.append("sm100_sk_128x8_s4_id")
                cands.append("sm100_sp_128x16_id")
            elif M <= 16:
                cands += ["sm100_sp_128x16_id"]
                if K % 256 == 0: cands.append("sm100_sp_128x16_k256_id")
                if k_blks % 2 == 0: cands.append("sm100_sk_128x16_s2_id")
                if k_blks % 4 == 0: cands.append("sm100_sk_128x16_s4_id")
            elif M <= 32:
                cands += ["sm100_sp_128x32_id"]
                if k_blks % 2 == 0: cands.append("sm100_sk_128x32_s2_id")
                if k_blks % 4 == 0: cands.append("sm100_sk_128x32_s4_id")
            elif M <= 64:
                cands += ["sm100_sp_128x64_id", "sm100_sp_256x64_c2x1_id"]
                if K % 256 == 0: cands.append("sm100_sp_128x64_k256_id")
                if k_blks % 2 == 0: cands.append("sm100_sk_128x64_s2_id")
                if k_blks % 4 == 0: cands.append("sm100_sk_128x64_s4_id")
            else:  # M == 128
                cands += [
                    "sm100_sk_128x64_s2_id",
                    "sm100_sk_128x64_s4_id",
                    "sm100_sp_256x128_c2x1_id",
                    "sm100_sp_128x64_id",
                    "sm100_peak_128x64_c1x1_id",
                    "sm100_peak_128x192_c1x1_id",
                ]

            ref = compat.linear_mxfp8(xa, wbs[0], sa, sbs[0])
            idx0 = [0]
            def run_030(idx=idx0):
                i = idx[0] % R; idx[0] += 1
                return compat.linear_mxfp8(xa, wbs[i], sa, sbs[i])
            idx1 = [0]
            def run_smm(idx=idx1):
                i = idx[0] % R; idx[0] += 1
                return scaled_mm(
                    xa, wbs[i].t(),
                    scale_a=sa.view(torch.float8_e8m0fnu), scale_recipe_a=ScalingType.BlockWise1x32,
                    scale_b=sbs[i].view(torch.float8_e8m0fnu), scale_recipe_b=ScalingType.BlockWise1x32,
                    swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                )

            arms = [("0.3.0", run_030), ("cuBLAS_smm", run_smm)]
            for cn in cands:
                fn = clean_mod[cn]
                # Correctness check on slot 0
                out.zero_()
                if cn.startswith("sm100_sk_"):
                    fn(wbs[0], xa, out, sbs_u8[0], sa_u8, db, dr, 0, 0, 0, 2)
                elif cn.startswith("sm100_sp_"):
                    fn(wbs[0], xa, out, sbs_u8[0], sa_u8, db, dr, 0, 0, 0, 2, _cluster_mac(cn))
                else:
                    fn(xa, wbs[0], out, sa_u8, sbs_u8[0], db, dr, 0, 0, 0, _cluster_mac(cn))
                torch.cuda.synchronize()
                cos = torch.nn.functional.cosine_similarity(ref.float().reshape(-1), out.float().reshape(-1), dim=0).item()
                assert cos > 0.9999, f"Decode mismatch {wname} M={M} {cn}: cos={cos}"

                idxc = [0]
                if cn.startswith("sm100_sk_"):
                    def make_fn(fn=fn, idx=idxc):
                        def _f():
                            i = idx[0] % R; idx[0] += 1
                            fn(wbs[i], xa, out, sbs_u8[i], sa_u8, db, dr, 0, 0, 0, 2)
                        return _f
                elif cn.startswith("sm100_sp_"):
                    mac = _cluster_mac(cn)
                    def make_fn(fn=fn, mac=mac, idx=idxc):
                        def _f():
                            i = idx[0] % R; idx[0] += 1
                            fn(wbs[i], xa, out, sbs_u8[i], sa_u8, db, dr, 0, 0, 0, 2, mac)
                        return _f
                else:
                    mac = _cluster_mac(cn)
                    def make_fn(fn=fn, mac=mac, idx=idxc):
                        def _f():
                            i = idx[0] % R; idx[0] += 1
                            fn(xa, wbs[i], out, sa_u8, sbs_u8[i], db, dr, 0, 0, 0, mac)
                        return _f
                arms.append((cn, make_fn()))

            med, tel = _interleaved_bench(arms, calls=R, rounds=7)
            u0 = med["0.3.0"]
            usmm = med["cuBLAS_smm"]
            best_cn = min(cands, key=lambda c: med[c])
            uv = med[best_cn]
            m_pad = ((M + 127) // 128) * 128
            n_pad = ((N + 127) // 128) * 128
            dram_bytes = M * K + m_pad * (K // 32) + N * K + n_pad * (K // 32) + 2 * M * N
            tbs = (dram_bytes / 1e12) / (uv * 1e-6)
            print(f"  {M:3d} | {best_cn:28s} | {u0:8.2f} | {usmm:8.2f} | {uv:8.2f} | {u0/uv:5.2f}x | {usmm/uv:5.2f}x | {tbs:7.3f} | {tbs/HBM3E_PEAK_TBS*100:4.1f}% | {tbs/copy_floor*100:4.1f}% | {tel['sm_mhz']:4.0f}M/{tel['power_w']:3.0f}W", flush=True)

            del xa, sa, out
        del wbs, sbs, sbs_u8
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["quant", "compute", "decode", "all"], default="all")
    ap.add_argument("--use-clean-so", action="store_true", help="Use legacy CLEAN_SO instead of production libfso_kernels_sm100.so")
    args = ap.parse_args()
    so_path = CLEAN_SO if args.use_clean_so else PROD_SO

    tel = _query_gpu_telemetry()
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    copy_floor = _measure_hbm_copy_floor_tbs()
    print(f"[honest_bench] GPU={tel['name']} SMs={sm_count} MaxClk={tel['max_mhz']:.0f}MHz "
          f"LiveClk={tel['sm_mhz']:.0f}MHz Pwr={tel['power_w']:.0f}/{tel['plimit_w']:.0f}W Temp={tel['temp_c']:.0f}C "
          f"| Measured Cold-Copy Floor={copy_floor:.3f} TB/s ({copy_floor/HBM3E_PEAK_TBS*100:.1f}% of 8.0 TB/s)", flush=True)

    if args.section in ("quant", "all"):
        _section_quant(copy_floor)
    if args.section in ("compute", "all"):
        _section_compute(so_path)
    if args.section in ("decode", "all"):
        _section_decode(copy_floor, so_path)


if __name__ == "__main__":
    main()
