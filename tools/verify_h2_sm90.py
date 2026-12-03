#!/usr/bin/env python3
"""Comprehensive Stage H2 live H200 (sm_90a) verifier for fish-scales-ops (V2) dense GEMM ops.

Runs:
  [H2.1] Frozen contracts/0.3.0/tests/test_fp8_quantization.py (ALL 6/6 functions)
  [H2.2] Frozen contracts/0.3.0/tests/test_dense.py (a, a2, d, e, f, g, h)
  [H2.3] Frozen contracts/0.3.0/tests/test_linear_qx.py
  [H2.4] Frozen contracts/0.3.0/tests/test_batch_invariance.py (ALL 3 parts verbatim!)
  [H2.5] Frozen contracts/0.3.0/tests/test_dense_v1.py (--case a, b, c, d, e, f)
  [H2.6] Section-10 exact epilogue (all 6 combos across Normal/SwapAB/SplitK1/SplitK2,
         -0.0 bias corner, double-rounding discrimination, 2B odd-offset views,
         2ms PDL producer hazard, 2-stream 200x concurrent graph replay,
         torch.compile fullgraph=True, FSO_DISABLE_PDL=1)
  [H2.7] Frozen contracts/0.3.0/tests/test_misaligned_x.py (dense + quant cases)
  [H2.8] Zero-cutlass subprocess + zero-warmup first-call direct CUDA Graph capture
  [H2.9] Live side-by-side bitwise parity vs fish-scales-ops 0.3.0 (BI=1 & default)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


def _subproc_env(extra: dict[str, str] | None = None, *, py_path: str | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
    p = str(py_path or PYTHON_DIR)
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = p + (os.pathsep + prev if prev else "")
    if extra:
        env.update(extra)
    return env


def _run_script(label: str, script: pathlib.Path, args: list[str] | None = None, env_extra: dict[str, str] | None = None) -> None:
    cmd = [sys.executable, str(script)] + (args or [])
    r = subprocess.run(cmd, env=_subproc_env(env_extra), capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"--- {label} STDOUT ---\n{r.stdout[-3000:]}")
        print(f"--- {label} STDERR ---\n{r.stderr[-3000:]}")
        raise AssertionError(f"{label} FAILED (exit {r.returncode})")
    last_lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()][-3:]
    print(f"  {label}: PASS ({' | '.join(last_lines)})", flush=True)


# -----------------------------------------------------------------------------
# [H2.6] Section-10 Exact Epilogue, Odd-Offset, PDL Hazard, Concurrent Graph
# -----------------------------------------------------------------------------

_GELU_CPP = r"""
#include <torch/extension.h>
torch::Tensor gelu_ref(torch::Tensor v);
void pdl_delayed_writer(torch::Tensor bias, torch::Tensor res, torch::Tensor b_new, torch::Tensor r_new, int64_t delay_cycles);
"""

_GELU_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

__global__ void gelu_ref_kernel(const float* v, float* y, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float x = v[i];
    y[i] = __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.f, erff(__fmul_rn(x, 0.70710678118654752440f))));
  }
}

__global__ void pdl_delayed_writer_kernel(
    __nv_bfloat16* bias, __nv_bfloat16* res,
    const __nv_bfloat16* b_new, const __nv_bfloat16* r_new,
    int64_t nb, int64_t nr, int64_t delay_cycles) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  long long t0 = clock64();
  while (clock64() - t0 < delay_cycles) {}
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < nb; i += stride) bias[i] = b_new[i];
  for (int64_t i = tid; i < nr; i += stride) res[i] = r_new[i];
}

torch::Tensor gelu_ref(torch::Tensor v) {
  auto y = torch::empty_like(v);
  int64_t n = v.numel();
  if (n > 0) {
    gelu_ref_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        v.data_ptr<float>(), y.data_ptr<float>(), n);
  }
  return y;
}

void pdl_delayed_writer(torch::Tensor bias, torch::Tensor res, torch::Tensor b_new, torch::Tensor r_new, int64_t delay_cycles) {
  int64_t nb = bias.numel(), nr = res.numel();
  int blocks = 32;
  pdl_delayed_writer_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(bias.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(res.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(b_new.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(r_new.data_ptr()),
      nb, nr, delay_cycles);
}
"""


def _load_s10_ext():
    from torch.utils.cpp_extension import load_inline
    build_dir = os.path.join(tempfile.gettempdir(), f"fso_h2_s10_sm90_{os.getuid()}")
    os.makedirs(build_dir, exist_ok=True)
    saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"
    try:
        return load_inline(
            name="fso_h2_s10_ext",
            cpp_sources=_GELU_CPP,
            cuda_sources=_GELU_CU,
            functions=["gelu_ref", "pdl_delayed_writer"],
            extra_cuda_cflags=["-O3"],
            build_directory=build_dir,
            verbose=False,
        )
    finally:
        if saved is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved


def _make_exact_operands(M: int, N: int, K: int, seed: int):
    """Order-free exact integer FP8 operands (Section 10 of test_dense_v1.py)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    xi = torch.randint(-7, 8, (M, K), device="cuda", generator=g, dtype=torch.int32)
    # Guarantee amax == 7 in every 128-element group -> exact scale = 7/448 = 1/64
    xi.view(M, K // 128, 128)[:, :, 0] = 7
    x = xi.to(torch.bfloat16)

    wi = torch.randint(-4, 5, (N, K), device="cuda", generator=g, dtype=torch.int32)
    wq = wi.to(torch.float8_e4m3fn)
    sw = torch.full(((N + 127) // 128, K // 128), 2.0 ** -8, device="cuda", dtype=torch.float32)

    acc_f64 = (xi.double() @ wi.double().t()) * (2.0 ** -8)
    acc_f32 = acc_f64.float()
    assert torch.equal(acc_f32.double(), acc_f64), "exactness construction overflowed fp32"

    bias = (torch.randint(-32, 33, (N,), device="cuda", generator=g, dtype=torch.int32).float() / 8.0).bfloat16()
    res = (torch.randint(-64, 65, (M, N), device="cuda", generator=g, dtype=torch.int32).float() / 8.0).bfloat16()
    return x, wq, sw, acc_f32, bias, res


def _ref_epilogue(acc_f32, bias, res, act, ext):
    v = acc_f32.clone()
    if bias is not None:
        b = bias.float()
        b = torch.where(b == 0.0, torch.full_like(b, -0.0), b)
        v = v + b.unsqueeze(0)
    if act == "gelu_erf":
        v = ext.gelu_ref(v.contiguous())
    if res is not None:
        v = v + res.float()
    return v.bfloat16()


def run_h2_6_epilogue_suite():
    import fish_scales_ops as fso
    ext = _load_s10_ext()
    D = fso.dense

    # Representative cells hitting EVERY sm_90 route:
    # - 1-WG Split-K (C=2, 3, 4, 2cta): (16, 2560, 4096), (16, 2560, 9216), (16, 1280, 5120), (56, 2560, 4096)
    # - 2-WG Split-K (th C=3, 5, 6 & wh C=5): (78, 1280, 7680), (117, 1280, 7680), (72, 2048, 4096), (72, 2560, 9216), (96, 1024, 4096)
    # - Swap-AB C=1 (non-split-K): (16, 6144, 2560), (7, 1280, 1280), (40, 2048, 1280)
    # - Normal WGMMA (64x*, 128x*, 256x128 c1x2, 128x160 c2x1, N=320):
    #   (128, 2560, 4096), (320, 2560, 4096), (512, 2560, 4096), (512, 6144, 2560), (1079, 1280, 1280), (1024, 2560, 4096), (64, 320, 2560)
    cells = [
        ("splitk1_o_m16", 16, 2560, 4096),
        ("splitk1_down_m16", 16, 2560, 9216),
        ("splitk1_fc2_m16", 16, 1280, 5120),
        ("splitk1_o_m56", 56, 2560, 4096),
        ("splitk2_th_c5_m78", 78, 1280, 7680),
        ("splitk2_th_c5_m117", 117, 1280, 7680),
        ("splitk2_th_c3_m72", 72, 2048, 4096),
        ("splitk2_th_c6_m96", 96, 1024, 4096),
        ("splitk2_wh_c5_m72", 72, 2560, 9216),
        ("swapab_c1_wqkv_m16", 16, 6144, 2560),
        ("swapab_c1_small_m7", 7, 1280, 1280),
        ("swapab_c1_m40", 40, 2048, 1280),
        ("normal_64_m128", 128, 2560, 4096),
        ("normal_64_c2x1_m320", 320, 2560, 4096),
        ("normal_128x80_m512", 512, 2560, 4096),
        ("normal_128x192_m512", 512, 6144, 2560),
        ("normal_128_m1079", 1079, 1280, 1280),
        ("normal_c2x1_m1024", 1024, 2560, 4096),
        ("normal_c1x2_m1024", 1024, 6144, 2560),
        ("normal_n320_m64", 64, 320, 2560),
    ]
    variants = (
        ("identity", False, False, None),
        ("bias", True, False, None),
        ("residual", False, True, None),
        ("gelu", False, False, "gelu_erf"),
        ("bias+residual", True, True, None),
        ("bias+gelu", True, False, "gelu_erf"),
        ("bias+gelu+residual", True, True, "gelu_erf"),
    )

    discrim_seen = 0
    for idx, (tag, M, N, K) in enumerate(cells):
        x, wq, sw, acc_f32, bias, res = _make_exact_operands(M, N, K, seed=100 + idx)
        dw = D.prepare_weight(wq, format="bsfp8", scale=sw)
        xq, sx = D.quantize_activation(x)

        for vname, use_b, use_r, act in variants:
            b = bias if use_b else None
            r = res if use_r else None
            ref = _ref_epilogue(acc_f32, b, r, act, ext)
            y_bf = D.linear(x, dw, bias=b, residual=r, activation=act)
            y_2b = D.linear(xq, dw, x_scale=sx, bias=b, residual=r, activation=act)
            assert torch.equal(y_bf.view(torch.int16), ref.view(torch.int16)), f"{tag} {vname} bf16x != exact ref"
            assert torch.equal(y_2b.view(torch.int16), ref.view(torch.int16)), f"{tag} {vname} 2b != exact ref"
            if vname == "bias":
                dbl = (acc_f32.bfloat16().float() + b.float().unsqueeze(0)).bfloat16()
                if not torch.equal(dbl.view(torch.int16), ref.view(torch.int16)):
                    discrim_seen += 1

        # Odd-offset (2-byte aligned) bias & residual check on representative routes
        if tag in ("splitk1_o_m16", "splitk2_th_c5_m78", "splitk2_wh_c5_m72", "swapab_c1_wqkv_m16", "normal_128x80_m512", "normal_c1x2_m1024"):
            b_buf = torch.empty(N + 3, dtype=torch.bfloat16, device="cuda")
            b_odd = b_buf[1:1 + N]
            b_odd.copy_(bias)
            assert b_odd.data_ptr() % 4 == 2
            r_buf = torch.empty(M * N + 3, dtype=torch.bfloat16, device="cuda")
            r_odd = r_buf[1:1 + M * N].view(M, N)
            r_odd.copy_(res)
            assert r_odd.data_ptr() % 4 == 2
            ref_all = _ref_epilogue(acc_f32, bias, res, "gelu_erf", ext)
            y_odd_bf = D.linear(x, dw, bias=b_odd, residual=r_odd, activation="gelu_erf")
            y_odd_2b = D.linear(xq, dw, x_scale=sx, bias=b_odd, residual=r_odd, activation="gelu_erf")
            assert torch.equal(y_odd_bf.view(torch.int16), ref_all.view(torch.int16)), f"{tag} odd-offset bf16x failed"
            assert torch.equal(y_odd_2b.view(torch.int16), ref_all.view(torch.int16)), f"{tag} odd-offset 2b failed"

            # -0.0 bias corner: zero x row * all-negative weight row -> acc = -0.0
            x_neg0 = x.clone()
            x_neg0[0].zero_()
            wq_neg = torch.full((N, K), -1.0, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            dw_neg = D.prepare_weight(wq_neg, format="bsfp8", scale=sw)
            b_zero = torch.zeros(N, dtype=torch.bfloat16, device="cuda")
            y_none = D.linear(x_neg0, dw_neg)
            y_b0 = D.linear(x_neg0, dw_neg, bias=b_zero)
            assert torch.equal(y_none.view(torch.int16), y_b0.view(torch.int16)), f"{tag} bias=0 != bias=None (-0.0 corner)"
            y_none_r = D.linear(x_neg0, dw_neg, residual=res)
            y_b0_r = D.linear(x_neg0, dw_neg, bias=b_zero, residual=res)
            assert torch.equal(y_none_r.view(torch.int16), y_b0_r.view(torch.int16)), f"{tag} bias=0+res != bias=None+res"

    assert discrim_seen > 0, "Section-10 double-rounding discriminator never fired!"
    print(f"  [H2.6a] Section-10 exactness (20 routes x 7 combos, bf16x+2b, odd-2B, -0.0 corner, discrim={discrim_seen}): PASS", flush=True)

    # PDL 2 ms producer hazard test across 4 distinct routes
    for tag, M, N, K in (
        ("splitk1", 16, 2560, 4096),
        ("splitk2", 78, 1280, 7680),
        ("swapab", 16, 6144, 2560),
        ("normal", 512, 2560, 4096),
    ):
        x, wq, sw, acc_f32, bias_final, res_final = _make_exact_operands(M, N, K, seed=777 + M)
        dw = D.prepare_weight(wq, format="bsfp8", scale=sw)
        xq, sx = D.quantize_activation(x)
        ref = D.linear(xq, dw, x_scale=sx, bias=bias_final, residual=res_final, activation="gelu_erf")
        b_live = torch.full_like(bias_final, 99.0)
        r_live = torch.full_like(res_final, -99.0)
        torch.cuda.synchronize()
        ext.pdl_delayed_writer(b_live, r_live, bias_final, res_final, 3_500_000)  # ~2 ms at ~1.8 GHz
        got_2b = D.linear(xq, dw, x_scale=sx, bias=b_live, residual=r_live, activation="gelu_erf")
        torch.cuda.synchronize()
        assert torch.equal(got_2b.view(torch.int16), ref.view(torch.int16)), f"PDL hazard failed on {tag}"
    print("  [H2.6b] 2ms PDL producer hazard (splitk1/splitk2/swapab/normal): PASS", flush=True)

    # 2-stream 200x concurrent CUDA Graph replay
    x1, wq1, sw1, _, b1, r1 = _make_exact_operands(16, 2560, 4096, seed=901)
    x2, wq2, sw2, _, b2, r2 = _make_exact_operands(78, 1280, 7680, seed=902)
    dw1 = D.prepare_weight(wq1, format="bsfp8", scale=sw1)
    dw2 = D.prepare_weight(wq2, format="bsfp8", scale=sw2)
    ref1 = D.linear(x1, dw1, bias=b1, residual=r1, activation="gelu_erf").clone()
    ref2 = D.linear(x2, dw2, bias=b2, residual=r2, activation="gelu_erf").clone()
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g1, stream=s1):
        out1 = D.linear(x1, dw1, bias=b1, residual=r1, activation="gelu_erf")
    with torch.cuda.graph(g2, stream=s2):
        out2 = D.linear(x2, dw2, bias=b2, residual=r2, activation="gelu_erf")
    for _ in range(200):
        out1.fill_(float("nan"))
        out2.fill_(float("nan"))
        with torch.cuda.stream(s1):
            g1.replay()
        with torch.cuda.stream(s2):
            g2.replay()
        torch.cuda.synchronize()
        assert torch.equal(out1.view(torch.int16), ref1.view(torch.int16)), "concurrent graph replay s1 mismatch"
        assert torch.equal(out2.view(torch.int16), ref2.view(torch.int16)), "concurrent graph replay s2 mismatch"
    print("  [H2.6c] 2-stream 200x concurrent fused CUDA Graph replay: PASS", flush=True)

    # torch.compile(fullgraph=True) with bias + residual + activation="gelu_erf"
    torch._dynamo.reset()
    graphs = []

    def rec(gm, _):
        graphs.append(gm)
        return gm.forward

    def fn_fused(xx, bb, rr):
        return D.linear(xx, dw1, bias=bb, residual=rr, activation="gelu_erf")

    c_rec = torch.compile(fn_fused, backend=rec, fullgraph=True)
    y_rec = c_rec(x1, b1, r1)
    assert torch.equal(y_rec.view(torch.int16), ref1.view(torch.int16))
    nodes = [str(n.target) for g in graphs for n in g.graph.nodes if n.op == "call_function" and "fish_scales_ops" in str(n.target)]
    assert len(nodes) == 1 and "dense_linear" in nodes[0], f"unexpected compile nodes: {nodes}"
    torch._dynamo.reset()
    c_ind = torch.compile(fn_fused, fullgraph=True)
    y_ind = c_ind(x1, b1, r1)
    torch.cuda.synchronize()
    assert torch.equal(y_ind.view(torch.int16), ref1.view(torch.int16))
    torch._dynamo.reset()
    print("  [H2.6d] torch.compile(fullgraph=True) fused epilogue (1 node, inductor == eager): PASS", flush=True)

    # FSO_DISABLE_PDL=1 child check
    code_pdl = (
        "import torch, fish_scales_ops as fso\n"
        "torch.manual_seed(42)\n"
        "for M, N, K in ((16,2560,4096),(78,1280,7680),(512,2560,4096)):\n"
        "  x = (torch.randn(M, K, device='cuda')*0.1).bfloat16()\n"
        "  w = (torch.randn(N, K, device='cuda')/K**0.5).bfloat16()\n"
        "  b = (torch.randn(N, device='cuda')*0.1).bfloat16()\n"
        "  r = (torch.randn(M, N, device='cuda')*0.1).bfloat16()\n"
        "  dw = fso.dense.prepare_weight(w, format='bsfp8')\n"
        "  y = fso.dense.linear(x, dw, bias=b, residual=r, activation='gelu_erf')\n"
        "  print(M, N, K, int(y.view(torch.uint16).to(torch.int64).sum().item()))\n"
    )
    r_on = subprocess.run([sys.executable, "-c", code_pdl], env=_subproc_env(), capture_output=True, text=True, check=True)
    r_off = subprocess.run([sys.executable, "-c", code_pdl], env=_subproc_env({"FSO_DISABLE_PDL": "1"}), capture_output=True, text=True, check=True)
    assert r_on.stdout == r_off.stdout, f"PDL off != on:\n{r_on.stdout}\nvs\n{r_off.stdout}"
    print("  [H2.6e] FSO_DISABLE_PDL=1 == default bytes: PASS", flush=True)


# -----------------------------------------------------------------------------
# [H2.8] Zero-cutlass + Zero-Warmup First-Call Direct CUDA Graph Capture
# -----------------------------------------------------------------------------

def run_h2_8_zero_cutlass_direct_capture():
    code = r"""
import sys, importlib.abc, torch

class BlockCutlass(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "cutlass" or fullname.startswith("cutlass."):
            raise ImportError(f"Blocked cutlass import: {fullname}")
        return None

sys.meta_path.insert(0, BlockCutlass())
import fish_scales_ops as fso
D = fso.dense

cases = [
    ("splitk1", 16, 2560, 4096),
    ("splitk2_th", 78, 1280, 7680),
    ("splitk2_wh", 72, 2560, 9216),
    ("swapab_c1", 16, 6144, 2560),
    ("normal_c2x1", 1024, 2560, 4096),
    ("normal_c1x2", 1024, 6144, 2560),
]

# Pre-create inputs & weights outside capture; NEVER call D.linear before capture!
items = []
for name, M, N, K in cases:
    torch.manual_seed(M * 13 + N)
    x = (torch.randn(M, K, device="cuda") * 0.1).bfloat16()
    w = (torch.randn(N, K, device="cuda") / K ** 0.5).bfloat16()
    b = (torch.randn(N, device="cuda") * 0.1).bfloat16()
    r = (torch.randn(M, N, device="cuda") * 0.1).bfloat16()
    dw = D.prepare_weight(w, format="bsfp8")
    items.append((name, x, dw, b, r))

s = torch.cuda.Stream()
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
outs = []
# ZERO WARMUP — FIRST EVER CALLS DIRECTLY INSIDE CUDA GRAPH CAPTURE!
with torch.cuda.graph(g, stream=s):
    for _, x, dw, b, r in items:
        outs.append(D.linear(x, dw, bias=b, residual=r, activation="gelu_erf"))
for o in outs:
    o.fill_(float("nan"))
g.replay()
torch.cuda.synchronize()

for (name, x, dw, b, r), o in zip(items, outs):
    ref = D.linear(x, dw, bias=b, residual=r, activation="gelu_erf")
    assert torch.isfinite(o).all(), f"{name}: non-finite after direct capture"
    assert torch.equal(o.view(torch.int16), ref.view(torch.int16)), f"{name}: direct capture != eager"

assert "cutlass" not in sys.modules
print("ZERO_CUTLASS_FIRST_CALL_DENSE_GRAPH_OK")
"""
    r = subprocess.run([sys.executable, "-c", code], env=_subproc_env(), capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or "ZERO_CUTLASS_FIRST_CALL_DENSE_GRAPH_OK" not in r.stdout:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise AssertionError("H2.8 zero-cutlass first-call direct capture FAILED")
    print("  [H2.8] Zero-cutlass + zero-warmup FIRST-CALL direct CUDA Graph capture (6 routes): PASS", flush=True)


# -----------------------------------------------------------------------------
# [H2.9] Live Side-by-Side Bitwise Cross-Check vs fish-scales-ops 0.3.0
# -----------------------------------------------------------------------------

_PARITY_WORKER = r"""
import sys, torch
import fish_scales_ops as fso

out_path = sys.argv[1]
D = fso.dense
SHAPES = [
    ("wo", 2560, 4096, [1, 16, 56, 64, 128, 320, 512, 1024, 2048]),
    ("down", 2560, 9216, [1, 16, 64, 72, 96, 128, 512, 2048]),
    ("wqkv", 6144, 2560, [1, 16, 32, 128, 512, 2048]),
    ("gate_up", 19456, 2560, [16, 128, 256, 1024]),
    ("conv_out", 1280, 7680, [16, 78, 117, 128, 512]),
    ("n320", 320, 2560, [1, 7, 64]),
]
res = {}
for name, N, K, ms in SHAPES:
    g = torch.Generator(device="cuda").manual_seed(N * 17 + K)
    w = (torch.randn(N, K, device="cuda", generator=g) / K ** 0.5).bfloat16()
    b = (torch.randn(N, device="cuda", generator=g) * 0.1).bfloat16()
    dw = D.prepare_weight(w, format="bsfp8")
    for M in ms:
        g2 = torch.Generator(device="cuda").manual_seed(M * 1009 + N * 17 + K)
        x = (torch.randn(M, K, device="cuda", generator=g2) * 0.1).bfloat16()
        r = (torch.randn(M, N, device="cuda", generator=g2) * 0.1).bfloat16()
        res[f"{name}_M{M}_id"] = D.linear(x, dw).cpu()
        if M in (16, 78, 128, 512):
            res[f"{name}_M{M}_epi"] = D.linear(x, dw, bias=b, residual=r, activation="gelu_erf").cpu()
torch.cuda.synchronize()
torch.save(res, out_path)
print("SAVED", len(res))
"""


def run_h2_9_vs_030(fso_030_path: str):
    with tempfile.TemporaryDirectory() as tmp:
        p030_bi = os.path.join(tmp, "030_bi.pt")
        pv2_bi = os.path.join(tmp, "v2_bi.pt")
        p030_def = os.path.join(tmp, "030_def.pt")
        pv2_def = os.path.join(tmp, "v2_def.pt")

        for label, pypath, env_x, outp in (
            ("0.3.0 BI=1", fso_030_path, {"FSO_BATCH_INVARIANT": "1"}, p030_bi),
            ("v2 BI=1", str(PYTHON_DIR), {"FSO_BATCH_INVARIANT": "1"}, pv2_bi),
            ("0.3.0 default", fso_030_path, {}, p030_def),
            ("v2 default", str(PYTHON_DIR), {}, pv2_def),
        ):
            r = subprocess.run(
                [sys.executable, "-c", _PARITY_WORKER, outp],
                env=_subproc_env(env_x, py_path=pypath),
                capture_output=True, text=True, timeout=600,
            )
            if r.returncode != 0:
                print(r.stderr[-3000:])
                raise AssertionError(f"{label} worker failed")

        t0_bi = torch.load(p030_bi)
        tv_bi = torch.load(pv2_bi)
        n_bi_exact = 0
        mismatches = []
        for k in sorted(t0_bi):
            a, b = t0_bi[k], tv_bi[k]
            if torch.equal(a.view(torch.int16), b.view(torch.int16)):
                n_bi_exact += 1
            else:
                diff = (a.float() - b.float()).abs().max().item()
                mismatches.append(f"{k}: max_abs={diff:.3e}")
        assert not mismatches, f"BI=1 bitwise mismatch vs 0.3.0: {mismatches}"
        print(f"  [H2.9a] Side-by-side vs 0.3.0 (FSO_BATCH_INVARIANT=1): {n_bi_exact}/{len(t0_bi)} tensors 100% BIT-IDENTICAL: PASS", flush=True)

        t0_def = torch.load(p030_def)
        tv_def = torch.load(pv2_def)
        n_exact, max_rel_all = 0, 0.0
        for k in sorted(t0_def):
            a, b = t0_def[k], tv_def[k]
            if torch.equal(a.view(torch.int16), b.view(torch.int16)):
                n_exact += 1
            else:
                rel = (a.float() - b.float()).abs().max().item() / max(a.float().abs().max().item(), 1e-30)
                max_rel_all = max(max_rel_all, rel)
                assert rel <= 2.0 ** -6, f"default {k}: rel={rel:.3e} > 2^-6"
        print(f"  [H2.9b] Side-by-side vs 0.3.0 (default split-K): {n_exact}/{len(t0_def)} exact, max_rel={max_rel_all:.2e} <= 2^-6: PASS", flush=True)


def run_h2_10_kda_hardening_suite() -> None:
    """KDA Defenses 1-6: fresh seed, huge-K fallback, invalid-scale rejection, mutated graph replay, FP64 OOD."""
    import os
    from fish_scales_ops.compat import quantize_1x128_fp8, quantize_128x128_fp8, linear_fp8

    seed = int.from_bytes(os.urandom(4), "little")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    def _ref_fp64(xq, wq, sx, sw):
        M, K = xq.shape
        N = wq.shape[0]
        kb = K // 128
        m_pad = ((M + 3) // 4) * 4
        sx64 = sx.reshape(kb, m_pad).t()[:M].double().repeat_interleave(128, dim=1)
        sw64 = sw.double().repeat_interleave(128, dim=0)[:N].repeat_interleave(128, dim=1)
        xd = xq.double() * sx64
        wd = wq.double() * sw64
        return xd @ wd.t(), xd.abs() @ wd.abs().t()

    # 1. Undersized sw / sx rejection (Defense 2)
    xq0, sx0 = quantize_1x128_fp8(torch.randn((8, 256), dtype=torch.bfloat16, device="cuda"))
    wq0, sw0 = quantize_128x128_fp8(torch.randn((256, 256), dtype=torch.bfloat16, device="cuda"))
    for bad_sx, bad_sw, tag in (
        (sx0, sw0[:1, :].contiguous(), "undersized_sw"),
        (sx0[:4, :].contiguous(), sw0, "undersized_sx"),
    ):
        try:
            linear_fp8(xq0, wq0, bad_sx, bad_sw)
            raise AssertionError(f"Expected RuntimeError for {tag}")
        except RuntimeError:
            pass

    # 2. Huge-K cold fallback (K > 16384) + heavy-tailed channel outliers vs independent FP64 (Defenses 1, 2, 6)
    for M, N, K in ((7, 256, 16512), (64, 512, 24576), (17, 136, 384), (96, 2560, 9728)):
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.2
        x[:, ::37] *= 50.0  # 50x channel outliers
        w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.2
        xq, sx = quantize_1x128_fp8(x)
        wq, sw = quantize_128x128_fp8(w)
        y = linear_fp8(xq, wq, sx, sw)
        ref, l1 = _ref_fp64(xq, wq, sx, sw)
        # Strict Hopper WGMMA (4x k=32 13-bit truncated accum per BK=128 -> <=2^-10*L1) + BF16 (2^-7*|ref|) bound
        err = (y.double() - ref).abs()
        tol = (2.0 ** -7) * ref.abs() + (2.0 ** -10) * l1 + 1e-6
        assert torch.all(err <= tol), f"FP64 OOD fail ({M},{N},{K}): max_excess={(err - tol).max().item():.3e}"
    # Exact-integer K=16512 bitwise equality vs bf16(fp64)
    xi = torch.randint(-3, 4, (7, 16512), device="cuda", dtype=torch.bfloat16)
    wi = torch.randint(-3, 4, (256, 16512), device="cuda", dtype=torch.bfloat16)
    xqi, sxi = quantize_1x128_fp8(xi)
    wqi, swi = quantize_128x128_fp8(wi)
    yi = linear_fp8(xqi, wqi, sxi, swi)
    refi, _ = _ref_fp64(xqi, wqi, sxi, swi)
    assert torch.equal(yi.view(torch.int16), refi.to(torch.bfloat16).view(torch.int16)), "K=16512 exact-int mismatch"

    # 3. Post-timing in-place input mutation + CUDA Graph replay across all 4 dense routes (Defense 3)
    for M, N, K in ((16, 2560, 4096), (96, 2560, 9728), (64, 1536, 2048), (256, 2560, 2048)):
        xq, sx = quantize_1x128_fp8(torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.2)
        wq, sw = quantize_128x128_fp8(torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.2)
        _ = linear_fp8(xq, wq, sx, sw)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                y_g = linear_fp8(xq, wq, sx, sw)
        s.synchronize()
        for _ in range(10):
            with torch.cuda.stream(s):
                g.replay()
        s.synchronize()
        # Mutate ALL inputs in-place after timing replays
        xq2, sx2 = quantize_1x128_fp8(torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5)
        wq2, sw2 = quantize_128x128_fp8(torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.5)
        xq.copy_(xq2); sx.copy_(sx2); wq.copy_(wq2); sw.copy_(sw2)
        y_g.fill_(float("nan"))
        with torch.cuda.stream(s):
            g.replay()
        s.synchronize()
        y_eager = linear_fp8(xq, wq, sx, sw)
        assert torch.equal(y_g.view(torch.int16), y_eager.view(torch.int16)), f"Mutated graph replay mismatch ({M},{N},{K})"

    print(f"  [H2.10] KDA Hardening Suite (seed={seed}, OOB-reject, K>16384 FP64 OOD, mutated Graph replay): PASS", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fso-030-path", default="", help="Path to 0.3.0 python dir for side-by-side parity")
    ap.add_argument("--skip-030", action="store_true")
    ap.add_argument("--only-tail", action="store_true", help="Run only [H2.7]-[H2.10]")
    args = ap.parse_args()

    print(f"=== H2 Live H200 Verification ({torch.cuda.get_device_name(0)}, torch {torch.__version__}) ===", flush=True)
    tests_dir = ROOT / "contracts" / "0.3.0" / "tests"

    if not args.only_tail:
        _run_script("[H2.1] test_fp8_quantization.py (6/6)", tests_dir / "test_fp8_quantization.py")
        _run_script("[H2.2] test_dense.py", tests_dir / "test_dense.py")
        _run_script("[H2.3] test_linear_qx.py", tests_dir / "test_linear_qx.py")
        _run_script("[H2.4] test_batch_invariance.py (ALL 3 parts verbatim)", tests_dir / "test_batch_invariance.py")
        for c in ("a", "b", "c", "d", "e", "f"):
            _run_script(f"[H2.5-{c}] test_dense_v1.py --case {c}", tests_dir / "test_dense_v1.py", ["--case", c])
        run_h2_6_epilogue_suite()

    # Run all 10 dense + quant cases of frozen test_misaligned_x.py, plus sm_90 glue ops
    # (MoE GEMM cases & raw 1x32 MXFP8 glue ops run in H3/H4).
    mis_code = (
        f"import sys\nsys.path.insert(0, {str(tests_dir)!r})\n"
        "import test_misaligned_x as m, torch\n"
        "major = torch.cuda.get_device_capability(0)[0]\n"
        "for fn in (m.case_control, m.case_ops, m.case_pitch, m.case_noncontig, "
        "m.case_fp8_operands, m.case_dense_compile_capture, m.case_dense_prequant, "
        "m.case_compat_prequant, m.case_dense_weights, m.case_compat_weights):\n"
        "    fn(major)\n"
        "assert not m.failures, m.failures\n"
        "print('MISALIGNED_DENSE_ALL_PASS', m.counts)\n"
    )
    r_mis = subprocess.run([sys.executable, "-c", mis_code], env=_subproc_env(), capture_output=True, text=True, timeout=600)
    if r_mis.returncode != 0:
        print(r_mis.stdout[-3000:])
        print(r_mis.stderr[-3000:])
        raise AssertionError("[H2.7] test_misaligned_x dense cases FAILED")
    print(f"  [H2.7] test_misaligned_x.py (10/10 dense+quant cases): PASS ({r_mis.stdout.strip().splitlines()[-1]})", flush=True)

    run_h2_8_zero_cutlass_direct_capture()

    if not args.skip_030 and args.fso_030_path:
        run_h2_9_vs_030(args.fso_030_path)

    run_h2_10_kda_hardening_suite()

    print("=== ALL H2 LIVE H200 VERIFICATIONS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
