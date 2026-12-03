#!/usr/bin/env python3
"""Targeted Adversarial Probe for Static-Audit Findings (Items #2 & #3):
Compare BOTH v2 (/home/aniya/fso_v2_h200/python) AND 0.3.0 (/home/aniya/fish-scales-ops/python)
in isolated subprocesses so we know what is inherited from 0.3.0 vs v2-introduced!

- Item #2: PDL 2ms delayed-writer GPU probes on:
    * moe_combine / moe_combine_sorted (delayed write to slot_of_flat + topk_w, AND delayed write to dn)
    * quantize_1x128_fp8 (lanes K=512, fallback K=640) & fso.dense.quantize_activation (delayed write to x)
- Item #3: Specific crash / corruption / precision repros:
    * 3a: moe_topk_from_logits with <topk finite + rest -inf, and 1 NaN logit (renorm=T/F, E=64/256/512)
    * 3b: quantize_1x128_fp8 with M=1,K=1001 (odd K) & NaN/+Inf (use_ue8m0=False/True)
    * 3c: silu_chunk_mul_quantize_1x128_sorted_sm90 with g=-7.0, u=100.0 vs FP64 & 0.3.0
    * 3d: linear_fp8 with undersized sw (sw.shape[0]=1 for N=256), K=0, and K=16512/24576/32768 (Normal cold fallback)
    * 3e: moe_combine with M=4, H=0
    * 3f: FSO_SM90_SPLITK_S=4 on (80, 2048, 4096)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile

V2_PY = os.environ.get("FSO_V2_PY", "/home/aniya/fso_v2_h200/python")
V030_PY = os.environ.get("FSO_030_PY", "/home/aniya/fish-scales-ops/python")


def run_sub(label: str, pypath: str, code: str, env_extra: dict[str, str] | None = None, timeout: int = 120):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FSO_")}
    env["PYTHONPATH"] = pypath
    if env_extra:
        env.update(env_extra)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)
    print(f"--- [{label}] rc={r.returncode} ---")
    if r.stdout.strip():
        print(r.stdout.strip())
    if r.stderr.strip():
        print("STDERR:", r.stderr.strip()[-1200:])
    return r


PDL_WORKER = r"""
import os, tempfile, torch
from torch.utils.cpp_extension import load_inline
import fish_scales_ops as fso

CPP = '''
#include <torch/extension.h>
void pdl_delayed_copy2(torch::Tensor dst1, torch::Tensor src1, torch::Tensor dst2, torch::Tensor src2, int64_t spin_ns);
void pdl_early_read(torch::Tensor p, torch::Tensor stale);
'''
CU = '''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void pdl_delayed_copy2_kernel(
    uint8_t* d1, const uint8_t* s1, int64_t n1,
    uint8_t* d2, const uint8_t* s2, int64_t n2,
    unsigned long long spin_ns) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < spin_ns);
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n1; i += stride) d1[i] = s1[i];
  for (int64_t i = tid; i < n2; i += stride) d2[i] = s2[i];
}

__global__ void pdl_early_read_kernel(const volatile uint16_t* p, int64_t n, int* stale) {
  int c = 0;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) c += (p[i] == 0);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  atomicAdd(stale, c);
}

void pdl_delayed_copy2(torch::Tensor dst1, torch::Tensor src1, torch::Tensor dst2, torch::Tensor src2, int64_t spin_ns) {
  pdl_delayed_copy2_kernel<<<4, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint8_t*>(dst1.data_ptr()),
      reinterpret_cast<const uint8_t*>(src1.data_ptr()),
      dst1.numel() * dst1.element_size(),
      reinterpret_cast<uint8_t*>(dst2.data_ptr()),
      reinterpret_cast<const uint8_t*>(src2.data_ptr()),
      dst2.numel() * dst2.element_size(),
      static_cast<unsigned long long>(spin_ns));
}

void pdl_early_read(torch::Tensor p, torch::Tensor stale) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = 1;
  cfg.blockDim = 256;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, pdl_early_read_kernel,
      reinterpret_cast<const volatile uint16_t*>(p.data_ptr()),
      p.numel(), stale.data_ptr<int>()) == cudaSuccess);
}
'''

bdir = os.path.join(tempfile.gettempdir(), f"audit_pdl_ext_{os.getuid()}")
os.makedirs(bdir, exist_ok=True)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"
ext = load_inline(name="audit_pdl_ext2", cpp_sources=CPP, cuda_sources=CU,
                  functions=["pdl_delayed_copy2", "pdl_early_read"], extra_cuda_cflags=["-O3"],
                  build_directory=bdir, verbose=False)

DELAY = 2_000_000  # 2ms exact via %globaltimer
dev = "cuda"
torch.manual_seed(123)

# 0. Positive control: prove PDL overlap window is open!
ctl_src = torch.ones(256, dtype=torch.int16, device=dev)
ctl_dst = torch.zeros_like(ctl_src)
ctl_dummy = torch.empty(1, dtype=torch.int32, device=dev)
ctl_stale = torch.zeros(1, dtype=torch.int32, device=dev)
torch.cuda.synchronize()
ext.pdl_delayed_copy2(ctl_dst, ctl_src, ctl_dummy, ctl_dummy, DELAY)
ext.pdl_early_read(ctl_dst, ctl_stale)
torch.cuda.synchronize()
print(f"PDL_POSITIVE_CONTROL: stale={ctl_stale.item()}/256 (must be >0 to prove overlap window is open!)")

# 1. moe_combine / moe_combine_sorted: delayed writer writes slot_of_flat & topk_w!
M, P, H, tk = 32, 256, 256, 8
dn = (torch.randn(P, H, device=dev) * 0.25).bfloat16()
dn[0].fill_(99.0)  # Poison slot 0!
sof_final = torch.randint(1, P, (M * tk,), dtype=torch.int32, device=dev)
tw_final = torch.softmax(torch.randn(M, tk, device=dev, dtype=torch.float32), dim=-1)
ref_comb = fso.compat.moe_combine_sorted(dn, sof_final, tw_final)
torch.cuda.synchronize()

for trial in range(5):
    sof_live = torch.zeros_like(sof_final)       # Poison: all point to slot 0 (val=99.0)!
    tw_live = torch.full_like(tw_final, -10.0)   # Poison weight!
    torch.cuda.synchronize()
    ext.pdl_delayed_copy2(sof_live, sof_final, tw_live, tw_final, DELAY)
    got_cs = fso.compat.moe_combine_sorted(dn, sof_live, tw_live)
    torch.cuda.synchronize()
    eq = torch.equal(got_cs.view(torch.int16), ref_comb.view(torch.int16))
    if not eq:
        ndiff = (got_cs.view(torch.int16) != ref_comb.view(torch.int16)).sum().item()
        max_d = (got_cs.float() - ref_comb.float()).abs().max().item()
        print(f"PDL_COMBINE_ROUTING_RACE trial={trial}: STALE READ DETECTED! diff={ndiff}/{got_cs.numel()}, max_abs={max_d:.3e}, sample_got={got_cs[0,:4].tolist()} vs ref={ref_comb[0,:4].tolist()}")
        break
else:
    print("PDL_COMBINE_ROUTING_RACE: PASS (0/5 stale reads)")

# Also test moe_combine (3D) delayed write to slot_of_flat & topk_w
for trial in range(5):
    sof_live = torch.zeros_like(sof_final)
    tw_live = torch.full_like(tw_final, -10.0)
    torch.cuda.synchronize()
    ext.pdl_delayed_copy2(sof_live, sof_final, tw_live, tw_final, DELAY)
    got_c = fso.compat.moe_combine(dn.view(1, P, H), sof_live, tw_live)
    torch.cuda.synchronize()
    if not torch.equal(got_c.view(torch.int16), ref_comb.view(torch.int16)):
        ndiff = (got_c.view(torch.int16) != ref_comb.view(torch.int16)).sum().item()
        print(f"PDL_COMBINE3D_ROUTING_RACE trial={trial}: STALE READ DETECTED! diff={ndiff}/{got_c.numel()}")
        break
else:
    print("PDL_COMBINE3D_ROUTING_RACE: PASS (0/5 stale reads)")

# 2. moe_combine_sorted: delayed writer writes dn!
for trial in range(5):
    dn_live = torch.full_like(dn, -99.0)
    dummy = torch.empty(1, dtype=torch.int32, device=dev)
    torch.cuda.synchronize()
    ext.pdl_delayed_copy2(dn_live, dn, dummy, dummy, DELAY)
    got_dn = fso.compat.moe_combine_sorted(dn_live, sof_final, tw_final)
    torch.cuda.synchronize()
    if not torch.equal(got_dn.view(torch.int16), ref_comb.view(torch.int16)):
        ndiff = (got_dn.view(torch.int16) != ref_comb.view(torch.int16)).sum().item()
        print(f"PDL_COMBINE_DN_RACE trial={trial}: STALE READ DETECTED! diff={ndiff}/{got_dn.numel()}")
        break
else:
    print("PDL_COMBINE_DN_RACE: PASS (0/5 stale reads)")

# 3. quantize_1x128_fp8 (lanes K=512, fallback K=640) & dense.quantize_activation: delayed writer writes x!
for tag, K_q, fn in (
    ("q1x128_lanes_512", 512, lambda t: fso.compat.quantize_1x128_fp8(t, use_ue8m0=False)),
    ("q1x128_fallback_640_ue1", 640, lambda t: fso.compat.quantize_1x128_fp8(t, use_ue8m0=True)),
    ("q1x128_contract_512", 512, lambda t: fso.dense.quantize_activation(t)),
):
    x_final = (torch.randn(64, K_q, device=dev) * 0.2).bfloat16()
    rq, rs = fn(x_final)
    torch.cuda.synchronize()
    dummy = torch.empty(1, dtype=torch.int32, device=dev)
    for trial in range(5):
        x_live = torch.full_like(x_final, -99.0)
        torch.cuda.synchronize()
        ext.pdl_delayed_copy2(x_live, x_final, dummy, dummy, DELAY)
        gq, gs = fn(x_live)
        torch.cuda.synchronize()
        if not (torch.equal(gq.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(gs.contiguous().view(torch.int32), rs.contiguous().view(torch.int32))):
            ndq = (gq.view(torch.uint8) != rq.view(torch.uint8)).sum().item()
            print(f"PDL_{tag} trial={trial}: STALE READ DETECTED! q_diff={ndq}/{gq.numel()}")
            break
    else:
        print(f"PDL_{tag}: PASS (0/5 stale reads)")
"""


REPROS_WORKER = r"""
import math, os, sys, traceback, torch
import fish_scales_ops as fso
dev = "cuda"

print("[3a] moe_topk_from_logits <topk finite + rest -inf, and 1 NaN logit:")
for E in (64, 256, 512):
    lg = torch.full((2, E), float("-inf"), dtype=torch.float32, device=dev)
    lg[0, 3] = 1.0; lg[0, 7] = 2.0  # only 2 finite logits for topk=4
    lg[1, :] = 1.0; lg[1, 0] = float("nan"); lg[1, 32] = 100.0  # 1 NaN at expert 0
    for renorm in (True, False):
        ids, w, _ = fso.compat.moe_topk_from_logits(lg, 4, renormalize=renorm)
        print(f"  E={E:3d} renorm={int(renorm)} | <topk_fin: ids={ids[0].tolist()} w={[round(x,4) if math.isfinite(x) else x for x in w[0].tolist()]} | 1_nan@0: ids={ids[1].tolist()} w={[round(x,4) if math.isfinite(x) else x for x in w[1].tolist()]}")

print("\n[3b] quantize_1x128_fp8 M=1,K=1001 & M=2,K=1001 & M=1,K=1002 & NaN/+Inf:")
for M_q, K_q in ((1, 1001), (2, 1001), (1, 1002)):
    try:
        x = torch.ones((M_q, K_q), dtype=torch.bfloat16, device=dev)
        q, s = fso.compat.quantize_1x128_fp8(x, use_ue8m0=False)
        torch.cuda.synchronize()
        print(f"  ({M_q},{K_q}): OK q.shape={tuple(q.shape)} s.shape={tuple(s.shape)} q_last={q[0,-1].float().item()} s0={s.reshape(-1)[0].item():.6e}")
    except Exception as e:
        print(f"  ({M_q},{K_q}): RAISED {type(e).__name__}: {e}")

for ue in (False, True):
    x = torch.ones((2, 256), dtype=torch.bfloat16, device=dev)
    x[0, 5] = float("nan")
    x[1, 5] = float("+inf")
    q, s = fso.compat.quantize_1x128_fp8(x, use_ue8m0=ue)
    torch.cuda.synchronize()
    print(f"  NaN/+Inf ue={int(ue)}: s.shape={tuple(s.shape)} s={s.cpu().tolist()} | row0(nan) q0={q[0,0].float().item()} q5={q[0,5].float().item()} | row1(+inf) q0={q[1,0].float().item()} q5={q[1,5].float().item()}")

print("\n[3c] silu_chunk_mul_quantize_1x128_sorted_sm90 with g=-7.0, u=100.0 (and g=-5..-12):")
P, INTER = 8, 128
gu = torch.zeros((P, 2 * INTER), dtype=torch.bfloat16, device=dev)
gs = [-5.0, -6.0, -7.0, -8.0, -9.0, -10.0, -11.0, -12.0]
for i, gv in enumerate(gs):
    gu[i, :INTER] = gv
    gu[i, INTER:] = 100.0
fts = torch.arange(P, dtype=torch.int32, device=dev)
dq, sd = fso.compat.silu_chunk_mul_quantize_1x128_sorted_sm90(gu, fts)
torch.cuda.synchronize()
for i, gv in enumerate(gs):
    ref64 = (gv / (1.0 + math.exp(-gv))) * 100.0
    got_val = dq[i, 0].float().item() * sd[0, i].item()
    rel = abs(got_val - ref64) / max(abs(ref64), 1e-30)
    print(f"  g={gv:5.1f}, u=100.0 -> got={got_val:.6e} (q={dq[i,0].float().item()}, s={sd[0,i].item():.6e}) | fp64={ref64:.6e} | rel_err={rel:.3e}")

print("\n[3d] linear_fp8 undersized sw, K=0, and Normal cold fallback K=16512/24576/32768:")
# Undersized sw: sw.shape[0]=1 for N=256!
try:
    xq = torch.ones((16, 512), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
    wq = torch.ones((256, 512), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
    sx = torch.ones((16, 4), dtype=torch.float32, device=dev)
    sw_small = torch.ones((1, 4), dtype=torch.float32, device=dev)
    y = fso.compat.linear_fp8(xq, wq, sx, sw_small)
    torch.cuda.synchronize()
    print(f"  undersized_sw (sw=(1,4) for N=256): NO ERROR! y.shape={tuple(y.shape)} row0_col0={y[0,0].float().item()} row0_col200={y[0,200].float().item()} finite={torch.isfinite(y).all().item()}")
except Exception as e:
    print(f"  undersized_sw (sw=(1,4) for N=256): RAISED {type(e).__name__}: {e}")

# K=0:
try:
    xq0 = torch.empty((16, 0), dtype=torch.float8_e4m3fn, device=dev)
    wq0 = torch.empty((128, 0), dtype=torch.float8_e4m3fn, device=dev)
    sx0 = torch.empty((16, 0), dtype=torch.float32, device=dev)
    sw0 = torch.empty((1, 0), dtype=torch.float32, device=dev)
    y0 = fso.compat.linear_fp8(xq0, wq0, sx0, sw0)
    torch.cuda.synchronize()
    print(f"  K=0: NO ERROR! y0.shape={tuple(y0.shape)} all_zero={(y0.float()==0).all().item()} finite={torch.isfinite(y0).all().item()}")
except Exception as e:
    print(f"  K=0: RAISED {type(e).__name__}: {e}")

# Normal cold fallback K=16512, 24576, 32768 (M=128, N=256)
for K_h in (16512, 24576, 32768):
    try:
        M_h, N_h = 128, 256
        kb, nb = K_h // 128, N_h // 128
        g = torch.Generator(device=dev).manual_seed(K_h)
        xq = torch.randint(-2, 3, (M_h, K_h), device=dev, generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
        wq = torch.randint(-2, 3, (N_h, K_h), device=dev, generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
        sx = torch.pow(2.0, torch.randint(-2, 1, (kb, M_h), device=dev, generator=g, dtype=torch.int32).float()).t()
        sw = torch.pow(2.0, torch.randint(-2, 1, (nb, kb), device=dev, generator=g, dtype=torch.int32).float())
        dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
        y = fso.dense.linear(xq, dw, x_scale=sx)
        torch.cuda.synchronize()
        x64 = (xq.double().view(M_h, kb, 128) * sx.double().unsqueeze(2)).view(M_h, K_h)
        w64 = (wq.double().view(N_h, kb, 128) * sw.double().repeat_interleave(128, dim=0).unsqueeze(2)).view(N_h, K_h)
        ref = (x64 @ w64.t()).bfloat16()
        eq = torch.equal(y.view(torch.int16), ref.view(torch.int16))
        print(f"  Normal cold fallback (128,256,{K_h}): bit_exact_vs_fp64={eq} max_abs={(y.double()-(x64@w64.t())).abs().max().item():.3e}")
    except Exception as e:
        print(f"  Normal cold fallback (128,256,{K_h}): RAISED {type(e).__name__}: {e}")

print("\n[3e] moe_combine & moe_combine_sorted with M=4, H=0:")
for cname, fn in (
    ("moe_combine", lambda: fso.compat.moe_combine(torch.empty((1, 4, 0), dtype=torch.bfloat16, device=dev), torch.arange(4, dtype=torch.int32, device=dev), torch.ones((4, 1), dtype=torch.float32, device=dev))),
    ("moe_combine_sorted", lambda: fso.compat.moe_combine_sorted(torch.empty((4, 0), dtype=torch.bfloat16, device=dev), torch.arange(4, dtype=torch.int32, device=dev), torch.ones((4, 1), dtype=torch.float32, device=dev))),
):
    try:
        out0 = fn()
        torch.cuda.synchronize()
        print(f"  {cname} (M=4, H=0): OK out.shape={tuple(out0.shape)}")
    except Exception as e:
        print(f"  {cname} (M=4, H=0): RAISED {type(e).__name__}: {e}")
"""


SPLITK_S4_WORKER = r"""
import os, torch
import fish_scales_ops as fso
dev = "cuda"
M, N, K = 80, 2048, 4096
kb, nb, mp = K // 128, (N + 127) // 128, (M + 3) & ~3
g = torch.Generator(device=dev).manual_seed(802048)
xq = torch.randint(-2, 3, (M, K), device=dev, generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
wq = torch.randint(-2, 3, (N, K), device=dev, generator=g, dtype=torch.int32).to(torch.float8_e4m3fn)
sx = torch.pow(2.0, torch.randint(-2, 1, (kb, mp), device=dev, generator=g, dtype=torch.int32).float()).t()
sw = torch.pow(2.0, torch.randint(-2, 1, (nb, kb), device=dev, generator=g, dtype=torch.int32).float())
dw = fso.dense.prepare_weight(wq, format="bsfp8", scale=sw)
y = fso.dense.linear(xq, dw, x_scale=sx)
torch.cuda.synchronize()
x64 = (xq.double().view(M, kb, 128) * sx[:M, :].double().unsqueeze(2)).view(M, K)
w64 = (wq.double().view(N, kb, 128) * sw.double().repeat_interleave(128, dim=0)[:N, :].unsqueeze(2)).view(N, K)
ref = (x64 @ w64.t()).bfloat16()
eq = torch.equal(y.view(torch.int16), ref.view(torch.int16))
max_abs = (y.double() - (x64 @ w64.t())).abs().max().item()
print(f"(80,2048,4096) S=4: bit_exact_vs_fp64={eq}, max_abs={max_abs:.3e}")
"""


def main():
    print("=" * 80)
    print("ITEM #2: PDL 2ms DELAYED-WRITER PROBES (v2 vs 0.3.0)")
    print("=" * 80, flush=True)
    run_sub("PDL v2", V2_PY, PDL_WORKER)
    run_sub("PDL 0.3.0", V030_PY, PDL_WORKER)

    print("\n" + "=" * 80)
    print("ITEM #3: SPECIFIC CRASH / CORRUPTION / PRECISION REPROS (v2 vs 0.3.0)")
    print("=" * 80, flush=True)
    run_sub("REPROS v2", V2_PY, REPROS_WORKER)
    run_sub("REPROS 0.3.0", V030_PY, REPROS_WORKER)

    print("\n" + "=" * 80)
    print("ITEM #3f: FSO_SM90_SPLITK_S=4 on (80, 2048, 4096) (v2 vs 0.3.0)")
    print("=" * 80, flush=True)
    for extra_tag, ex in (("rule+S4", {"FSO_SM90_SPLITK_S": "4", "FSO_LOG": "1"}), ("force+S4", {"FSO_SM90_DENSE_SPLITK": "force", "FSO_SM90_SPLITK_S": "4", "FSO_LOG": "1"})):
        run_sub(f"3f v2 {extra_tag}", V2_PY, SPLITK_S4_WORKER, ex)
        run_sub(f"3f 0.3.0 {extra_tag}", V030_PY, SPLITK_S4_WORKER, ex)


if __name__ == "__main__":
    main()
