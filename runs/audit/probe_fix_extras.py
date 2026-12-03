"""Verify the 3 remaining newly-fixed edge cases directly on production libfso_kernels_sm100.so:
  1. 2-byte aligned (odd-element-offset) bias & residual views on ALL 4 dense kernel families.
  2. M=0 safe early-return on ALL 4 dense kernel families.
  3. Wide quantize_1x32 / silu_chunk_mul_quantize_1x32 honoring use_ue8m0=0 + grouped quant zeroed out_sf.
"""
from __future__ import annotations

import pathlib
import sys
import torch
import tvm_ffi

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PROD_SO = ROOT / "python" / "fish_scales_ops" / "_lib" / "libfso_kernels_sm100.so"


def run_dense_extras():
    import fish_scales_ops as fso
    import fish_scales_ops.compat as compat
    mod = tvm_ffi.load_module(str(PROD_SO))
    g = torch.Generator(device="cuda").manual_seed(424242)

    M, N, K = 65, 256, 512
    x_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=g)
    w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device="cuda", generator=g)
    xq, sx = compat.quantize_1x32_fp8(x_bf16)
    wq, sw = compat.quantize_1x32_fp8(w_bf16)
    sx_u8, sw_u8 = sx.view(torch.uint8).reshape(-1), sw.view(torch.uint8).reshape(-1)
    dw = fso.dense.DenseWeight(kind="mxfp8", format="mxfp8", arch=100, in_features=K, out_features=N, weight=wq, scale=sw)

    # Deliberately 2-byte aligned (odd BF16 element offset -> data_ptr() % 4 == 2)!
    bias_buf = torch.randn((N + 1,), dtype=torch.bfloat16, device="cuda", generator=g)
    bias_odd = bias_buf[1 : 1 + N]
    assert bias_odd.data_ptr() % 4 == 2, f"expected 2B alignment, got {bias_odd.data_ptr() % 16}"
    res_buf = torch.randn((M * N + 1,), dtype=torch.bfloat16, device="cuda", generator=g)
    res_odd = res_buf[1 : 1 + M * N].view(M, N)
    assert res_odd.data_ptr() % 4 == 2, f"expected 2B alignment, got {res_odd.data_ptr() % 16}"

    ref = fso.dense.linear(xq, dw, x_scale=sx, bias=bias_odd.contiguous().clone(), residual=res_odd.contiguous().clone(), activation="gelu_erf")
    # 1. Odd-offset bias + residual on PeakGemm, SplitK, Persistent
    for kn, mode in [
        ("sm100_peak_256x256_c2x1_clc_sw4_epi", "peak"),
        ("sm100_peak_128x192_c1x1_epi", "peak"),
        ("sm100_sk_128x16_s4_epi", "sk"),
        ("sm100_sk_128x64_s2_epi", "sk"),
        ("sm100_sp_128x32_epi", "sp"),
        ("sm100_sp_256x64_c2x1_epi", "sp"),
    ]:
        out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        fn = mod[kn]
        if mode == "peak":
            fn(xq, wq, out, sx_u8, sw_u8, bias_odd, res_odd, 1, 1, 1, 74)
        elif mode == "sk":
            fn(wq, xq, out, sw_u8, sx_u8, bias_odd, res_odd, 1, 1, 1, 2)
        else:
            fn(wq, xq, out, sw_u8, sx_u8, bias_odd, res_odd, 1, 1, 1, 2, 74)
        torch.cuda.synchronize()
        max_diff = (out.float() - ref.float()).abs().max().item()
        assert max_diff == 0.0, f"FAIL odd_align {kn}: max_diff={max_diff}"
        print(f"  [PASS] odd_2B_align_{kn}: ptr%4=2 max_diff={max_diff:.4f}")

    # 2. Odd-offset bias on QOut (at N=256 non-multiple of 512!)
    ref_q, ref_s = fso.dense.linear_quantized(xq, dw, x_scale=sx, bias=bias_odd.contiguous().clone(), activation="gelu_erf")
    m_pad = ((M + 127) // 128) * 128
    for kn in ("sm100_qout_128x128_c1x1", "sm100_qout_256x128_c2x1"):
        oq = torch.empty((M, N), dtype=torch.float8_e4m3fn, device="cuda")
        os_ = torch.full((m_pad * (N // 128),), -1, dtype=torch.int32, device="cuda")
        mod[kn](xq, wq, oq.view(torch.uint32).reshape(-1), os_, sx_u8, sw_u8, bias_odd, 1, 1, 74)
        torch.cuda.synchronize()
        qd = int((oq.view(torch.uint8) != ref_q.view(torch.uint8)).sum().item())
        sd = int((os_ != ref_s.reshape(-1)).sum().item())
        assert qd == 0 and sd == 0, f"FAIL odd_align {kn}: qd={qd} sd={sd}"
        print(f"  [PASS] odd_2B_align_{kn}: ptr%4=2 q_diff=0 s_diff=0")

    # 3. M=0 safe early-return on ALL 4 dense families
    x0 = torch.empty((0, K), dtype=torch.float8_e4m3fn, device="cuda")
    y0 = torch.empty((0, N), dtype=torch.bfloat16, device="cuda")
    r0 = torch.empty((0, N), dtype=torch.bfloat16, device="cuda")
    s0 = torch.empty((128,), dtype=torch.uint8, device="cuda")
    oq0 = torch.empty((0,), dtype=torch.uint32, device="cuda")
    os0 = torch.empty((128,), dtype=torch.int32, device="cuda")
    mod["sm100_peak_256x256_c2x1_clc_sw4_epi"](x0, wq, y0, s0, sw_u8, bias_odd, r0, 1, 1, 1, 74)
    mod["sm100_sk_128x64_s4_epi"](wq, x0, y0, sw_u8, s0, bias_odd, r0, 1, 1, 1, 2)
    mod["sm100_sp_128x64_epi"](wq, x0, y0, sw_u8, s0, bias_odd, r0, 1, 1, 1, 2, 74)
    mod["sm100_qout_256x128_c2x1"](x0, wq, oq0, os0, s0, sw_u8, bias_odd, 1, 1, 74)
    torch.cuda.synchronize()
    print("  [PASS] M=0 safe early-return across all 4 dense families")


def run_v2_quant_extras():
    import fish_scales_ops.compat as compat
    mod = tvm_ffi.load_module(str(PROD_SO))
    g = torch.Generator(device="cuda").manual_seed(777)

    # 4. Wide quantize_1x32 & silu_chunk_mul_quantize_1x32 direct call with use_ue8m0=0
    # Compare against narrow kernel (forced via 8B-only aligned input view, or direct narrow call)
    M, K = 65, 512
    m_pad = ((M + 127) // 128) * 128
    x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda", generator=g) * 3.7
    q_ref = torch.empty((M, K), dtype=torch.float8_e4m3fn, device="cuda")
    s_ref = torch.full((m_pad * (K // 128),), -1, dtype=torch.int32, device="cuda")
    grid_n = (m_pad * (K // 128) + 7) // 8
    mod["quantize_1x32_packed_narrow_sm100"](
        x.view(torch.int64).reshape(-1), q_ref.view(torch.int32).reshape(-1), s_ref, M, K, m_pad, 0, 1, grid_n, 0
    )
    q_w, s_w = torch.ops.fish_scales_ops.quantize_1x32_packed(x, False)
    torch.cuda.synchronize()
    assert torch.equal(q_w.view(torch.uint8), q_ref.view(torch.uint8)), "wide vs narrow q mismatch (use_ue8m0=0)"
    assert torch.equal(s_w.reshape(-1), s_ref), "wide vs narrow s mismatch (use_ue8m0=0)"
    # Verify use_ue8m0=0 actually produces DIFFERENT (non-pow2) scales than use_ue8m0=1!
    _, s_ue = torch.ops.fish_scales_ops.quantize_1x32_packed(x, True)
    assert not torch.equal(s_w.reshape(-1), s_ue.reshape(-1)), "use_ue8m0=0 produced identical scales to use_ue8m0=1!"
    print("  [PASS] quantize_1x32_packed_wide_sm100(use_ue8m0=0) bit-exact vs narrow & distinct from ue8m0=1")

    gu = torch.randn((M, 2 * K), dtype=torch.bfloat16, device="cuda", generator=g) * 2.5
    sq_ref = torch.empty((M, K), dtype=torch.float8_e4m3fn, device="cuda")
    ss_ref = torch.full((m_pad * (K // 128),), -1, dtype=torch.int32, device="cuda")
    mod["silu_chunk_mul_quantize_1x32_narrow_sm100"](
        gu.view(torch.int64).reshape(-1), sq_ref.view(torch.int32).reshape(-1), ss_ref, M, K, m_pad, 0, 1, grid_n, 0
    )
    sq_w, ss_w = torch.ops.fish_scales_ops.silu_chunk_mul_quantize_1x32(gu, False)
    torch.cuda.synchronize()
    assert torch.equal(sq_w.view(torch.uint8), sq_ref.view(torch.uint8)), "silu wide vs narrow q mismatch (use_ue8m0=0)"
    assert torch.equal(ss_w.reshape(-1), ss_ref), "silu wide vs narrow s mismatch (use_ue8m0=0)"
    _, ss_ue = torch.ops.fish_scales_ops.silu_chunk_mul_quantize_1x32(gu, True)
    assert not torch.equal(ss_w.reshape(-1), ss_ue.reshape(-1)), "silu use_ue8m0=0 identical to use_ue8m0=1!"
    print("  [PASS] silu_chunk_mul_quantize_1x32_wide_sm100(use_ue8m0=0) bit-exact vs narrow & distinct from ue8m0=1")

    # 5. Grouped quant allocating ops zero out_sf padding/unoccupied rows (no 0xFF NaN leaks!)
    # Poison caching allocator first!
    poison = torch.full((8 * 1024 * 1024,), -1, dtype=torch.int32, device="cuda")
    del poison
    G, m_cap, topk = 8, 64, 2
    x_m = torch.randn((4, 256), dtype=torch.bfloat16, device="cuda", generator=g)
    slot_of_flat = torch.tensor([0, 64, 1, 65, -1, -1, -1, -1], dtype=torch.int32, device="cuda")
    _, sf_gg = compat.quantize_1x32_grouped_gather_fp8(x_m, slot_of_flat, topk, G, m_cap)
    gu_m = torch.randn((G, m_cap, 512), dtype=torch.bfloat16, device="cuda", generator=g)
    _, sf_sg = compat.silu_chunk_mul_quantize_1x32_grouped_fp8(gu_m, slot_of_flat)
    torch.cuda.synchronize()
    # Experts 2..7 are completely unoccupied -> MUST be strictly 0!
    assert (sf_gg[2:] == 0).all().item(), f"dirty unoccupied sf_gg: {(sf_gg[2:] != 0).sum().item()}"
    assert (sf_sg[2:] == 0).all().item(), f"dirty unoccupied sf_sg: {(sf_sg[2:] != 0).sum().item()}"
    print("  [PASS] grouped quant allocating ops zero unoccupied/padded out_sf (0 dirty words)")


if __name__ == "__main__":
    if sys.argv[1] == "dense":
        run_dense_extras()
    else:
        run_v2_quant_extras()
