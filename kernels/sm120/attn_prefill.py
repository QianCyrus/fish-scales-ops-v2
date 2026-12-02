"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 contiguous prefill FlashAttention kernels (Round 2).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
Supports head_dim D in {32, 64, 128, 256}, native GQA, causal and non-causal masks:
  - D=32  : Br=64, Bc=128, stages=3, 24 KiB smem (3 CTAs/SM)
  - D=64  : Br=64, Bc=64,  stages=3, 24 KiB smem (4 CTAs/SM)
  - D=128 : Br=64, Bc=64,  stages=3, 48 KiB smem (2 CTAs/SM)
  - D=256 : Br=64, Bc=32,  stages=2, 48 KiB smem (2 CTAs/SM, 1 barrier/tile!)

Round-2 SM120 optimizations (100% lossless):
  - Row-major rmem fragment layouts (stride=(4, 1))
  - Outer-kb QK MMA ordering (eliminates accumulator RAW hazards & maximizes A-frag reuse)
  - Hoisted K/V/Ks/Vs global pointers + 32-bit SMEM stage ring rotation + vectorized ld.global.nc scales
  - True warp-uniform branch skip on pv_acc rescale (prevents ptxas if-conversion of 64/128 FMULs)
  - 2-phase interleaved Softmax(kb=1) + PV(kb=0) overlapping MUFU.EX2 with QMMA on Bc=64
  - 2-stage 1-barrier/tile pipeline for D=256 doubling occupancy from 1 -> 2 CTAs/SM
  - LPT (longest-first) causal tile order + GQA-grouped L2 non-causal order + cluster=[1,1,1]

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import ldmatrix_x4, ldg32_nc
from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32x2_to_bf16x2,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    byte_perm,
    div_rn_f32,
    fma_rn_f32x2,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_wait_fence,
)

_BR = 64
_NUM_WARPS = 4
_THREADS = _NUM_WARPS * 32
_P_SCALE_F32 = 256.0
_P_EXP_BIAS_F32 = 8.0
_P_SCALE_UE8M0 = 119  # 2^(119 - 127) = 2^-8 = 1/256


@dsl_user_op
def _cp_async_cg_16_u32(smem_addr: cutlass.Uint32, gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    """Issue 16-byte global -> shared async copy bypassing L1 (.cg) using precomputed Uint32/Uint64 addresses."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_nc_u8(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    """Non-coherent cached 8-bit global load zero-extended to uint32."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u16 t;\n"
        "  ld.global.nc.u8 t, [$1];\n"
        "  cvt.u32.u16 $0, t;\n"
        "}",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ldg_nc_u16(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    """Non-coherent cached 16-bit global load zero-extended to uint32."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u16 t;\n"
        "  ld.global.nc.u16 t, [$1];\n"
        "  cvt.u32.u16 $0, t;\n"
        "}",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _no_ifcvt_fence(*, loc=None, ip=None):
    """Non-predicable CTA fence preventing ptxas from if-converting warp-uniform skip branches.

    Executed ONLY on the cold taken path (~0-10% of tiles); completely skipped by BRA/BRA.U on the hot path.
    """
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.cta;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _swizzle_off(r: cutlass.Int32, c: cutlass.Int32, cols: cutlass.Constexpr[int]) -> cutlass.Int32:
    """Bank-conflict-free exact-bijection byte offset for [R, cols] FP8 slabs."""
    if cutlass.const_expr(cols == 32):
        return ((r << cutlass.Int32(5)) + c) ^ (((r >> cutlass.Int32(2)) & cutlass.Int32(1)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 64):
        return ((r << cutlass.Int32(6)) + c) ^ (((r >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 128):
        return ((r << cutlass.Int32(7)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))
    return ((r << cutlass.Int32(8)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))


@dsl_user_op
def _shfl_idx_u32_sync(val: cutlass.Uint32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Warp-ordered indexed shuffle (has_side_effects=True prevents hoisting into softmax)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ex2_approx_f32_ord(x: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Ordered ex2.approx.ftz.f32 (prevents scheduler from keeping 64+ live MUFU outputs on Bc=128)."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _fp8x4_from_floats_ord(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Ordered pack of 4 fp32 -> 4 e4m3fn bytes (retires ex2 temps promptly on Bc=128)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
        "  mov.b32 $0, {lo, hi};\n"
        "}",
        "=r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _warp_any_ne_one_pair(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
    """Return uniform 1 if any lane in the warp has a != 1.0f or b != 1.0f, else 0."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred pa, pb, pab, p_any;\n"
        "  setp.neu.f32 pa, $1, 0f3F800000;\n"
        "  setp.neu.f32 pb, $2, 0f3F800000;\n"
        "  or.pred pab, pa, pb;\n"
        "  vote.sync.any.pred p_any, pab, 0xffffffff;\n"
        "  selp.s32 $0, 1, 0, p_any;\n"
        "}",
        "=r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _pack_p_reg_to_a(
    u01_lo: cutlass.Uint32,
    u01_hi: cutlass.Uint32,
    u23_lo: cutlass.Uint32,
    u23_hi: cutlass.Uint32,
    lane: cutlass.Int32,
):
    """Zero-SMEM register-direct P -> PV MMA A-fragment via shfl.sync.idx + prmt.b32."""
    tid_g = lane & cutlass.Int32(3)
    p_s0 = (lane & cutlass.Int32(28)) + ((tid_g & cutlass.Int32(1)) << cutlass.Int32(1))
    p_s1 = p_s0 + cutlass.Int32(1)
    p_sel = cutlass.Uint32(0x5410) + cutlass.Uint32((tid_g >> cutlass.Int32(1)) * cutlass.Int32(0x2222))
    a0 = byte_perm(_shfl_idx_u32_sync(u01_lo, p_s0), _shfl_idx_u32_sync(u01_lo, p_s1), p_sel)
    a1 = byte_perm(_shfl_idx_u32_sync(u01_hi, p_s0), _shfl_idx_u32_sync(u01_hi, p_s1), p_sel)
    a2 = byte_perm(_shfl_idx_u32_sync(u23_lo, p_s0), _shfl_idx_u32_sync(u23_lo, p_s1), p_sel)
    a3 = byte_perm(_shfl_idx_u32_sync(u23_hi, p_s0), _shfl_idx_u32_sync(u23_hi, p_s1), p_sel)
    return a0, a1, a2, a3


@cute.jit
def _issue_kv_stage_ptrs(
    k_dst0: cutlass.Uint32,
    v_dst0: cutlass.Uint32,
    k_src0: cutlass.Uint64,
    v_src0: cutlass.Uint64,
    k_src_step: cutlass.Uint64,
    v_src_step: cutlass.Uint64,
    head_dim: cutlass.Constexpr[int],
    bc: cutlass.Constexpr[int],
):
    """Hoisted-pointer 16B cp.async.cg K+V tile load (zero IMAD/LEA per tile)."""
    k_chunks_per_row = head_dim // 16
    k_s_step = _THREADS // k_chunks_per_row
    k_iters = bc // k_s_step
    v_chunks_per_row = bc // 16
    v_d_step = _THREADS // v_chunks_per_row
    v_iters = head_dim // v_d_step

    k_dst = k_dst0
    k_src = k_src0
    for _ in cutlass.range_constexpr(k_iters):
        _cp_async_cg_16_u32(k_dst, k_src)
        k_dst = k_dst + cutlass.Uint32(2048)
        k_src = k_src + k_src_step

    v_dst = v_dst0
    v_src = v_src0
    for _ in cutlass.range_constexpr(v_iters):
        _cp_async_cg_16_u32(v_dst, v_src)
        v_dst = v_dst + cutlass.Uint32(2048)
        v_src = v_src + v_src_step


@cute.kernel
def _mxfp8_attn_fwd_kernel(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
    bc: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    pdl_wait_fence()

    n_kblk = head_dim // 32
    n_v_kblk = bc // 32
    n_qk_tiles = bc // 8
    n_qk_pairs = n_qk_tiles // 2
    n_pv_tiles = head_dim // 8
    n_pv_pairs = n_pv_tiles // 2
    n_scale_words = (n_kblk + 3) // 4
    stage_k_bytes = bc * head_dim
    stage_v_bytes = head_dim * bc
    use_smem_q = head_dim == 256

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    # Zero-SMEM P:
    # D=32/64: stages=3 -> 24 KiB; D=128: stages=3 -> 48 KiB (2 CTAs/SM);
    # D=256: stages=2 + 16 KiB s_Q -> 48 KiB (2 CTAs/SM!).
    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((stages * stage_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((stages * stage_v_bytes,)), byte_alignment=1024)
    s_Q = s_K
    if cutlass.const_expr(use_smem_q):
        s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_BR * head_dim,)), byte_alignment=1024)

    s_K_base = cutlass.Uint32(s_K.iterator.toint())
    s_V_base = cutlass.Uint32(s_V.iterator.toint())
    s_Q_base = cutlass.Uint32(s_Q.iterator.toint())
    v_k_delta = s_V_base - s_K_base

    # Loop-invariant ldmatrix.x4 coordinates
    b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c32 = (lane & cutlass.Int32(8)) << cutlass.Int32(1)
    k_base0 = _swizzle_off(b_r16, b_c32, head_dim)
    v_base0 = _swizzle_off(b_r16, b_c32, bc)

    # Loop-invariant cp.async thread coordinates & SMEM offsets
    k_chunks_per_row = head_dim // 16
    k_s_step = _THREADS // k_chunks_per_row
    v_chunks_per_row = bc // 16
    v_d_step = _THREADS // v_chunks_per_row
    k_s0 = tidx // cutlass.Int32(k_chunks_per_row)
    k_d0 = (tidx & cutlass.Int32(k_chunks_per_row - 1)) << cutlass.Int32(4)
    k_dst_rel = cutlass.Uint32(_swizzle_off(k_s0, k_d0, head_dim))
    v_d0 = tidx // cutlass.Int32(v_chunks_per_row)
    v_s0 = (tidx & cutlass.Int32(v_chunks_per_row - 1)) << cutlass.Int32(4)
    v_dst_rel = cutlass.Uint32(_swizzle_off(v_d0, v_s0, bc))

    q_tiles_per_head = seq_q >> cutlass.Int32(6)
    wu_per_batch = num_q_heads * q_tiles_per_head
    bh_count = batch * num_q_heads
    gqa_group = num_q_heads // num_kv_heads
    wu_per_kv = q_tiles_per_head * gqa_group
    kv_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
    H_kv_times_S = cutlass.Int64(num_kv_heads) * cutlass.Int64(seq_k)
    n_kv_tiles_full = seq_k // cutlass.Int32(bc)
    ks_tile_stride = cutlass.Uint32(num_kv_heads * cutlass.Int32(n_kblk))
    vs_tile_stride = cutlass.Uint32(num_kv_heads * cutlass.Int32(n_v_kblk))
    k_src_step = cutlass.Uint64(cutlass.Int64(k_s_step) * kv_row_stride)
    v_src_step = cutlass.Uint64(cutlass.Int64(v_d_step) * H_kv_times_S)
    k_tile_byte_step = cutlass.Uint32(cutlass.Int32(bc) * num_kv_heads * cutlass.Int32(head_dim))
    v_tile_byte_step = cutlass.Uint64(bc)

    K_gmem_base = cutlass.Uint64(K_u8.iterator.toint())
    V_gmem_base = cutlass.Uint64(V_u8.iterator.toint())
    Ks_gmem_base = cutlass.Uint64(Ks_u8.iterator.toint())
    Vs_gmem_base = cutlass.Uint64(Vs_u8.iterator.toint())
    Q_gmem_base = cutlass.Uint64(Q_u32.iterator.toint())

    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    p_sf_u32 = cutlass.Uint32(_P_SCALE_UE8M0)

    # Row-major rmem layouts (stride=(4, 1)): contiguous 4-word MMA fragments
    qfrag_k = 1 if use_smem_q else n_kblk
    qfrag = cute.make_rmem_tensor(cute.make_layout((qfrag_k, 4), stride=(4, 1)), cutlass.Uint32)
    qs_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    ks_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    s_frag = cute.make_rmem_tensor(cute.make_layout((n_qk_tiles, 4), stride=(4, 1)), cutlass.Float32)
    pv_acc = cute.make_rmem_tensor(cute.make_layout((n_pv_tiles, 4), stride=(4, 1)), cutlass.Float32)
    p_u32_k = n_v_kblk if bc == 128 else 1
    p_u32 = cute.make_rmem_tensor(cute.make_layout((p_u32_k, 4), stride=(4, 1)), cutlass.Uint32)

    wu = bidx
    while wu < total_work:
        b = cutlass.Int32(0)
        h = cutlass.Int32(0)
        q_tile = cutlass.Int32(0)
        if prefill_tile_order != cutlass.Int32(0):
            b = wu // wu_per_batch
            rem = wu - b * wu_per_batch
            qt_raw = rem // num_q_heads
            h = rem - qt_raw * num_q_heads
            if causal != cutlass.Int32(0):
                q_tile = (q_tiles_per_head - cutlass.Int32(1)) - qt_raw
            else:
                q_tile = qt_raw
        else:
            if causal != cutlass.Int32(0):
                # LPT (longest causal q_tile first) with GQA-adjacent h for L2 KV sharing
                qt_rev = wu // bh_count
                bh = wu - qt_rev * bh_count
                b = bh // num_q_heads
                h = bh - b * num_q_heads
                q_tile = (q_tiles_per_head - cutlass.Int32(1)) - qt_rev
            else:
                # GQA-grouped order (b, h_kv, q_tile, h_in_group): all gqa_group Q-heads hit same K/V in L2
                b = wu // wu_per_batch
                rem = wu - b * wu_per_batch
                h_kv_ord = rem // wu_per_kv
                rem2 = rem - h_kv_ord * wu_per_kv
                q_tile = rem2 // gqa_group
                g_ord = rem2 - q_tile * gqa_group
                h = h_kv_ord * gqa_group + g_ord

        h_kv = h // gqa_group
        q_cta_min = q_tile << cutlass.Int32(6)
        q_row_base = q_cta_min + (warp << cutlass.Int32(4))

        # Load Q (register-resident for D<=128, swizzled smem for D=256)
        if cutlass.const_expr(use_smem_q):
            q_byte_stride = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim)
            Q_cta_addr = Q_gmem_base + cutlass.Uint64(
                (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_cta_min)) * q_byte_stride
                + cutlass.Int64(h * cutlass.Int32(head_dim))
            )
            q_ops = (_BR * head_dim) // 16
            q_chunks = head_dim // 16
            q_r_step = _THREADS // q_chunks  # 8 rows/iter
            q_iters = q_ops // _THREADS
            qr0 = tidx // cutlass.Int32(q_chunks)
            qc0 = (tidx & cutlass.Int32(q_chunks - 1)) << cutlass.Int32(4)
            q_dst_p = s_Q_base + cutlass.Uint32(_swizzle_off(qr0, qc0, head_dim))
            q_src_p = Q_cta_addr + cutlass.Uint64(cutlass.Int64(qr0) * q_byte_stride + cutlass.Int64(qc0))
            q_src_step = cutlass.Uint64(cutlass.Int64(q_r_step) * q_byte_stride)
            for _ in cutlass.range_constexpr(q_iters):
                _cp_async_cg_16_u32(q_dst_p, q_src_p)
                q_dst_p = q_dst_p + cutlass.Uint32(2048)
                q_src_p = q_src_p + q_src_step
        else:
            q_row_stride_u32 = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 4)
            Q_base_u32 = (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_row_base)) * q_row_stride_u32 + cutlass.Int64(h * cutlass.Int32(head_dim // 4))
            q_r0_off = Q_base_u32 + cutlass.Int64(row) * q_row_stride_u32
            q_r8_off = Q_base_u32 + cutlass.Int64(row + cutlass.Int32(8)) * q_row_stride_u32
            for kb in cutlass.range_constexpr(n_kblk):
                k4_lo = cutlass.Int64(kb * 8) + cutlass.Int64(tid_g)
                k4_hi = k4_lo + cutlass.Int64(4)
                qfrag[kb, 0] = Q_u32[q_r0_off + k4_lo]
                qfrag[kb, 1] = Q_u32[q_r8_off + k4_lo]
                qfrag[kb, 2] = Q_u32[q_r0_off + k4_hi]
                qfrag[kb, 3] = Q_u32[q_r8_off + k4_hi]

        # Vectorized Q UE8M0 scale load
        Qs_addr = cutlass.Uint64(Qs_u8.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(seq_q >> cutlass.Int32(4)) + cutlass.Int64((q_tile << cutlass.Int32(2)) + warp))
            * cutlass.Int64(num_q_heads * cutlass.Int32(n_kblk))
            + cutlass.Int64(h * cutlass.Int32(n_kblk))
        )
        if cutlass.const_expr(head_dim == 32):
            qs_w[0] = _ldg_nc_u8(Qs_addr)
        elif cutlass.const_expr(head_dim == 64):
            qs_w[0] = _ldg_nc_u16(Qs_addr)
        elif cutlass.const_expr(head_dim == 128):
            qs_w[0] = ldg32_nc(Qs_addr)
        else:
            qs_w[0] = ldg32_nc(Qs_addr)
            qs_w[1] = ldg32_nc(Qs_addr + cutlass.Uint64(4))

        # Hoisted per-work-unit K, V, Ks, Vs global pointers (tile 0)
        k_src_pf = K_gmem_base + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(seq_k) * kv_row_stride
            + cutlass.Int64(h_kv * cutlass.Int32(head_dim))
            + cutlass.Int64(k_s0) * kv_row_stride
            + cutlass.Int64(k_d0)
        )
        v_src_pf = V_gmem_base + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(head_dim) * H_kv_times_S
            + cutlass.Int64(h_kv) * cutlass.Int64(seq_k)
            + cutlass.Int64(v_d0) * H_kv_times_S
            + cutlass.Int64(v_s0)
        )
        ks_ptr = Ks_gmem_base + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(n_kv_tiles_full) * cutlass.Int64(num_kv_heads * cutlass.Int32(n_kblk))
            + cutlass.Int64(h_kv * cutlass.Int32(n_kblk))
        )
        vs_ptr = Vs_gmem_base + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(n_kv_tiles_full) * cutlass.Int64(num_kv_heads * cutlass.Int32(n_v_kblk))
            + cutlass.Int64(h_kv * cutlass.Int32(n_v_kblk))
        )

        m_lo = neg_inf
        m_hi = neg_inf
        l_lo = cutlass.Float32(0.0)
        l_hi = cutlass.Float32(0.0)
        for nt in cutlass.range_constexpr(n_pv_tiles):
            pv_acc[nt, 0] = cutlass.Float32(0.0)
            pv_acc[nt, 1] = cutlass.Float32(0.0)
            pv_acc[nt, 2] = cutlass.Float32(0.0)
            pv_acc[nt, 3] = cutlass.Float32(0.0)

        n_kv_tiles = n_kv_tiles_full
        if causal != cutlass.Int32(0):
            q_row_max_cta = q_cta_min + cutlass.Int32(_BR - 1)
            n_eff = (q_row_max_cta // cutlass.Int32(bc)) + cutlass.Int32(1)
            if n_eff < n_kv_tiles:
                n_kv_tiles = n_eff

        # 32-bit SMEM stage base addresses (ring-rotated; s_V stage = s_K stage + v_k_delta saves 3 regs)
        k_st_cur = s_K_base
        k_st_nxt = s_K_base + cutlass.Uint32(stage_k_bytes)
        k_st_pf = s_K_base + cutlass.Uint32(2 * stage_k_bytes)

        if cutlass.const_expr(stages == 2):
            # D=256 2-stage prologue: fuse s_Q + tile 0 + tile-0 Ks prefetch into 1 single wait+barrier!
            if n_kv_tiles > cutlass.Int32(0):
                _issue_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_src_pf, v_src_pf, k_src_step, v_src_step,
                    head_dim, bc,
                )
                k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                v_src_pf = v_src_pf + v_tile_byte_step
                ks_w[0] = ldg32_nc(ks_ptr)
                ks_w[1] = ldg32_nc(ks_ptr + cutlass.Uint64(4))
                ks_ptr = ks_ptr + cutlass.Uint64(ks_tile_stride)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
        else:
            if cutlass.const_expr(use_smem_q):
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
            if n_kv_tiles > cutlass.Int32(0):
                _issue_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_src_pf, v_src_pf, k_src_step, v_src_step,
                    head_dim, bc,
                )
                k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                v_src_pf = v_src_pf + v_tile_byte_step
                cute.arch.cp_async_commit_group()
                if cutlass.Int32(1) < n_kv_tiles:
                    _issue_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_src_pf, v_src_pf, k_src_step, v_src_step,
                        head_dim, bc,
                    )
                    k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                    v_src_pf = v_src_pf + v_tile_byte_step
                cute.arch.cp_async_commit_group()
                # Software-pipeline tile-0 Ks load behind prologue wait+barrier (0 L2 stall on QK!)
                if cutlass.const_expr(head_dim == 32):
                    ks_w[0] = _ldg_nc_u8(ks_ptr)
                elif cutlass.const_expr(head_dim == 64):
                    ks_w[0] = _ldg_nc_u16(ks_ptr)
                else:
                    ks_w[0] = ldg32_nc(ks_ptr)
                ks_ptr = ks_ptr + cutlass.Uint64(ks_tile_stride)
                cute.arch.cp_async_wait_group(1)
                cute.arch.barrier()

        q_ldm_base0 = cutlass.Uint32(0)
        if cutlass.const_expr(use_smem_q):
            q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
            q_ldm_base0 = cutlass.Uint32(_swizzle_off(q_ldm_row, lane & cutlass.Int32(16), head_dim))

        kv_tile = cutlass.Int32(0)
        while kv_tile < n_kv_tiles:
            if cutlass.const_expr(stages == 2):
                # 2-stage: s_curr is ready, s_next is free -> prefetch kv_tile + 1 into s_next
                if kv_tile + cutlass.Int32(1) < n_kv_tiles:
                    _issue_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_src_pf, v_src_pf, k_src_step, v_src_step,
                        head_dim, bc,
                    )
                    k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                    v_src_pf = v_src_pf + v_tile_byte_step
                cute.arch.cp_async_commit_group()
            else:
                # 3-stage: prefetch kv_tile + 2 into free stage s_pf
                if kv_tile + cutlass.Int32(2) < n_kv_tiles:
                    _issue_kv_stage_ptrs(
                        k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                        k_src_pf, v_src_pf, k_src_step, v_src_step,
                        head_dim, bc,
                    )
                    k_src_pf = k_src_pf + cutlass.Uint64(k_tile_byte_step)
                    v_src_pf = v_src_pf + v_tile_byte_step
                cute.arch.cp_async_commit_group()

            # QK with OUTER-kb, INNER-np ordering (zero accumulator RAW stalls, max A-operand reuse)
            if cutlass.const_expr(use_smem_q):
                for kb in cutlass.range_constexpr(n_kblk):
                    q_off_kb = s_Q_base + (q_ldm_base0 ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 128)
                    qa0, qa1, qa2, qa3 = ldmatrix_x4(q_off_kb)
                    k_off_kb = k_st_cur + cutlass.Uint32((k_base0 ^ cutlass.Int32((kb & 3) << 5)) + (kb >> 2) * 128)
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 16 * head_dim))
                        nt0 = np * 2
                        nt1 = nt0 + 1
                        if cutlass.const_expr(kb == 0):
                            z0 = cutlass.Float32(0.0)
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_w[0], ks_w[0],
                                0, 0,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_w[0], ks_w[0],
                                0, 0,
                            )
                        else:
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_w[kb // 4], ks_w[kb // 4],
                                kb & 3, kb & 3,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_w[kb // 4], ks_w[kb // 4],
                                kb & 3, kb & 3,
                            )
            else:
                for kb in cutlass.range_constexpr(n_kblk):
                    k_off_kb = k_st_cur + cutlass.Uint32(k_base0 ^ cutlass.Int32((kb & 3) << 5))
                    qa0 = qfrag[kb, 0]
                    qa1 = qfrag[kb, 1]
                    qa2 = qfrag[kb, 2]
                    qa3 = qfrag[kb, 3]
                    qsw = qs_w[kb // 4]
                    ksw = ks_w[kb // 4]
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 16 * head_dim))
                        nt0 = np * 2
                        nt1 = nt0 + 1
                        if cutlass.const_expr(kb == 0):
                            z0 = cutlass.Float32(0.0)
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qsw, ksw,
                                0, 0,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qsw, ksw,
                                0, 0,
                            )
                        else:
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qsw, ksw,
                                kb & 3, kb & 3,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qsw, ksw,
                                kb & 3, kb & 3,
                            )

            # Software-pipeline NEXT tile's Ks load right after QK (~700+ cycles latency hiding!)
            if kv_tile + cutlass.Int32(1) < n_kv_tiles:
                if cutlass.const_expr(head_dim == 32):
                    ks_w[0] = _ldg_nc_u8(ks_ptr)
                elif cutlass.const_expr(head_dim == 64):
                    ks_w[0] = _ldg_nc_u16(ks_ptr)
                elif cutlass.const_expr(head_dim == 128):
                    ks_w[0] = ldg32_nc(ks_ptr)
                else:
                    ks_w[0] = ldg32_nc(ks_ptr)
                    ks_w[1] = ldg32_nc(ks_ptr + cutlass.Uint64(4))
                ks_ptr = ks_ptr + cutlass.Uint64(ks_tile_stride)

            # True CTA-uniform branch skip on causal mask (zero mask instructions on non-causal & interior tiles!)
            if causal != cutlass.Int32(0):
                kv_col_start = kv_tile * cutlass.Int32(bc)
                if kv_col_start + cutlass.Int32(bc) > (q_row_base & cutlass.Int32(-64)):
                    _no_ifcvt_fence()
                    q0 = q_row_base + row
                    q8 = q0 + cutlass.Int32(8)
                    kc_base = kv_col_start + (tid_g << cutlass.Int32(1))
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        kc0 = kc_base + cutlass.Int32(nt * 8)
                        kc1 = kc0 + cutlass.Int32(1)
                        if kc0 > q0:
                            s_frag[nt, 0] = neg_inf
                        if kc1 > q0:
                            s_frag[nt, 1] = neg_inf
                        if kc0 > q8:
                            s_frag[nt, 2] = neg_inf
                        if kc1 > q8:
                            s_frag[nt, 3] = neg_inf

            # Vectorized L1/L2-cached V scales (overlapped with softmax: ~200+ cycles before PV!)
            vs_word = cutlass.Uint32(0)
            if cutlass.const_expr(n_v_kblk == 1):
                vs_word = _ldg_nc_u8(vs_ptr)
            elif cutlass.const_expr(n_v_kblk == 2):
                vs_word = _ldg_nc_u16(vs_ptr)
            else:
                vs_word = ldg32_nc(vs_ptr)
            vs_ptr = vs_ptr + cutlass.Uint64(vs_tile_stride)

            # Online softmax max reduction + alpha + exponent-folded m_bias
            lmax_lo = neg_inf
            lmax_hi = neg_inf
            for nt in cutlass.range_constexpr(n_qk_tiles):
                lmax_lo = fmax_f32(lmax_lo, fmax_f32(s_frag[nt, 0], s_frag[nt, 1]))
                lmax_hi = fmax_f32(lmax_hi, fmax_f32(s_frag[nt, 2], s_frag[nt, 3]))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(2)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(2)))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(1)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(1)))

            new_max_lo = fmax_f32(m_lo, lmax_lo)
            new_max_hi = fmax_f32(m_hi, lmax_hi)

            alpha_lo = cutlass.Float32(1.0)
            if m_lo != neg_inf and new_max_lo > m_lo:
                alpha_lo = ex2_approx_f32((m_lo - new_max_lo) * softmax_scale_log2)
            alpha_hi = cutlass.Float32(1.0)
            if m_hi != neg_inf and new_max_hi > m_hi:
                alpha_hi = ex2_approx_f32((m_hi - new_max_hi) * softmax_scale_log2)

            m_bias_lo = cutlass.Float32(0.0)
            if new_max_lo != neg_inf:
                m_bias_lo = cutlass.Float32(_P_EXP_BIAS_F32) - new_max_lo * softmax_scale_log2
            m_bias_hi = cutlass.Float32(0.0)
            if new_max_hi != neg_inf:
                m_bias_hi = cutlass.Float32(_P_EXP_BIAS_F32) - new_max_hi * softmax_scale_log2

            m_lo = new_max_lo
            m_hi = new_max_hi

            # True warp-uniform branch skip of all pv_acc rescales when alpha == 1.0 (~90% of tiles)
            if _warp_any_ne_one_pair(alpha_lo, alpha_hi) != cutlass.Int32(0):
                _no_ifcvt_fence()
                l_lo = l_lo * alpha_lo
                l_hi = l_hi * alpha_hi
                for nt in cutlass.range_constexpr(n_pv_tiles):
                    pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                    pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

            v_st_cur_addr = k_st_cur + v_k_delta
            if cutlass.const_expr(bc == 64):
                # 2-phase interleaved Softmax + PV for D=64/128:
                # Phase 1: Softmax kb=0 (16 ex2) -> pack a0..a3 -> run PV kb=0 overlapped with Softmax kb=1 (16 ex2)!
                e00, e01 = fma_rn_f32x2(s_frag[0, 0], s_frag[0, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e02, e03 = fma_rn_f32x2(s_frag[0, 2], s_frag[0, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                p00 = ex2_approx_f32(e00)
                p01 = ex2_approx_f32(e01)
                p02 = ex2_approx_f32(e02)
                p03 = ex2_approx_f32(e03)

                e10, e11 = fma_rn_f32x2(s_frag[1, 0], s_frag[1, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e12, e13 = fma_rn_f32x2(s_frag[1, 2], s_frag[1, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                p10 = ex2_approx_f32(e10)
                p11 = ex2_approx_f32(e11)
                p12 = ex2_approx_f32(e12)
                p13 = ex2_approx_f32(e13)
                lsum_lo0, lsum_lo1 = add_rn_f32x2(p00, p01, p10, p11)
                lsum_hi0, lsum_hi1 = add_rn_f32x2(p02, p03, p12, p13)
                u01_lo = fp8x4_from_floats(p00, p01, p10, p11)
                u01_hi = fp8x4_from_floats(p02, p03, p12, p13)

                e20, e21 = fma_rn_f32x2(s_frag[2, 0], s_frag[2, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e22, e23 = fma_rn_f32x2(s_frag[2, 2], s_frag[2, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                p20 = ex2_approx_f32(e20)
                p21 = ex2_approx_f32(e21)
                p22 = ex2_approx_f32(e22)
                p23 = ex2_approx_f32(e23)
                lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p20, p21)
                lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p22, p23)

                e30, e31 = fma_rn_f32x2(s_frag[3, 0], s_frag[3, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e32, e33 = fma_rn_f32x2(s_frag[3, 2], s_frag[3, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                p30 = ex2_approx_f32(e30)
                p31 = ex2_approx_f32(e31)
                p32 = ex2_approx_f32(e32)
                p33 = ex2_approx_f32(e33)
                lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p30, p31)
                lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p32, p33)
                u23_lo = fp8x4_from_floats(p20, p21, p30, p31)
                u23_hi = fp8x4_from_floats(p22, p23, p32, p33)

                a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)

                u01_lo1 = cutlass.Uint32(0)
                u01_hi1 = cutlass.Uint32(0)
                u23_lo1 = cutlass.Uint32(0)
                u23_hi1 = cutlass.Uint32(0)

                v_kb0 = v_st_cur_addr + cutlass.Uint32(v_base0)
                for np in cutlass.range_constexpr(n_pv_pairs):
                    b00, b01, b10, b11 = ldmatrix_x4(v_kb0 + cutlass.Uint32(np * 16 * bc))
                    p_nt0 = np * 2
                    p_nt1 = p_nt0 + 1
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                        a0, a1, a2, a3,
                        b00, b01,
                        p_sf_u32, vs_word,
                        0, 0,
                    )
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                        a0, a1, a2, a3,
                        b10, b11,
                        p_sf_u32, vs_word,
                        0, 0,
                    )
                    if cutlass.const_expr(np == 0):
                        e40, e41 = fma_rn_f32x2(s_frag[4, 0], s_frag[4, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                        e42, e43 = fma_rn_f32x2(s_frag[4, 2], s_frag[4, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                        p40 = _ex2_approx_f32_ord(e40)
                        p41 = _ex2_approx_f32_ord(e41)
                        p42 = _ex2_approx_f32_ord(e42)
                        p43 = _ex2_approx_f32_ord(e43)
                        lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p40, p41)
                        lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p42, p43)
                        e50, e51 = fma_rn_f32x2(s_frag[5, 0], s_frag[5, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                        e52, e53 = fma_rn_f32x2(s_frag[5, 2], s_frag[5, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                        p50 = _ex2_approx_f32_ord(e50)
                        p51 = _ex2_approx_f32_ord(e51)
                        p52 = _ex2_approx_f32_ord(e52)
                        p53 = _ex2_approx_f32_ord(e53)
                        lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p50, p51)
                        lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p52, p53)
                        u01_lo1 = _fp8x4_from_floats_ord(p40, p41, p50, p51)
                        u01_hi1 = _fp8x4_from_floats_ord(p42, p43, p52, p53)
                    if cutlass.const_expr(np == 2):
                        e60, e61 = fma_rn_f32x2(s_frag[6, 0], s_frag[6, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                        e62, e63 = fma_rn_f32x2(s_frag[6, 2], s_frag[6, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                        p60 = _ex2_approx_f32_ord(e60)
                        p61 = _ex2_approx_f32_ord(e61)
                        p62 = _ex2_approx_f32_ord(e62)
                        p63 = _ex2_approx_f32_ord(e63)
                        lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p60, p61)
                        lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p62, p63)
                        e70, e71 = fma_rn_f32x2(s_frag[7, 0], s_frag[7, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                        e72, e73 = fma_rn_f32x2(s_frag[7, 2], s_frag[7, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                        p70 = _ex2_approx_f32_ord(e70)
                        p71 = _ex2_approx_f32_ord(e71)
                        p72 = _ex2_approx_f32_ord(e72)
                        p73 = _ex2_approx_f32_ord(e73)
                        lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p70, p71)
                        lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p72, p73)
                        u23_lo1 = _fp8x4_from_floats_ord(p60, p61, p70, p71)
                        u23_hi1 = _fp8x4_from_floats_ord(p62, p63, p72, p73)

                # Phase 2: PV kb=1 overlapped with lsum warp reduction (zero trailing ALU after last QMMA!)
                a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo1, u01_hi1, u23_lo1, u23_hi1, lane)
                lsum_lo = lsum_lo0 + lsum_lo1
                lsum_hi = lsum_hi0 + lsum_hi1
                v_kb1 = v_st_cur_addr + cutlass.Uint32(v_base0 ^ cutlass.Int32(32))
                for np in cutlass.range_constexpr(n_pv_pairs):
                    b00, b01, b10, b11 = ldmatrix_x4(v_kb1 + cutlass.Uint32(np * 16 * bc))
                    p_nt0 = np * 2
                    p_nt1 = p_nt0 + 1
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                        a0, a1, a2, a3,
                        b00, b01,
                        p_sf_u32, vs_word,
                        0, 1,
                    )
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                        a0, a1, a2, a3,
                        b10, b11,
                        p_sf_u32, vs_word,
                        0, 1,
                    )
                    if cutlass.const_expr(np == 0):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                    if cutlass.const_expr(np == 1):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                        l_lo = l_lo + lsum_lo
                        l_hi = l_hi + lsum_hi
            elif cutlass.const_expr(bc == 32):
                # D=256 (Bc=32, n_v_kblk=1): direct 4-tile softmax -> PV overlapped with lsum reduction
                e00, e01 = fma_rn_f32x2(s_frag[0, 0], s_frag[0, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e02, e03 = fma_rn_f32x2(s_frag[0, 2], s_frag[0, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                p00 = ex2_approx_f32(e00)
                p01 = ex2_approx_f32(e01)
                p02 = ex2_approx_f32(e02)
                p03 = ex2_approx_f32(e03)

                e10, e11 = fma_rn_f32x2(s_frag[1, 0], s_frag[1, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e12, e13 = fma_rn_f32x2(s_frag[1, 2], s_frag[1, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                p10 = ex2_approx_f32(e10)
                p11 = ex2_approx_f32(e11)
                p12 = ex2_approx_f32(e12)
                p13 = ex2_approx_f32(e13)
                lsum_lo0, lsum_lo1 = add_rn_f32x2(p00, p01, p10, p11)
                lsum_hi0, lsum_hi1 = add_rn_f32x2(p02, p03, p12, p13)
                u01_lo = fp8x4_from_floats(p00, p01, p10, p11)
                u01_hi = fp8x4_from_floats(p02, p03, p12, p13)

                e20, e21 = fma_rn_f32x2(s_frag[2, 0], s_frag[2, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e22, e23 = fma_rn_f32x2(s_frag[2, 2], s_frag[2, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                p20 = ex2_approx_f32(e20)
                p21 = ex2_approx_f32(e21)
                p22 = ex2_approx_f32(e22)
                p23 = ex2_approx_f32(e23)
                lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p20, p21)
                lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p22, p23)

                e30, e31 = fma_rn_f32x2(s_frag[3, 0], s_frag[3, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e32, e33 = fma_rn_f32x2(s_frag[3, 2], s_frag[3, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                p30 = ex2_approx_f32(e30)
                p31 = ex2_approx_f32(e31)
                p32 = ex2_approx_f32(e32)
                p33 = ex2_approx_f32(e33)
                lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p30, p31)
                lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p32, p33)
                u23_lo = fp8x4_from_floats(p20, p21, p30, p31)
                u23_hi = fp8x4_from_floats(p22, p23, p32, p33)

                a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)
                lsum_lo = lsum_lo0 + lsum_lo1
                lsum_hi = lsum_hi0 + lsum_hi1
                v_kb0 = v_st_cur_addr + cutlass.Uint32(v_base0)
                for np in cutlass.range_constexpr(n_pv_pairs):
                    b00, b01, b10, b11 = ldmatrix_x4(v_kb0 + cutlass.Uint32(np * 16 * bc))
                    p_nt0 = np * 2
                    p_nt1 = p_nt0 + 1
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                        a0, a1, a2, a3,
                        b00, b01,
                        p_sf_u32, vs_word,
                        0, 0,
                    )
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                        a0, a1, a2, a3,
                        b10, b11,
                        p_sf_u32, vs_word,
                        0, 0,
                    )
                    if cutlass.const_expr(np == 0):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                    if cutlass.const_expr(np == 1):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                        l_lo = l_lo + lsum_lo
                        l_hi = l_hi + lsum_hi
            else:
                # D=32 (Bc=128, n_v_kblk=4): ordered ex2 + fp8x4 keeps register count <= 168
                lsum_lo0 = cutlass.Float32(0.0)
                lsum_lo1 = cutlass.Float32(0.0)
                lsum_hi0 = cutlass.Float32(0.0)
                lsum_hi1 = cutlass.Float32(0.0)
                for kb in cutlass.range_constexpr(n_v_kblk):
                    nt0 = kb * 4
                    nt1 = nt0 + 1
                    nt2 = nt0 + 2
                    nt3 = nt0 + 3

                    e00, e01 = fma_rn_f32x2(s_frag[nt0, 0], s_frag[nt0, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                    e02, e03 = fma_rn_f32x2(s_frag[nt0, 2], s_frag[nt0, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                    e10, e11 = fma_rn_f32x2(s_frag[nt1, 0], s_frag[nt1, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                    e12, e13 = fma_rn_f32x2(s_frag[nt1, 2], s_frag[nt1, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                    p00 = _ex2_approx_f32_ord(e00)
                    p01 = _ex2_approx_f32_ord(e01)
                    p02 = _ex2_approx_f32_ord(e02)
                    p03 = _ex2_approx_f32_ord(e03)
                    p10 = _ex2_approx_f32_ord(e10)
                    p11 = _ex2_approx_f32_ord(e11)
                    p12 = _ex2_approx_f32_ord(e12)
                    p13 = _ex2_approx_f32_ord(e13)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p00, p01)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p02, p03)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p10, p11)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p12, p13)
                    p_u32[kb, 0] = _fp8x4_from_floats_ord(p00, p01, p10, p11)
                    p_u32[kb, 1] = _fp8x4_from_floats_ord(p02, p03, p12, p13)

                    e20, e21 = fma_rn_f32x2(s_frag[nt2, 0], s_frag[nt2, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                    e22, e23 = fma_rn_f32x2(s_frag[nt2, 2], s_frag[nt2, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                    e30, e31 = fma_rn_f32x2(s_frag[nt3, 0], s_frag[nt3, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                    e32, e33 = fma_rn_f32x2(s_frag[nt3, 2], s_frag[nt3, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                    p20 = _ex2_approx_f32_ord(e20)
                    p21 = _ex2_approx_f32_ord(e21)
                    p22 = _ex2_approx_f32_ord(e22)
                    p23 = _ex2_approx_f32_ord(e23)
                    p30 = _ex2_approx_f32_ord(e30)
                    p31 = _ex2_approx_f32_ord(e31)
                    p32 = _ex2_approx_f32_ord(e32)
                    p33 = _ex2_approx_f32_ord(e33)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p20, p21)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p22, p23)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p30, p31)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p32, p33)
                    p_u32[kb, 2] = _fp8x4_from_floats_ord(p20, p21, p30, p31)
                    p_u32[kb, 3] = _fp8x4_from_floats_ord(p22, p23, p32, p33)

                for kb in cutlass.range_constexpr(n_v_kblk):
                    a0, a1, a2, a3 = _pack_p_reg_to_a(
                        p_u32[kb, 0], p_u32[kb, 1], p_u32[kb, 2], p_u32[kb, 3],
                        lane,
                    )
                    v_kb_base = v_st_cur_addr + cutlass.Uint32(v_base0 ^ cutlass.Int32(kb << 5))
                    for np in cutlass.range_constexpr(n_pv_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(v_kb_base + cutlass.Uint32(np * 16 * bc))
                        p_nt0 = np * 2
                        p_nt1 = p_nt0 + 1
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                            pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                            a0, a1, a2, a3,
                            b00, b01,
                            p_sf_u32, vs_word,
                            0, kb & 3,
                        )
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                            pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                            a0, a1, a2, a3,
                            b10, b11,
                            p_sf_u32, vs_word,
                            0, kb & 3,
                        )

                lsum_lo = lsum_lo0 + lsum_lo1
                lsum_hi = lsum_hi0 + lsum_hi1
                lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                l_lo = l_lo + lsum_lo
                l_hi = l_hi + lsum_hi

            # Single CTA barrier per KV tile: completes next stage AND releases curr stage
            if cutlass.const_expr(stages == 2):
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                k_tmp = k_st_cur
                k_st_cur = k_st_nxt
                k_st_nxt = k_tmp
            else:
                cute.arch.cp_async_wait_group(1)
                cute.arch.barrier()
                k_tmp = k_st_cur
                k_st_cur = k_st_nxt
                k_st_nxt = k_st_pf
                k_st_pf = k_tmp

            kv_tile = kv_tile + cutlass.Int32(1)

        if cutlass.const_expr(stages == 3):
            if n_kv_tiles > cutlass.Int32(0):
                cute.arch.cp_async_wait_group(0)

        # Epilogue: l_lo/l_hi hold 256*l while pv_acc already applied p_sf=2^-8 -> inv_l = 256 / l256
        inv_l_lo = cutlass.Float32(0.0)
        if l_lo > cutlass.Float32(0.0):
            inv_l_lo = div_rn_f32(cutlass.Float32(_P_SCALE_F32), l_lo)
        inv_l_hi = cutlass.Float32(0.0)
        if l_hi > cutlass.Float32(0.0):
            inv_l_hi = div_rn_f32(cutlass.Float32(_P_SCALE_F32), l_hi)

        o_row_stride_u32 = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 2)
        O_base_u32 = (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_row_base)) * o_row_stride_u32 + cutlass.Int64(h * cutlass.Int32(head_dim // 2))
        o_r0_off = O_base_u32 + cutlass.Int64(row) * o_row_stride_u32
        o_r8_off = O_base_u32 + cutlass.Int64(row + cutlass.Int32(8)) * o_row_stride_u32
        for nt in cutlass.range_constexpr(n_pv_tiles):
            n_u32 = cutlass.Int64(nt * 4) + cutlass.Int64(tid_g)
            o0, o1 = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], inv_l_lo, inv_l_lo)
            o2, o3 = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], inv_l_hi, inv_l_hi)
            O_u32[o_r0_off + n_u32] = f32x2_to_bf16x2(o0, o1)
            O_u32[o_r8_off + n_u32] = f32x2_to_bf16x2(o2, o3)

        wu = wu + gdim
        if wu < total_work:
            cute.arch.barrier()

    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def mxfp8_attn_fwd_d32_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    grid_x: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_attn_fwd_kernel(
        Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
        batch, num_q_heads, num_kv_heads, seq_q, seq_k,
        softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
        32, 128, 3,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=3,
        preferred_smem_carveout=100,
    )


@cute.jit
def mxfp8_attn_fwd_d64_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    grid_x: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_attn_fwd_kernel(
        Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
        batch, num_q_heads, num_kv_heads, seq_q, seq_k,
        softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
        64, 64, 3,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=4,
        preferred_smem_carveout=100,
    )


@cute.jit
def mxfp8_attn_fwd_d128_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    grid_x: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_attn_fwd_kernel(
        Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
        batch, num_q_heads, num_kv_heads, seq_q, seq_k,
        softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
        128, 64, 3,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=3,
        preferred_smem_carveout=100,
    )


@cute.jit
def mxfp8_attn_fwd_d256_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
    V_u8: cute.Tensor,
    Vs_u8: cute.Tensor,
    O_u32: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    causal: cutlass.Int32,
    total_work: cutlass.Int32,
    grid_x: cutlass.Int32,
    prefill_tile_order: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_attn_fwd_kernel(
        Q_u32, Qs_u8, K_u8, Ks_u8, V_u8, Vs_u8, O_u32,
        batch, num_q_heads, num_kv_heads, seq_q, seq_k,
        softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
        256, 32, 2,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )
