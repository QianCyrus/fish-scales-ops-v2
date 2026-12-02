"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 contiguous prefill FlashAttention kernels (Phase 5).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
Supports head_dim D in {32, 64, 128, 256}, native GQA, causal and non-causal masks,
3-stage cp.async K/V software pipelining (1 CTA barrier/tile), bank-conflict-free
swizzled shared memory, zero-SMEM register-direct P fragments (shfl.idx + prmt),
exponent-folded softmax (m_bias = 8.0 - m * scale) with Blackwell dual-FP32 SIMD
(fma.rn.f32x2 / add.rn.f32x2 / mul.rn.f32x2) and alpha==1 rescale skip,
paired ldmatrix.x4 for K and V, SM120 block-scaled MXFP8 MMA (m16n8k32) for QK/PV,
and parameterized tile ordering + PDL from tuned/sm120a.json.

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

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
_STAGES = 3
_P_SCALE_F32 = 256.0
_P_EXP_BIAS_F32 = 8.0
_P_SCALE_UE8M0 = 119  # 2^(119 - 127) = 2^-8 = 1/256


@dsl_user_op
def _cp_async_cg_16(smem_ptr: cute.Pointer, gmem_ptr: cute.Pointer, *, loc=None, ip=None):
    """Issue 16-byte global -> shared async copy bypassing L1 (.cg)."""
    llvm.inline_asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            gmem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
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
def _ldmatrix_x4(smem_ptr: cute.Pointer, *, loc=None, ip=None):
    """Load 4 8x8 b16 matrices (16x32 FP8 A-operand or 2x 8x32 B-operands) from shared memory."""
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip))
    r1 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip))
    r2 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip))
    r3 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip))
    return r0, r1, r2, r3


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
def _issue_kv_stage(
    s_K: cute.Tensor,
    s_V: cute.Tensor,
    K_u8: cute.Tensor,
    V_u8: cute.Tensor,
    K_base_b: cutlass.Int64,
    V_base_bh: cutlass.Int64,
    kv_row_stride: cutlass.Int64,
    H_kv_times_S: cutlass.Int64,
    tidx: cutlass.Int32,
    stage: cutlass.Int32,
    kv_tile: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
    bc: cutlass.Constexpr[int],
):
    stage_k_bytes = bc * head_dim
    stage_v_bytes = head_dim * bc
    k_chunks_per_row = head_dim // 16
    k_s_step = _THREADS // k_chunks_per_row  # 64/32/16/8 -> always multiple of 8
    k_iters = bc // k_s_step
    v_chunks_per_row = bc // 16
    v_d_step = _THREADS // v_chunks_per_row  # 64/32/16 -> always multiple of 8
    v_iters = head_dim // v_d_step

    k_s0 = tidx // cutlass.Int32(k_chunks_per_row)
    k_d0 = (tidx & cutlass.Int32(k_chunks_per_row - 1)) << cutlass.Int32(4)
    k_dst = stage * cutlass.Int32(stage_k_bytes) + _swizzle_off(k_s0, k_d0, head_dim)
    k_src = K_base_b + cutlass.Int64(kv_tile * cutlass.Int32(bc) + k_s0) * kv_row_stride + cutlass.Int64(k_d0)
    k_src_step = cutlass.Int64(k_s_step) * kv_row_stride
    ki = cutlass.Int32(0)
    while ki < cutlass.Int32(k_iters):
        _cp_async_cg_16(s_K.iterator + k_dst, K_u8.iterator + k_src)
        k_dst = k_dst + cutlass.Int32(2048)
        k_src = k_src + k_src_step
        ki = ki + cutlass.Int32(1)

    v_d0 = tidx // cutlass.Int32(v_chunks_per_row)
    v_s0 = (tidx & cutlass.Int32(v_chunks_per_row - 1)) << cutlass.Int32(4)
    v_dst = stage * cutlass.Int32(stage_v_bytes) + _swizzle_off(v_d0, v_s0, bc)
    v_src = V_base_bh + cutlass.Int64(v_d0) * H_kv_times_S + cutlass.Int64(kv_tile * cutlass.Int32(bc) + v_s0)
    v_src_step = cutlass.Int64(v_d_step) * H_kv_times_S
    vi = cutlass.Int32(0)
    while vi < cutlass.Int32(v_iters):
        _cp_async_cg_16(s_V.iterator + v_dst, V_u8.iterator + v_src)
        v_dst = v_dst + cutlass.Int32(2048)
        v_src = v_src + v_src_step
        vi = vi + cutlass.Int32(1)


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

    # Zero-SMEM P: only 3-stage s_K + s_V (+ s_Q for D=256).
    # D=32/64: 24 KiB; D=128: exactly 48.0 KiB (2 CTAs/SM); D=256: 64.0 KiB (1 CTA/SM).
    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_STAGES * stage_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_STAGES * stage_v_bytes,)), byte_alignment=1024)
    s_Q = s_K
    if cutlass.const_expr(use_smem_q):
        s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_BR * head_dim,)), byte_alignment=1024)

    # Loop-invariant ldmatrix.x4 coordinates
    b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c32 = (lane & cutlass.Int32(8)) << cutlass.Int32(1)
    k_base0 = _swizzle_off(b_r16, b_c32, head_dim)
    v_base0 = _swizzle_off(b_r16, b_c32, bc)

    q_tiles_per_head = seq_q >> cutlass.Int32(6)
    wu_per_batch = num_q_heads * q_tiles_per_head
    gqa_group = num_q_heads // num_kv_heads
    kv_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
    H_kv_times_S = cutlass.Int64(num_kv_heads) * cutlass.Int64(seq_k)
    n_kv_tiles_full = seq_k // cutlass.Int32(bc)
    ks_tile_stride = cutlass.Int64(num_kv_heads * cutlass.Int32(n_kblk))
    vs_tile_stride = cutlass.Int64(num_kv_heads * cutlass.Int32(n_v_kblk))
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    p_sf_u32 = cutlass.Uint32(_P_SCALE_UE8M0)

    qfrag_k = 1 if use_smem_q else n_kblk
    qfrag = cute.make_rmem_tensor((qfrag_k, 4), cutlass.Uint32)
    qs_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    ks_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    s_frag = cute.make_rmem_tensor((n_qk_tiles, 4), cutlass.Float32)
    p_u32 = cute.make_rmem_tensor((n_v_kblk, 4), cutlass.Uint32)
    pv_acc = cute.make_rmem_tensor((n_pv_tiles, 4), cutlass.Float32)

    wu = bidx
    while wu < total_work:
        b = wu // wu_per_batch
        rem = wu - b * wu_per_batch
        h = cutlass.Int32(0)
        q_tile = cutlass.Int32(0)
        if prefill_tile_order != cutlass.Int32(0):
            q_tile = rem // num_q_heads
            h = rem - q_tile * num_q_heads
        else:
            h = rem // q_tiles_per_head
            q_tile = rem - h * q_tiles_per_head

        h_kv = h // gqa_group
        q_cta_min = q_tile << cutlass.Int32(6)
        q_row_base = q_cta_min + (warp << cutlass.Int32(4))

        # Load Q (register-resident for D<=128, swizzled smem for D=256)
        if cutlass.const_expr(use_smem_q):
            q_byte_stride = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim)
            Q_cta_byte = (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_cta_min)) * q_byte_stride + cutlass.Int64(h * cutlass.Int32(head_dim))
            q_ops = (_BR * head_dim) // 16
            q_chunks = head_dim // 16
            qi = tidx
            while qi < cutlass.Int32(q_ops):
                qr = qi // cutlass.Int32(q_chunks)
                qc = (qi - qr * cutlass.Int32(q_chunks)) << cutlass.Int32(4)
                _cp_async_cg_16(
                    s_Q.iterator + _swizzle_off(qr, qc, head_dim),
                    Q_u32.iterator + ((Q_cta_byte + cutlass.Int64(qr) * q_byte_stride + cutlass.Int64(qc)) >> cutlass.Int64(2)),
                )
                qi = qi + cutlass.Int32(_THREADS)
            cute.arch.cp_async_commit_group()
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

        # Pack Q UE8M0 scales (4 bytes per uint32)
        Qs_base = (cutlass.Int64(b) * cutlass.Int64(seq_q >> cutlass.Int32(4)) + cutlass.Int64((q_tile << cutlass.Int32(2)) + warp)) * cutlass.Int64(num_q_heads * cutlass.Int32(n_kblk)) + cutlass.Int64(h * cutlass.Int32(n_kblk))
        for sw in cutlass.range_constexpr(n_scale_words):
            packed_q = cutlass.Uint32(0)
            for bi in cutlass.range_constexpr(4):
                kb = sw * 4 + bi
                if cutlass.const_expr(kb < n_kblk):
                    packed_q = packed_q | (cutlass.Uint32(Qs_u8[Qs_base + cutlass.Int64(kb)]) << cutlass.Uint32(bi * 8))
            qs_w[sw] = packed_q

        K_base_b = cutlass.Int64(b) * cutlass.Int64(seq_k) * kv_row_stride + cutlass.Int64(h_kv * cutlass.Int32(head_dim))
        Ks_base_b = cutlass.Int64(b) * cutlass.Int64(n_kv_tiles_full) * ks_tile_stride + cutlass.Int64(h_kv * cutlass.Int32(n_kblk))
        V_base_bh = cutlass.Int64(b) * cutlass.Int64(head_dim) * H_kv_times_S + cutlass.Int64(h_kv) * cutlass.Int64(seq_k)
        Vs_base_b = cutlass.Int64(b) * cutlass.Int64(n_kv_tiles_full) * vs_tile_stride + cutlass.Int64(h_kv * cutlass.Int32(n_v_kblk))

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

        if cutlass.const_expr(use_smem_q):
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

        # 3-stage cp.async prologue: stage 0 + stage 1 in flight, wait for stage 0
        s_curr = cutlass.Int32(0)
        s_next = cutlass.Int32(1)
        s_pf = cutlass.Int32(2)
        if n_kv_tiles > cutlass.Int32(0):
            _issue_kv_stage(
                s_K, s_V, K_u8, V_u8,
                K_base_b, V_base_bh, kv_row_stride, H_kv_times_S,
                tidx, cutlass.Int32(0), cutlass.Int32(0),
                head_dim, bc,
            )
            cute.arch.cp_async_commit_group()
            if cutlass.Int32(1) < n_kv_tiles:
                _issue_kv_stage(
                    s_K, s_V, K_u8, V_u8,
                    K_base_b, V_base_bh, kv_row_stride, H_kv_times_S,
                    tidx, cutlass.Int32(1), cutlass.Int32(1),
                    head_dim, bc,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()

        kv_tile = cutlass.Int32(0)
        while kv_tile < n_kv_tiles:
            # Prefetch kv_tile + 2 into free stage s_pf (2 full stages remain in flight)
            if kv_tile + cutlass.Int32(2) < n_kv_tiles:
                _issue_kv_stage(
                    s_K, s_V, K_u8, V_u8,
                    K_base_b, V_base_bh, kv_row_stride, H_kv_times_S,
                    tidx, s_pf, kv_tile + cutlass.Int32(2),
                    head_dim, bc,
                )
            cute.arch.cp_async_commit_group()

            # Direct L1/L2-broadcast K scales (1-8 bytes/tile -> frees SMEM so D=128 fits 48.0 KiB)
            ks_tile_off = Ks_base_b + cutlass.Int64(kv_tile) * ks_tile_stride
            for sw in cutlass.range_constexpr(n_scale_words):
                packed_k = cutlass.Uint32(0)
                for bi in cutlass.range_constexpr(4):
                    kb = sw * 4 + bi
                    if cutlass.const_expr(kb < n_kblk):
                        packed_k = packed_k | (cutlass.Uint32(Ks_u8[ks_tile_off + cutlass.Int64(kb)]) << cutlass.Uint32(bi * 8))
                ks_w[sw] = packed_k

            # QK with paired ldmatrix.x4 (halves ldmatrix issue count) & deferred softmax_scale
            k_stage_off = s_curr * cutlass.Int32(stage_k_bytes)
            if cutlass.const_expr(use_smem_q):
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    s_frag[nt, 0] = cutlass.Float32(0.0)
                    s_frag[nt, 1] = cutlass.Float32(0.0)
                    s_frag[nt, 2] = cutlass.Float32(0.0)
                    s_frag[nt, 3] = cutlass.Float32(0.0)
                q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
                q_base0 = _swizzle_off(q_ldm_row, lane & cutlass.Int32(16), head_dim)
                for kb in cutlass.range_constexpr(n_kblk):
                    q_off_kb = (q_base0 ^ cutlass.Int32((kb & 3) << 5)) + cutlass.Int32((kb >> 2) * 128)
                    qa0, qa1, qa2, qa3 = _ldmatrix_x4(s_Q.iterator + q_off_kb)
                    k_off_kb = k_stage_off + (k_base0 ^ cutlass.Int32((kb & 3) << 5)) + cutlass.Int32((kb >> 2) * 128)
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = _ldmatrix_x4(s_K.iterator + (k_off_kb + cutlass.Int32(np * 16 * head_dim)))
                        nt0 = np * 2
                        nt1 = nt0 + 1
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
                for np in cutlass.range_constexpr(n_qk_pairs):
                    d00 = cutlass.Float32(0.0)
                    d01 = cutlass.Float32(0.0)
                    d02 = cutlass.Float32(0.0)
                    d03 = cutlass.Float32(0.0)
                    d10 = cutlass.Float32(0.0)
                    d11 = cutlass.Float32(0.0)
                    d12 = cutlass.Float32(0.0)
                    d13 = cutlass.Float32(0.0)
                    k_np_off = k_stage_off + cutlass.Int32(np * 16 * head_dim)
                    for kb in cutlass.range_constexpr(n_kblk):
                        k_off_kb = k_np_off + (k_base0 ^ cutlass.Int32((kb & 3) << 5))
                        b00, b01, b10, b11 = _ldmatrix_x4(s_K.iterator + k_off_kb)
                        d00, d01, d02, d03 = mma_m16n8k32_mxf8_f32(
                            d00, d01, d02, d03,
                            qfrag[kb, 0], qfrag[kb, 1], qfrag[kb, 2], qfrag[kb, 3],
                            b00, b01,
                            qs_w[kb // 4], ks_w[kb // 4],
                            kb & 3, kb & 3,
                        )
                        d10, d11, d12, d13 = mma_m16n8k32_mxf8_f32(
                            d10, d11, d12, d13,
                            qfrag[kb, 0], qfrag[kb, 1], qfrag[kb, 2], qfrag[kb, 3],
                            b10, b11,
                            qs_w[kb // 4], ks_w[kb // 4],
                            kb & 3, kb & 3,
                        )
                    nt0 = np * 2
                    nt1 = nt0 + 1
                    s_frag[nt0, 0] = d00
                    s_frag[nt0, 1] = d01
                    s_frag[nt0, 2] = d02
                    s_frag[nt0, 3] = d03
                    s_frag[nt1, 0] = d10
                    s_frag[nt1, 1] = d11
                    s_frag[nt1, 2] = d12
                    s_frag[nt1, 3] = d13

            if causal != cutlass.Int32(0):
                kv_col_start = kv_tile * cutlass.Int32(bc)
                if kv_col_start + cutlass.Int32(bc) > q_cta_min:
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

            # Direct L1/L2-broadcast V scales packed into 1 uint32 (overlaps with softmax)
            vs_tile_off = Vs_base_b + cutlass.Int64(kv_tile) * vs_tile_stride
            vs_word = cutlass.Uint32(0)
            for kb in cutlass.range_constexpr(n_v_kblk):
                vs_word = vs_word | (cutlass.Uint32(Vs_u8[vs_tile_off + cutlass.Int64(kb)]) << cutlass.Uint32(kb * 8))

            # Online softmax: deferred scale + exponent-folded x256 (m_bias = 8 - m*scale)
            # + Blackwell fma.rn.f32x2 / add.rn.f32x2 + immediate FP8 pack into p_u32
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

            # Exponent-folded softmax + immediate FP8 pack into compact p_u32 (frees all s_frag before rescale/PV)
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
                if cutlass.const_expr(bc == 128):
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
                else:
                    p00 = ex2_approx_f32(e00)
                    p01 = ex2_approx_f32(e01)
                    p02 = ex2_approx_f32(e02)
                    p03 = ex2_approx_f32(e03)
                    p10 = ex2_approx_f32(e10)
                    p11 = ex2_approx_f32(e11)
                    p12 = ex2_approx_f32(e12)
                    p13 = ex2_approx_f32(e13)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p00, p01)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p02, p03)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p10, p11)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p12, p13)
                    p_u32[kb, 0] = fp8x4_from_floats(p00, p01, p10, p11)
                    p_u32[kb, 1] = fp8x4_from_floats(p02, p03, p12, p13)

                e20, e21 = fma_rn_f32x2(s_frag[nt2, 0], s_frag[nt2, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e22, e23 = fma_rn_f32x2(s_frag[nt2, 2], s_frag[nt2, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                e30, e31 = fma_rn_f32x2(s_frag[nt3, 0], s_frag[nt3, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
                e32, e33 = fma_rn_f32x2(s_frag[nt3, 2], s_frag[nt3, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
                if cutlass.const_expr(bc == 128):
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
                else:
                    p20 = ex2_approx_f32(e20)
                    p21 = ex2_approx_f32(e21)
                    p22 = ex2_approx_f32(e22)
                    p23 = ex2_approx_f32(e23)
                    p30 = ex2_approx_f32(e30)
                    p31 = ex2_approx_f32(e31)
                    p32 = ex2_approx_f32(e32)
                    p33 = ex2_approx_f32(e33)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p20, p21)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p22, p23)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p30, p31)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p32, p33)
                    p_u32[kb, 2] = fp8x4_from_floats(p20, p21, p30, p31)
                    p_u32[kb, 3] = fp8x4_from_floats(p22, p23, p32, p33)

            lsum_lo = lsum_lo0 + lsum_lo1
            lsum_hi = lsum_hi0 + lsum_hi1
            lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
            lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
            lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
            lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))

            l_lo = l_lo * alpha_lo + lsum_lo
            l_hi = l_hi * alpha_hi + lsum_hi
            m_lo = new_max_lo
            m_hi = new_max_hi

            # Warp-uniform skip of ALL pv_acc rescales when every lane has alpha == 1.0
            if _warp_any_ne_one_pair(alpha_lo, alpha_hi) != cutlass.Int32(0):
                for nt in cutlass.range_constexpr(n_pv_tiles):
                    pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                    pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

            # PV: zero-SMEM register-direct P + paired ldmatrix.x4 on s_V
            v_stage_off = s_curr * cutlass.Int32(stage_v_bytes)
            for kb in cutlass.range_constexpr(n_v_kblk):
                a0, a1, a2, a3 = _pack_p_reg_to_a(
                    p_u32[kb, 0], p_u32[kb, 1], p_u32[kb, 2], p_u32[kb, 3],
                    lane,
                )
                v_kb_base = v_stage_off + (v_base0 ^ cutlass.Int32(kb << 5))
                for np in cutlass.range_constexpr(n_pv_pairs):
                    b00, b01, b10, b11 = _ldmatrix_x4(s_V.iterator + (v_kb_base + cutlass.Int32(np * 16 * bc)))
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

            # Single CTA barrier per KV tile: completes s_next load AND releases s_curr for next prefetch
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()
            s_tmp = s_curr
            s_curr = s_next
            s_next = s_pf
            s_pf = s_tmp
            kv_tile = kv_tile + cutlass.Int32(1)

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

        cute.arch.barrier()
        wu = wu + gdim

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
        32, 128,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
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
        64, 64,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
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
        128, 64,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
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
        256, 32,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        preferred_smem_carveout=100,
    )
