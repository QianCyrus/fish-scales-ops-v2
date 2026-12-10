"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 paged-KV ragged prefill/extend kernels (Round 2).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
Supports head_dim D in {32, 64, 128, 256}, arbitrary page_size % 32 == 0, native GQA,
ragged Q via qo_indptr + work_units, per-row exact UE8M0 Q scales, global UE8M0 K channel
scales (hardware block-scaled QK MMA), plain FP8 PV MMA with per-channel FP32 V scale
epilogue, and causal extend masking with kv_offset_history.

Round-2 SM120 optimizations (100% lossless):
  - Row-major rmem fragment layouts (stride=(4, 1))
  - Outer-kb QK MMA ordering (eliminates accumulator RAW hazards & maximizes A-frag reuse)
  - Hoisted thread-specific K/V pool bases, strides, and paged_kv_indices pointer + 32-bit SMEM ring
  - True warp-uniform branch skip on pv_acc rescale (prevents ptxas if-conversion of 64/128 FMULs)
  - 2-stage 1-barrier/tile pipeline for D=256 doubling occupancy from 1 -> 2 CTAs/SM (48 KiB smem)
  - Reverse causal work-unit order (longest tiles first) + cluster=[1, 1, 1] GPC spreading

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    fence_mbarrier_init_release,
    ldg32_nc,
    ldmatrix_x4,
    lds128,
    lds32,
    lds_f32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    sts32,
    sts_f32,
)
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
    mul_rn_f32,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_launch_dependents_fence,
    pdl_wait_fence,
)

_BR = 64
_BC = 32
_NUM_WARPS = 4
_THREADS = _NUM_WARPS * 32
_THREADS_D256 = 256  # 8 warps = 2 warpgroups (4M x 2KV) for D=256 fat CTA
_P_EXP_BIAS_F32 = 8.0


@dsl_user_op
def _ex2_approx_f32_ord(x: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Ordered ex2.approx.ftz.f32 keeping Softmax kb=1 interleaved inside PV kb=0."""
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
    """Ordered pack of 4 fp32 -> 4 e4m3fn bytes retiring MUFU temps promptly."""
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
def _sts64_f32(smem_addr: cutlass.Uint32, v0: cutlass.Float32, v1: cutlass.Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds64_f32(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _wg_barrier_128(bar_id: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip)],
        "bar.sync $0, 128;",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_arrive_3_256(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "bar.arrive 3, 256;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_3_256(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "bar.sync 3, 256;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16_u32(smem_addr: cutlass.Uint32, gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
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
def _zero_shared_16_u32(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "st.shared.v4.u32 [$0], {0, 0, 0, 0};",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_nc_u8(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u16 t;\n"
        "  ld.global.nc.u8 t, [$1];\n"
        "  cvt.u32.u16 $0, t;\n"
        "}",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ldg_nc_u16(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u16 t;\n"
        "  ld.global.nc.u16 t, [$1];\n"
        "  cvt.u32.u16 $0, t;\n"
        "}",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ldg64_nc_f32(gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


_MAX_1D_ELEMS = 1 << 40


@dsl_user_op
def _gmem_1d(ptr_i64: cutlass.Int64, dtype, align_bytes: int, ext_i64: cutlass.Int64, *, loc=None, ip=None) -> cute.Tensor:
    t = cute.make_tensor(
        cute.make_ptr(dtype, ptr_i64, cute.AddressSpace.gmem, assumed_align=align_bytes, loc=loc, ip=ip),
        cute.make_layout((ext_i64,), stride=(1,), loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return type(t)(t, dtype=dtype, loc=loc, ip=ip)


@dsl_user_op
def _no_ifcvt_fence(*, loc=None, ip=None):
    """Non-predicable CTA fence preventing ptxas from if-converting warp-uniform skip branches."""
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


@dsl_user_op
def _warp_any_gt(a: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Warp-uniform vote.sync.any(a > b) proving warp uniformity to ptxas (eliminates BRA.DIV stubs)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(a).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p, p_any;\n"
        "  setp.gt.s32 p, $1, $2;\n"
        "  vote.sync.any.pred p_any, p, 0xffffffff;\n"
        "  selp.s32 $0, 1, 0, p_any;\n"
        "}",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _swizzle_off(r: cutlass.Int32, c: cutlass.Int32, cols: cutlass.Constexpr[int]) -> cutlass.Int32:
    if cutlass.const_expr(cols == 32):
        return ((r << cutlass.Int32(5)) + c) ^ (((r >> cutlass.Int32(2)) & cutlass.Int32(1)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 64):
        return ((r << cutlass.Int32(6)) + c) ^ (((r >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 128):
        return ((r << cutlass.Int32(7)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))
    return ((r << cutlass.Int32(8)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))


@dsl_user_op
def _shfl_idx_u32_sync(val: cutlass.Uint32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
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
def _warp_any_ne_one_pair(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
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


@dsl_user_op
def _warp_any_gt_050_pair(
    d0: cutlass.Float32,
    d1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Return uniform 1 if any lane has d0 > 0.50f or d1 > 0.50f (ordered gt, NaN -> false)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(d0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d1).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred pa, pb, pab, p_any;\n"
        "  setp.gt.f32 pa, $1, 0f3F000000;\n"
        "  setp.gt.f32 pb, $2, 0f3F000000;\n"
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
def _issue_paged_kv_stage_ptrs(
    k_dst0: cutlass.Uint32,
    v_dst0: cutlass.Uint32,
    k_thread_base: cutlass.Uint64,
    v_thread_base: cutlass.Uint64,
    kv_idx_base: cutlass.Uint64,
    kv_stride: cutlass.Int64,
    k_page_stride: cutlass.Int64,
    v_page_stride: cutlass.Int64,
    k_src_step: cutlass.Uint64,
    v_src_step: cutlass.Uint64,
    tidx: cutlass.Int32,
    page_outer: cutlass.Int32,
    page_inner: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
):
    k_ops = (_BC * head_dim) // 16
    v_ops = (head_dim * _BC) // 16

    page_idx = cutlass.Int32(ldg32_nc(kv_idx_base + cutlass.Uint64(cutlass.Int64(page_outer) << cutlass.Int64(2))))

    k_src = k_thread_base + cutlass.Uint64(
        cutlass.Int64(page_idx) * k_page_stride + cutlass.Int64(page_inner) * kv_stride
    )
    k_dst = k_dst0
    if cutlass.const_expr(k_ops < _THREADS):
        if tidx < cutlass.Int32(k_ops):
            _cp_async_cg_16_u32(k_dst, k_src)
    else:
        k_iters = k_ops // _THREADS
        for _ in cutlass.range_constexpr(k_iters):
            _cp_async_cg_16_u32(k_dst, k_src)
            k_dst = k_dst + cutlass.Uint32(2048)
            k_src = k_src + k_src_step

    v_src = v_thread_base + cutlass.Uint64(
        cutlass.Int64(page_idx) * v_page_stride + cutlass.Int64(page_inner)
    )
    v_dst = v_dst0
    if cutlass.const_expr(v_ops < _THREADS):
        if tidx < cutlass.Int32(v_ops):
            _cp_async_cg_16_u32(v_dst, v_src)
    else:
        v_iters = v_ops // _THREADS
        for _ in cutlass.range_constexpr(v_iters):
            _cp_async_cg_16_u32(v_dst, v_src)
            v_dst = v_dst + cutlass.Uint32(2048)
            v_src = v_src + v_src_step


@cute.jit
def _v_tail_mask_word(rem: cutlass.Int32) -> cutlass.Uint32:
    """Byte mask keeping valid FP8 lanes [0..rem-1] in a 4-byte MMA B-fragment word."""
    m = cutlass.Uint32(0xFFFFFFFF)
    if rem <= cutlass.Int32(0):
        m = cutlass.Uint32(0)
    elif rem == cutlass.Int32(1):
        m = cutlass.Uint32(0x000000FF)
    elif rem == cutlass.Int32(2):
        m = cutlass.Uint32(0x0000FFFF)
    elif rem == cutlass.Int32(3):
        m = cutlass.Uint32(0x00FFFFFF)
    return m


@cute.jit
def _zero_v_tile_tail_smem(
    v_dst0: cutlass.Uint32,
    valid_kv: cutlass.Int32,
    tidx: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
):
    """Zero out-of-range FP8 V tail bytes (col >= valid_kv) in a (head_dim, 32) swizzled SMEM tile."""
    v_ops = (head_dim * _BC) // 16
    k0 = (tidx & cutlass.Int32(1)) << cutlass.Int32(4)
    m0 = _v_tail_mask_word(valid_kv - k0)
    m1 = _v_tail_mask_word(valid_kv - (k0 + cutlass.Int32(4)))
    m2 = _v_tail_mask_word(valid_kv - (k0 + cutlass.Int32(8)))
    m3 = _v_tail_mask_word(valid_kv - (k0 + cutlass.Int32(12)))
    a = v_dst0
    if cutlass.const_expr(v_ops < _THREADS):
        if tidx < cutlass.Int32(v_ops):
            sts32(a, lds32(a) & m0)
            sts32(a + cutlass.Uint32(4), lds32(a + cutlass.Uint32(4)) & m1)
            sts32(a + cutlass.Uint32(8), lds32(a + cutlass.Uint32(8)) & m2)
            sts32(a + cutlass.Uint32(12), lds32(a + cutlass.Uint32(12)) & m3)
    else:
        v_iters = v_ops // _THREADS
        for _ in cutlass.range_constexpr(v_iters):
            sts32(a, lds32(a) & m0)
            sts32(a + cutlass.Uint32(4), lds32(a + cutlass.Uint32(4)) & m1)
            sts32(a + cutlass.Uint32(8), lds32(a + cutlass.Uint32(8)) & m2)
            sts32(a + cutlass.Uint32(12), lds32(a + cutlass.Uint32(12)) & m3)
            a = a + cutlass.Uint32(2048)


@cute.kernel
def _mxfp8_attn_paged_kernel(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    qo_indptr: cute.Tensor,
    paged_kv_indices: cute.Tensor,
    paged_kv_indptr: cute.Tensor,
    paged_kv_last_page_len: cute.Tensor,
    work_units: cute.Tensor,
    O_u32: cute.Tensor,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    pdl: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    n_kblk = head_dim // 32
    n_qk_tiles = _BC // 8
    n_qk_pairs = n_qk_tiles // 2
    n_pv_tiles = head_dim // 8
    n_pv_pairs = n_pv_tiles // 2
    n_scale_words = (n_kblk + 3) // 4
    stage_k_bytes = _BC * head_dim
    stage_v_bytes = head_dim * _BC
    use_smem_q = head_dim == 256

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    # Zero-SMEM P:
    # D=32: 6 KiB; D=64: 12 KiB; D=128: 24 KiB (3 CTAs/SM);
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
    v_base0 = _swizzle_off(b_r16, b_c32, _BC)

    # Loop-invariant cp.async thread coordinates & SMEM offsets
    k_chunks_per_row = head_dim // 16
    v_chunks_per_row = _BC // 16
    k_s0 = tidx // cutlass.Int32(k_chunks_per_row)
    k_d0 = (tidx & cutlass.Int32(k_chunks_per_row - 1)) << cutlass.Int32(4)
    k_dst_rel = cutlass.Uint32(_swizzle_off(k_s0, k_d0, head_dim))
    v_d0 = tidx // cutlass.Int32(v_chunks_per_row)
    v_s0 = (tidx & cutlass.Int32(v_chunks_per_row - 1)) << cutlass.Int32(4)
    v_dst_rel = cutlass.Uint32(_swizzle_off(v_d0, v_s0, _BC))

    k_s_step = _THREADS // k_chunks_per_row
    v_d_step = _THREADS // v_chunks_per_row

    kv_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
    k_page_stride = cutlass.Int64(page_size) * kv_stride
    k_src_step = cutlass.Uint64(cutlass.Int64(k_s_step) * kv_stride)
    v_d_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(page_size)
    v_page_stride = cutlass.Int64(head_dim) * v_d_stride
    v_src_step = cutlass.Uint64(cutlass.Int64(v_d_step) * v_d_stride)

    K_pool_base = cutlass.Uint64(K_pool_u8.iterator.toint())
    V_pool_base = cutlass.Uint64(V_pool_u8.iterator.toint())
    Q_gmem_base = cutlass.Uint64(Q_u32.iterator.toint())
    Qs_gmem_base = cutlass.Uint64(Qs_u8.iterator.toint())
    Ksc_gmem_base = cutlass.Uint64(K_chan_scale_u8.iterator.toint())
    kv_indices_gmem = cutlass.Uint64(paged_kv_indices.iterator.toint())

    gqa_group = num_q_heads // num_kv_heads
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    eff_scale_log2 = softmax_scale_log2
    if softmax_scale_log2 == cutlass.Float32(0.0):
        eff_scale_log2 = cutlass.Float32(1.0)

    # Row-major rmem layouts (stride=(4, 1))
    qfrag_k = 1 if use_smem_q else n_kblk
    qfrag = cute.make_rmem_tensor(cute.make_layout((qfrag_k, 4), stride=(4, 1)), cutlass.Uint32)
    qs_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    ks_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    s_frag = cute.make_rmem_tensor(cute.make_layout((n_qk_tiles, 4), stride=(4, 1)), cutlass.Float32)
    pv_acc = cute.make_rmem_tensor(cute.make_layout((n_pv_tiles, 4), stride=(4, 1)), cutlass.Float32)

    q_ldm_base0 = cutlass.Uint32(0)
    if cutlass.const_expr(use_smem_q):
        q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
        q_ldm_base0 = cutlass.Uint32(_swizzle_off(q_ldm_row, lane & cutlass.Int32(16), head_dim))

    wu = bidx
    while wu < total_work:
        # Reverse order for causal so longest causal tiles launch first (LPT tail balance)
        wu_eff = wu
        if causal != cutlass.Int32(0):
            wu_eff = (total_work - cutlass.Int32(1)) - wu
        wu3 = wu_eff * cutlass.Int32(3)
        b = work_units[wu3]
        h = work_units[wu3 + cutlass.Int32(1)]
        q_tile_b = work_units[wu3 + cutlass.Int32(2)]
        h_kv = h // gqa_group

        q_lo = qo_indptr[b]
        q_hi = qo_indptr[b + cutlass.Int32(1)]
        q_seq_len = q_hi - q_lo

        kv_page_lo = paged_kv_indptr[b]
        kv_page_hi = paged_kv_indptr[b + cutlass.Int32(1)]
        kv_n_pages = kv_page_hi - kv_page_lo
        kv_last_len = paged_kv_last_page_len[b]
        kv_seq_len = cutlass.Int32(0)
        if kv_n_pages > cutlass.Int32(0):
            kv_seq_len = (kv_n_pages - cutlass.Int32(1)) * page_size + kv_last_len
        kv_offset_history = kv_seq_len - q_seq_len

        q_cta_base_b = q_tile_b << cutlass.Int32(6)
        q_row_base_b = q_cta_base_b + (warp << cutlass.Int32(4))
        q_row_lo_b = q_row_base_b + row
        q_row_hi_b = q_row_lo_b + cutlass.Int32(8)

        # Load ragged Q (register-resident for D<=128, swizzled smem for D=256)
        if cutlass.const_expr(use_smem_q):
            q_byte_stride = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim)
            Q_cta_addr = Q_gmem_base + cutlass.Uint64(
                cutlass.Int64(q_lo + q_cta_base_b) * q_byte_stride + cutlass.Int64(h * cutlass.Int32(head_dim))
            )
            q_ops = (_BR * head_dim) // 16
            q_chunks = head_dim // 16
            q_r_step = _THREADS // q_chunks
            q_iters = q_ops // _THREADS
            qr0 = tidx // cutlass.Int32(q_chunks)
            qc0 = (tidx & cutlass.Int32(q_chunks - 1)) << cutlass.Int32(4)
            q_dst_p = s_Q_base + cutlass.Uint32(_swizzle_off(qr0, qc0, head_dim))
            q_src_p = Q_cta_addr + cutlass.Uint64(cutlass.Int64(qr0) * q_byte_stride + cutlass.Int64(qc0))
            q_src_step = cutlass.Uint64(cutlass.Int64(q_r_step) * q_byte_stride)
            for qi in cutlass.range_constexpr(q_iters):
                qr = qr0 + cutlass.Int32(qi * q_r_step)
                if q_cta_base_b + qr < q_seq_len:
                    _cp_async_cg_16_u32(q_dst_p, q_src_p)
                else:
                    _zero_shared_16_u32(q_dst_p)
                q_dst_p = q_dst_p + cutlass.Uint32(2048)
                q_src_p = q_src_p + q_src_step
        else:
            q_row_stride_u32 = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 4)
            Q_base_u32 = cutlass.Int64(q_lo + q_row_base_b) * q_row_stride_u32 + cutlass.Int64(h * cutlass.Int32(head_dim // 4))
            q_r0_off = Q_base_u32 + cutlass.Int64(row) * q_row_stride_u32
            q_r8_off = Q_base_u32 + cutlass.Int64(row + cutlass.Int32(8)) * q_row_stride_u32
            for kb in cutlass.range_constexpr(n_kblk):
                k4_lo = cutlass.Int64(kb * 8) + cutlass.Int64(tid_g)
                k4_hi = k4_lo + cutlass.Int64(4)
                q0 = cutlass.Uint32(0)
                q2 = cutlass.Uint32(0)
                if q_row_lo_b < q_seq_len:
                    q0 = Q_u32[q_r0_off + k4_lo]
                    q2 = Q_u32[q_r0_off + k4_hi]
                q1 = cutlass.Uint32(0)
                q3 = cutlass.Uint32(0)
                if q_row_hi_b < q_seq_len:
                    q1 = Q_u32[q_r8_off + k4_lo]
                    q3 = Q_u32[q_r8_off + k4_hi]
                qfrag[kb, 0] = q0
                qfrag[kb, 1] = q1
                qfrag[kb, 2] = q2
                qfrag[kb, 3] = q3

        # Per-row exact Q UE8M0 scale: SM120 sfa lane l supplies row (row + 8*(lane & 1))
        q_row_sa_b = q_row_base_b + row + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        if q_row_sa_b < q_seq_len:
            qs_tile = (q_lo + q_row_sa_b) >> cutlass.Int32(4)
            Qs_addr = Qs_gmem_base + cutlass.Uint64(
                (cutlass.Int64(qs_tile) * cutlass.Int64(num_q_heads) + cutlass.Int64(h)) * cutlass.Int64(n_kblk)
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
        else:
            for sw in cutlass.range_constexpr(n_scale_words):
                qs_w[sw] = cutlass.Uint32(0x7F7F7F7F)

        # Global K channel scales (UE8M0, vectorized)
        Ksc_addr = Ksc_gmem_base + cutlass.Uint64(cutlass.Int64(h_kv) * cutlass.Int64(n_kblk))
        if cutlass.const_expr(head_dim == 32):
            ks_w[0] = _ldg_nc_u8(Ksc_addr)
        elif cutlass.const_expr(head_dim == 64):
            ks_w[0] = _ldg_nc_u16(Ksc_addr)
        elif cutlass.const_expr(head_dim == 128):
            ks_w[0] = ldg32_nc(Ksc_addr)
        else:
            ks_w[0] = ldg32_nc(Ksc_addr)
            ks_w[1] = ldg32_nc(Ksc_addr + cutlass.Uint64(4))

        # Hoisted per-work-unit K/V pool thread bases + paged_kv_indices slice base
        k_thread_base = K_pool_base + cutlass.Uint64(
            cutlass.Int64(h_kv * cutlass.Int32(head_dim)) + cutlass.Int64(k_s0) * kv_stride + cutlass.Int64(k_d0)
        )
        v_thread_base = V_pool_base + cutlass.Uint64(
            cutlass.Int64(h_kv) * cutlass.Int64(page_size) + cutlass.Int64(v_d0) * v_d_stride + cutlass.Int64(v_s0)
        )
        kv_idx_base = kv_indices_gmem + cutlass.Uint64(cutlass.Int64(kv_page_lo) << cutlass.Int64(2))

        # Unified per-row inclusive max KV column limit + warp-uniform interior-tile bound
        k_max_lo = kv_seq_len - cutlass.Int32(1)
        k_max_hi = kv_seq_len - cutlass.Int32(1)
        k_max_warp_min = kv_seq_len - cutlass.Int32(1)
        if causal != cutlass.Int32(0):
            q_abs_lo = kv_offset_history + q_row_lo_b
            q_abs_hi = kv_offset_history + q_row_hi_b
            q_abs_warp0 = kv_offset_history + q_row_base_b
            if q_abs_lo < k_max_lo:
                k_max_lo = q_abs_lo
            if q_abs_hi < k_max_hi:
                k_max_hi = q_abs_hi
            if q_abs_warp0 < k_max_warp_min:
                k_max_warp_min = q_abs_warp0
        if q_row_lo_b >= q_seq_len:
            k_max_lo = cutlass.Int32(-1)
        if q_row_hi_b >= q_seq_len:
            k_max_hi = cutlass.Int32(-1)
        if q_row_base_b + cutlass.Int32(15) >= q_seq_len:
            k_max_warp_min = cutlass.Int32(-1)

        m_lo = neg_inf
        m_hi = neg_inf
        l_lo = cutlass.Float32(0.0)
        l_hi = cutlass.Float32(0.0)
        for nt in cutlass.range_constexpr(n_pv_tiles):
            pv_acc[nt, 0] = cutlass.Float32(0.0)
            pv_acc[nt, 1] = cutlass.Float32(0.0)
            pv_acc[nt, 2] = cutlass.Float32(0.0)
            pv_acc[nt, 3] = cutlass.Float32(0.0)

        n_kv_tiles = cutlass.Int32(0)
        if kv_seq_len > cutlass.Int32(0):
            n_kv_tiles = (kv_seq_len + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
        if causal != cutlass.Int32(0):
            q_row_max_global = kv_offset_history + q_cta_base_b + cutlass.Int32(_BR - 1)
            if q_row_max_global < cutlass.Int32(0):
                n_kv_tiles = cutlass.Int32(0)
            else:
                n_eff = (q_row_max_global >> cutlass.Int32(5)) + cutlass.Int32(1)
                if n_eff < n_kv_tiles:
                    n_kv_tiles = n_eff

        # 32-bit SMEM stage ring bases (s_V = s_K + v_k_delta saves 3 regs) + division-free page cursor
        k_st_cur = s_K_base
        k_st_nxt = s_K_base + cutlass.Uint32(stage_k_bytes)
        k_st_pf = s_K_base + cutlass.Uint32(2 * stage_k_bytes)

        pf_page = cutlass.Int32(0)
        pf_in_page = cutlass.Int32(0)
        if cutlass.const_expr(stages == 2):
            # D=256 2-stage prologue: fuse s_Q + tile 0 into 1 single wait+barrier
            if n_kv_tiles > cutlass.Int32(0):
                _issue_paged_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_thread_base, v_thread_base, kv_idx_base,
                    kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                    tidx, pf_page, pf_in_page, head_dim,
                )
                pf_in_page = pf_in_page + cutlass.Int32(_BC)
                if pf_in_page == page_size:
                    pf_in_page = cutlass.Int32(0)
                    pf_page = pf_page + cutlass.Int32(1)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
        else:
            if cutlass.const_expr(use_smem_q):
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
            if n_kv_tiles > cutlass.Int32(0):
                _issue_paged_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_thread_base, v_thread_base, kv_idx_base,
                    kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                    tidx, pf_page, pf_in_page, head_dim,
                )
                cute.arch.cp_async_commit_group()
                pf_in_page = pf_in_page + cutlass.Int32(_BC)
                if pf_in_page == page_size:
                    pf_in_page = cutlass.Int32(0)
                    pf_page = pf_page + cutlass.Int32(1)

                if cutlass.Int32(1) < n_kv_tiles:
                    _issue_paged_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, kv_idx_base,
                        kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                        tidx, pf_page, pf_in_page, head_dim,
                    )
                    pf_in_page = pf_in_page + cutlass.Int32(_BC)
                    if pf_in_page == page_size:
                        pf_in_page = cutlass.Int32(0)
                        pf_page = pf_page + cutlass.Int32(1)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.barrier()

        kv_tile = cutlass.Int32(0)
        while kv_tile < n_kv_tiles:
            if cutlass.const_expr(stages == 2):
                if kv_tile + cutlass.Int32(1) < n_kv_tiles:
                    _issue_paged_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, kv_idx_base,
                        kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                        tidx, pf_page, pf_in_page, head_dim,
                    )
                    pf_in_page = pf_in_page + cutlass.Int32(_BC)
                    if pf_in_page == page_size:
                        pf_in_page = cutlass.Int32(0)
                        pf_page = pf_page + cutlass.Int32(1)
                cute.arch.cp_async_commit_group()
            else:
                if kv_tile + cutlass.Int32(2) < n_kv_tiles:
                    _issue_paged_kv_stage_ptrs(
                        k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, kv_idx_base,
                        kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                        tidx, pf_page, pf_in_page, head_dim,
                    )
                    pf_in_page = pf_in_page + cutlass.Int32(_BC)
                    if pf_in_page == page_size:
                        pf_in_page = cutlass.Int32(0)
                        pf_page = pf_page + cutlass.Int32(1)
                cute.arch.cp_async_commit_group()

            # Cold-only tail V sanitization: zero out-of-range V_pool tail bytes in SMEM
            # only on the final partial tile (kv_col_start + _BC > kv_seq_len) -> 0% cost on full tiles.
            if (kv_tile << cutlass.Int32(5)) + cutlass.Int32(_BC) > kv_seq_len:
                _no_ifcvt_fence()
                _zero_v_tile_tail_smem(
                    k_st_cur + v_k_delta + v_dst_rel,
                    kv_seq_len - (kv_tile << cutlass.Int32(5)),
                    tidx,
                    head_dim,
                )
                cute.arch.barrier()

            # QK with OUTER-kb, INNER-np ordering (eliminates RAW accumulator hazards)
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

            # True warp-uniform branch skip of mask comparisons on all interior KV tiles (zero BRA.DIV)
            kv_col_start = kv_tile << cutlass.Int32(5)
            if _warp_any_gt(kv_col_start + cutlass.Int32(_BC - 1), k_max_warp_min) != cutlass.Int32(0):
                _no_ifcvt_fence()
                kc_base = kv_col_start + (tid_g << cutlass.Int32(1))
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    kc0 = kc_base + cutlass.Int32(nt * 8)
                    kc1 = kc0 + cutlass.Int32(1)
                    if kc0 > k_max_lo:
                        s_frag[nt, 0] = neg_inf
                    if kc1 > k_max_lo:
                        s_frag[nt, 1] = neg_inf
                    if kc0 > k_max_hi:
                        s_frag[nt, 2] = neg_inf
                    if kc1 > k_max_hi:
                        s_frag[nt, 3] = neg_inf

            if softmax_scale_log2 == cutlass.Float32(0.0):
                _no_ifcvt_fence()
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    for j in cutlass.range_constexpr(4):
                        if s_frag[nt, j] != neg_inf:
                            s_frag[nt, j] = mul_rn_f32(s_frag[nt, j], cutlass.Float32(0.0))

            # Online softmax: deferred scale + unfolded (s - m) * eff_scale_log2 + 8.0 + true branch rescale skip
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
                alpha_lo = ex2_approx_f32((m_lo - new_max_lo) * eff_scale_log2)
            alpha_hi = cutlass.Float32(1.0)
            if m_hi != neg_inf and new_max_hi > m_hi:
                alpha_hi = ex2_approx_f32((m_hi - new_max_hi) * eff_scale_log2)

            # Unfolded (s - m) * eff_scale_log2 + 8.0 avoids R2-C1 FP32 cancellation at huge |m| & scale=0 NaNs
            neg_m_lo = cutlass.Float32(0.0)
            if new_max_lo != neg_inf:
                neg_m_lo = cutlass.Float32(0.0) - new_max_lo
            neg_m_hi = cutlass.Float32(0.0)
            if new_max_hi != neg_inf:
                neg_m_hi = cutlass.Float32(0.0) - new_max_hi
            p_bias = cutlass.Float32(_P_EXP_BIAS_F32)

            m_lo = new_max_lo
            m_hi = new_max_hi

            if _warp_any_ne_one_pair(alpha_lo, alpha_hi) != cutlass.Int32(0):
                _no_ifcvt_fence()
                l_lo = l_lo * alpha_lo
                l_hi = l_hi * alpha_hi
                for nt in cutlass.range_constexpr(n_pv_tiles):
                    pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                    pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

            d00, d01 = add_rn_f32x2(s_frag[0, 0], s_frag[0, 1], neg_m_lo, neg_m_lo)
            d02, d03 = add_rn_f32x2(s_frag[0, 2], s_frag[0, 3], neg_m_hi, neg_m_hi)
            e00, e01 = fma_rn_f32x2(d00, d01, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e02, e03 = fma_rn_f32x2(d02, d03, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p00 = ex2_approx_f32(e00)
            p01 = ex2_approx_f32(e01)
            p02 = ex2_approx_f32(e02)
            p03 = ex2_approx_f32(e03)

            d10, d11 = add_rn_f32x2(s_frag[1, 0], s_frag[1, 1], neg_m_lo, neg_m_lo)
            d12, d13 = add_rn_f32x2(s_frag[1, 2], s_frag[1, 3], neg_m_hi, neg_m_hi)
            e10, e11 = fma_rn_f32x2(d10, d11, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e12, e13 = fma_rn_f32x2(d12, d13, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p10 = ex2_approx_f32(e10)
            p11 = ex2_approx_f32(e11)
            p12 = ex2_approx_f32(e12)
            p13 = ex2_approx_f32(e13)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(p00, p01, p10, p11)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(p02, p03, p12, p13)
            u01_lo = fp8x4_from_floats(p00, p01, p10, p11)
            u01_hi = fp8x4_from_floats(p02, p03, p12, p13)

            d20, d21 = add_rn_f32x2(s_frag[2, 0], s_frag[2, 1], neg_m_lo, neg_m_lo)
            d22, d23 = add_rn_f32x2(s_frag[2, 2], s_frag[2, 3], neg_m_hi, neg_m_hi)
            e20, e21 = fma_rn_f32x2(d20, d21, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e22, e23 = fma_rn_f32x2(d22, d23, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p20 = ex2_approx_f32(e20)
            p21 = ex2_approx_f32(e21)
            p22 = ex2_approx_f32(e22)
            p23 = ex2_approx_f32(e23)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p20, p21)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p22, p23)

            d30, d31 = add_rn_f32x2(s_frag[3, 0], s_frag[3, 1], neg_m_lo, neg_m_lo)
            d32, d33 = add_rn_f32x2(s_frag[3, 2], s_frag[3, 3], neg_m_hi, neg_m_hi)
            e30, e31 = fma_rn_f32x2(d30, d31, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e32, e33 = fma_rn_f32x2(d32, d33, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p30 = ex2_approx_f32(e30)
            p31 = ex2_approx_f32(e31)
            p32 = ex2_approx_f32(e32)
            p33 = ex2_approx_f32(e33)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p30, p31)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p32, p33)
            u23_lo = fp8x4_from_floats(p20, p21, p30, p31)
            u23_hi = fp8x4_from_floats(p22, p23, p32, p33)

            # PV: full-rate SM120 MXFP8 MMA with unit UE8M0 scale (0x7F = 1.0) — 2x Tensor Core rate on RTX 5090 vs plain FP8-F32!
            a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)
            unit_sf = cutlass.Uint32(0x7F7F7F7F)
            lsum_lo = lsum_lo0 + lsum_lo1
            lsum_hi = lsum_hi0 + lsum_hi1
            v_base_stage = k_st_cur + v_k_delta + cutlass.Uint32(v_base0)
            for np in cutlass.range_constexpr(n_pv_pairs):
                b00, b01, b10, b11 = ldmatrix_x4(v_base_stage + cutlass.Uint32(np * 16 * _BC))
                nt0 = np * 2
                nt1 = nt0 + 1
                pv_acc[nt0, 0], pv_acc[nt0, 1], pv_acc[nt0, 2], pv_acc[nt0, 3] = mma_m16n8k32_mxf8_f32(
                    pv_acc[nt0, 0], pv_acc[nt0, 1], pv_acc[nt0, 2], pv_acc[nt0, 3],
                    a0, a1, a2, a3,
                    b00, b01,
                    unit_sf, unit_sf,
                    0, 0,
                )
                pv_acc[nt1, 0], pv_acc[nt1, 1], pv_acc[nt1, 2], pv_acc[nt1, 3] = mma_m16n8k32_mxf8_f32(
                    pv_acc[nt1, 0], pv_acc[nt1, 1], pv_acc[nt1, 2], pv_acc[nt1, 3],
                    a0, a1, a2, a3,
                    b10, b11,
                    unit_sf, unit_sf,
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

        # Epilogue: preload V_chan_scale_f32 via vectorized 64-bit non-coherent loads ahead of MUFU divides & predicated O stores.
        # Both pv_acc (unscaled FP8 PV) and l_lo/l_hi carry factor 256 -> cancels cleanly (1.0 / l256)!
        vsc_frag = cute.make_rmem_tensor(cute.make_layout((n_pv_tiles, 2), stride=(2, 1)), cutlass.Float32)
        vsc_gmem_base = cutlass.Uint64(V_chan_scale_f32.iterator.toint()) + cutlass.Uint64(
            ((cutlass.Int64(h_kv) * cutlass.Int64(head_dim)) + cutlass.Int64(tid_g << cutlass.Int32(1))) << cutlass.Int64(2)
        )
        for nt in cutlass.range_constexpr(n_pv_tiles):
            vsc_frag[nt, 0], vsc_frag[nt, 1] = _ldg64_nc_f32(vsc_gmem_base + cutlass.Uint64(nt * 32))

        inv_l_lo = cutlass.Float32(0.0)
        if l_lo > cutlass.Float32(0.0) or l_lo != l_lo:
            inv_l_lo = div_rn_f32(cutlass.Float32(1.0), l_lo)
        inv_l_hi = cutlass.Float32(0.0)
        if l_hi > cutlass.Float32(0.0) or l_hi != l_hi:
            inv_l_hi = div_rn_f32(cutlass.Float32(1.0), l_hi)

        o_row_stride_u32 = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 2)
        O_base_u32 = cutlass.Int64(q_lo + q_row_base_b) * o_row_stride_u32 + cutlass.Int64(h * cutlass.Int32(head_dim // 2))
        o_r0_off = O_base_u32 + cutlass.Int64(row) * o_row_stride_u32
        o_r8_off = O_base_u32 + cutlass.Int64(row + cutlass.Int32(8)) * o_row_stride_u32

        for nt in cutlass.range_constexpr(n_pv_tiles):
            vs0 = vsc_frag[nt, 0]
            vs1 = vsc_frag[nt, 1]
            n_u32 = cutlass.Int64(nt * 4) + cutlass.Int64(tid_g)
            if q_row_lo_b < q_seq_len:
                s0, s1 = mul_rn_f32x2(inv_l_lo, inv_l_lo, vs0, vs1)
                o0, o1 = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], s0, s1)
                O_u32[o_r0_off + n_u32] = f32x2_to_bf16x2(o0, o1)
            if q_row_hi_b < q_seq_len:
                s2, s3 = mul_rn_f32x2(inv_l_hi, inv_l_hi, vs0, vs1)
                o2, o3 = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], s2, s3)
                O_u32[o_r8_off + n_u32] = f32x2_to_bf16x2(o2, o3)

        wu = wu + gdim
        if wu < total_work:
            cute.arch.barrier()

    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def mxfp8_attn_paged_d32_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    qo_ptr: cutlass.Int64,
    kv_idx_ptr: cutlass.Int64,
    kv_ind_ptr: cutlass.Int64,
    kv_last_ptr: cutlass.Int64,
    wu_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    num_pages: cutlass.Int32,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _ = num_pages
    ext_i64 = cutlass.Int64(total_work) + cutlass.Int64(_MAX_1D_ELEMS)
    if pdl != cutlass.Int32(0):
        _mxfp8_attn_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16, ext_i64),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(k_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(v_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(vs_ptr, cutlass.Float32, 4, ext_i64),
            _gmem_1d(qo_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_idx_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_ind_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_last_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(wu_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(o_ptr, cutlass.Uint32, 16, ext_i64),
            total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
            32, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_attn_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16, ext_i64),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(k_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(v_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(vs_ptr, cutlass.Float32, 4, ext_i64),
            _gmem_1d(qo_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_idx_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_ind_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_last_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(wu_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(o_ptr, cutlass.Uint32, 16, ext_i64),
            total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
            32, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_attn_paged_d64_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    qo_ptr: cutlass.Int64,
    kv_idx_ptr: cutlass.Int64,
    kv_ind_ptr: cutlass.Int64,
    kv_last_ptr: cutlass.Int64,
    wu_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    num_pages: cutlass.Int32,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _ = num_pages
    ext_i64 = cutlass.Int64(total_work) + cutlass.Int64(_MAX_1D_ELEMS)
    if pdl != cutlass.Int32(0):
        _mxfp8_attn_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16, ext_i64),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(k_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(v_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(vs_ptr, cutlass.Float32, 4, ext_i64),
            _gmem_1d(qo_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_idx_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_ind_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_last_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(wu_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(o_ptr, cutlass.Uint32, 16, ext_i64),
            total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
            64, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_attn_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16, ext_i64),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(k_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(v_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(vs_ptr, cutlass.Float32, 4, ext_i64),
            _gmem_1d(qo_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_idx_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_ind_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_last_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(wu_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(o_ptr, cutlass.Uint32, 16, ext_i64),
            total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
            64, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_attn_paged_d128_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    qo_ptr: cutlass.Int64,
    kv_idx_ptr: cutlass.Int64,
    kv_ind_ptr: cutlass.Int64,
    kv_last_ptr: cutlass.Int64,
    wu_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    num_pages: cutlass.Int32,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _ = num_pages
    ext_i64 = cutlass.Int64(total_work) + cutlass.Int64(_MAX_1D_ELEMS)
    if pdl != cutlass.Int32(0):
        _mxfp8_attn_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16, ext_i64),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(k_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(v_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(vs_ptr, cutlass.Float32, 4, ext_i64),
            _gmem_1d(qo_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_idx_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_ind_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_last_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(wu_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(o_ptr, cutlass.Uint32, 16, ext_i64),
            total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
            128, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_attn_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16, ext_i64),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(k_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1, ext_i64),
            _gmem_1d(v_ptr, cutlass.Uint8, 16, ext_i64),
            _gmem_1d(vs_ptr, cutlass.Float32, 4, ext_i64),
            _gmem_1d(qo_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_idx_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_ind_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(kv_last_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(wu_ptr, cutlass.Int32, 4, ext_i64),
            _gmem_1d(o_ptr, cutlass.Uint32, 16, ext_i64),
            total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
            128, 3,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


@dsl_user_op
def _syncwarp(*, loc=None, ip=None):
    """Warp-local synchronization (bar.warp.sync 0xffffffff) for per-warp SMEM epilogue staging."""
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _live_u32(x: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Zero-cost scheduler pin preventing LICM from hoisting derived SMEM offsets across the mainloop."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _live_i32(x: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Zero-cost scheduler pin preventing LICM from hoisting epilogue tidx math above the mainloop."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _stg128_cs_u32(
    gmem_addr: cutlass.Uint64,
    v0: cutlass.Uint32,
    v1: cutlass.Uint32,
    v2: cutlass.Uint32,
    v3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Streaming coalesced 128-bit (v4.u32) global store bypassing L2 cache pollution (.cs)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _lookup_paged_pair_tile(
    kv_idx_base: cutlass.Uint64,
    p_page: cutlass.Int32,
    p_in_tile: cutlass.Int32,
    page_bc_ratio: cutlass.Int32,
    has_sub1: cutlass.Int32,
):
    """Look up physical page indices and 32-token in-page tile indices for two sub-tiles."""
    phys0 = cutlass.Int32(ldg32_nc(kv_idx_base + cutlass.Uint64(cutlass.Int64(p_page) << cutlass.Int64(2))))
    in0_tile = p_in_tile
    p1_in = p_in_tile + cutlass.Int32(1)
    p1_page = p_page
    if p1_in == page_bc_ratio:
        p1_in = cutlass.Int32(0)
        p1_page = p1_page + cutlass.Int32(1)
    phys1 = phys0
    in1_tile = p1_in
    if has_sub1 != cutlass.Int32(0):
        phys1 = cutlass.Int32(ldg32_nc(kv_idx_base + cutlass.Uint64(cutlass.Int64(p1_page) << cutlass.Int64(2))))
    return phys0, in0_tile, phys1, in1_tile


@cute.jit
def _advance_paged_cursor_4(
    p_page: cutlass.Int32,
    p_in_tile: cutlass.Int32,
    page_bc_ratio: cutlass.Int32,
):
    """Division-free advance of (page, in_tile) cursor by +4 chunks of 32 tokens (+128 tokens)."""
    pg = p_page
    it = p_in_tile
    if page_bc_ratio == cutlass.Int32(1):
        pg = pg + cutlass.Int32(4)
    elif page_bc_ratio == cutlass.Int32(2):
        pg = pg + cutlass.Int32(2)
    else:
        for _ in cutlass.range_constexpr(4):
            it = it + cutlass.Int32(1)
            if it == page_bc_ratio:
                it = cutlass.Int32(0)
                pg = pg + cutlass.Int32(1)
    return pg, it


@cute.jit
def _tma_load_k_paged_d256(
    tma_k,
    mK_tma: cute.Tensor,
    sK0_lo_g: cute.Tensor,
    sK0_hi_g: cute.Tensor,
    sK1_lo_g: cute.Tensor,
    sK1_hi_g: cute.Tensor,
    mbar_ptr,
    mbar_u32: cutlass.Uint32,
    phys0: cutlass.Int32,
    in0_tile: cutlass.Int32,
    phys1: cutlass.Int32,
    in1_tile: cutlass.Int32,
    h_kv: cutlass.Int32,
    has_sub1: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Issue 2 or 4 4D TMA (32x128 Swizzle<3,4,3>) copies for paged K[64, 256].
    Must be called warp-uniformly by all 32 lanes (cute.copy elects lane 0 via elect.sync -1).
    """
    if lane == cutlass.Int32(0):
        tx = cutlass.Uint32(8192)
        if has_sub1 != cutlass.Int32(0):
            tx = cutlass.Uint32(16384)
        mbarrier_arrive_expect_tx_u32(mbar_u32, tx)

    gK0_lo = cute.group_modes(
        cute.slice_(cute.local_tile(mK_tma, (32, 128, 1, 1), (in0_tile, cutlass.Int32(0), h_kv, phys0)), (None, None, 0, 0)),
        0, 2,
    )
    gK0_hi = cute.group_modes(
        cute.slice_(cute.local_tile(mK_tma, (32, 128, 1, 1), (in0_tile, cutlass.Int32(1), h_kv, phys0)), (None, None, 0, 0)),
        0, 2,
    )
    tKs0_lo, tKg0_lo = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK0_lo_g, gK0_lo)
    tKs0_hi, tKg0_hi = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK0_hi_g, gK0_hi)
    cute.copy(tma_k, tKg0_lo, tKs0_lo, tma_bar_ptr=mbar_ptr)
    cute.copy(tma_k, tKg0_hi, tKs0_hi, tma_bar_ptr=mbar_ptr)

    if has_sub1 != cutlass.Int32(0):
        gK1_lo = cute.group_modes(
            cute.slice_(cute.local_tile(mK_tma, (32, 128, 1, 1), (in1_tile, cutlass.Int32(0), h_kv, phys1)), (None, None, 0, 0)),
            0, 2,
        )
        gK1_hi = cute.group_modes(
            cute.slice_(cute.local_tile(mK_tma, (32, 128, 1, 1), (in1_tile, cutlass.Int32(1), h_kv, phys1)), (None, None, 0, 0)),
            0, 2,
        )
        tKs1_lo, tKg1_lo = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK1_lo_g, gK1_lo)
        tKs1_hi, tKg1_hi = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK1_hi_g, gK1_hi)
        cute.copy(tma_k, tKg1_lo, tKs1_lo, tma_bar_ptr=mbar_ptr)
        cute.copy(tma_k, tKg1_hi, tKs1_hi, tma_bar_ptr=mbar_ptr)


@cute.jit
def _tma_load_v_paged_d256(
    tma_v,
    mV_tma: cute.Tensor,
    sV0_lo_g: cute.Tensor,
    sV0_hi_g: cute.Tensor,
    sV1_lo_g: cute.Tensor,
    sV1_hi_g: cute.Tensor,
    mbar_ptr,
    mbar_u32: cutlass.Uint32,
    phys0: cutlass.Int32,
    in0_tile: cutlass.Int32,
    phys1: cutlass.Int32,
    in1_tile: cutlass.Int32,
    h_kv: cutlass.Int32,
    has_sub1: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Issue 2 or 4 4D TMA (128x32 Swizzle<1,4,3>) copies for paged V[256, 64].
    Must be called warp-uniformly by all 32 lanes (cute.copy elects lane 0 via elect.sync -1).
    """
    if lane == cutlass.Int32(0):
        tx = cutlass.Uint32(8192)
        if has_sub1 != cutlass.Int32(0):
            tx = cutlass.Uint32(16384)
        mbarrier_arrive_expect_tx_u32(mbar_u32, tx)

    gV0_lo = cute.group_modes(
        cute.slice_(cute.local_tile(mV_tma, (128, 32, 1, 1), (cutlass.Int32(0), in0_tile, h_kv, phys0)), (None, None, 0, 0)),
        0, 2,
    )
    gV0_hi = cute.group_modes(
        cute.slice_(cute.local_tile(mV_tma, (128, 32, 1, 1), (cutlass.Int32(1), in0_tile, h_kv, phys0)), (None, None, 0, 0)),
        0, 2,
    )
    tVs0_lo, tVg0_lo = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV0_lo_g, gV0_lo)
    tVs0_hi, tVg0_hi = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV0_hi_g, gV0_hi)
    cute.copy(tma_v, tVg0_lo, tVs0_lo, tma_bar_ptr=mbar_ptr)
    cute.copy(tma_v, tVg0_hi, tVs0_hi, tma_bar_ptr=mbar_ptr)

    if has_sub1 != cutlass.Int32(0):
        gV1_lo = cute.group_modes(
            cute.slice_(cute.local_tile(mV_tma, (128, 32, 1, 1), (cutlass.Int32(0), in1_tile, h_kv, phys1)), (None, None, 0, 0)),
            0, 2,
        )
        gV1_hi = cute.group_modes(
            cute.slice_(cute.local_tile(mV_tma, (128, 32, 1, 1), (cutlass.Int32(1), in1_tile, h_kv, phys1)), (None, None, 0, 0)),
            0, 2,
        )
        tVs1_lo, tVg1_lo = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV1_lo_g, gV1_lo)
        tVs1_hi, tVg1_hi = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV1_hi_g, gV1_hi)
        cute.copy(tma_v, tVg1_lo, tVs1_lo, tma_bar_ptr=mbar_ptr)
        cute.copy(tma_v, tVg1_hi, tVs1_hi, tma_bar_ptr=mbar_ptr)


@cute.jit
def _tma_load_k_paged_d256_fast32(
    tma_k,
    mK_tma: cute.Tensor,
    sK0_lo_g: cute.Tensor,
    sK0_hi_g: cute.Tensor,
    sK1_lo_g: cute.Tensor,
    sK1_hi_g: cute.Tensor,
    mbar_ptr,
    mbar_u32: cutlass.Uint32,
    phys0: cutlass.Int32,
    phys1: cutlass.Int32,
    has_sub1: cutlass.Int32,
    lane: cutlass.Int32,
):
    """3D TMA (32x128 Swizzle<3,4,3>) fast path for K_pool [num_pages, 32, 1, 256] (page_size=32, H_kv=1)."""
    if lane == cutlass.Int32(0):
        tx = cutlass.Uint32(8192)
        if has_sub1 != cutlass.Int32(0):
            tx = cutlass.Uint32(16384)
        mbarrier_arrive_expect_tx_u32(mbar_u32, tx)

    gK0_lo = cute.group_modes(
        cute.slice_(cute.local_tile(mK_tma, (32, 128, 1), (cutlass.Int32(0), cutlass.Int32(0), phys0)), (None, None, 0)),
        0, 2,
    )
    gK0_hi = cute.group_modes(
        cute.slice_(cute.local_tile(mK_tma, (32, 128, 1), (cutlass.Int32(0), cutlass.Int32(1), phys0)), (None, None, 0)),
        0, 2,
    )
    tKs0_lo, tKg0_lo = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK0_lo_g, gK0_lo)
    tKs0_hi, tKg0_hi = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK0_hi_g, gK0_hi)
    cute.copy(tma_k, tKg0_lo, tKs0_lo, tma_bar_ptr=mbar_ptr)
    cute.copy(tma_k, tKg0_hi, tKs0_hi, tma_bar_ptr=mbar_ptr)

    if has_sub1 != cutlass.Int32(0):
        gK1_lo = cute.group_modes(
            cute.slice_(cute.local_tile(mK_tma, (32, 128, 1), (cutlass.Int32(0), cutlass.Int32(0), phys1)), (None, None, 0)),
            0, 2,
        )
        gK1_hi = cute.group_modes(
            cute.slice_(cute.local_tile(mK_tma, (32, 128, 1), (cutlass.Int32(0), cutlass.Int32(1), phys1)), (None, None, 0)),
            0, 2,
        )
        tKs1_lo, tKg1_lo = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK1_lo_g, gK1_lo)
        tKs1_hi, tKg1_hi = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK1_hi_g, gK1_hi)
        cute.copy(tma_k, tKg1_lo, tKs1_lo, tma_bar_ptr=mbar_ptr)
        cute.copy(tma_k, tKg1_hi, tKs1_hi, tma_bar_ptr=mbar_ptr)


@cute.jit
def _tma_load_v_paged_d256_fast32(
    tma_v,
    mV_tma: cute.Tensor,
    sV0_g: cute.Tensor,
    sV1_g: cute.Tensor,
    mbar_ptr,
    mbar_u32: cutlass.Uint32,
    phys0: cutlass.Int32,
    phys1: cutlass.Int32,
    has_sub1: cutlass.Int32,
    lane: cutlass.Int32,
):
    """3D TMA (64x128 Swizzle<3,4,3>) fast path for V_pool [num_pages, 256, 1, 32]:
    loads an entire 8 KiB V page in 1 TMA call (2 TMAs & 128 row-beats instead of 4 TMAs & 512 row-beats!).
    """
    if lane == cutlass.Int32(0):
        tx = cutlass.Uint32(8192)
        if has_sub1 != cutlass.Int32(0):
            tx = cutlass.Uint32(16384)
        mbarrier_arrive_expect_tx_u32(mbar_u32, tx)

    gV0 = cute.group_modes(
        cute.slice_(cute.local_tile(mV_tma, (64, 128, 1), (cutlass.Int32(0), cutlass.Int32(0), phys0)), (None, None, 0)),
        0, 2,
    )
    tVs0, tVg0 = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV0_g, gV0)
    cute.copy(tma_v, tVg0, tVs0, tma_bar_ptr=mbar_ptr)

    if has_sub1 != cutlass.Int32(0):
        gV1 = cute.group_modes(
            cute.slice_(cute.local_tile(mV_tma, (64, 128, 1), (cutlass.Int32(0), cutlass.Int32(0), phys1)), (None, None, 0)),
            0, 2,
        )
        tVs1, tVg1 = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV1_g, gV1)
        cute.copy(tma_v, tVg1, tVs1, tma_bar_ptr=mbar_ptr)


@cute.jit
def _zero_v_subtile_tail_smem(
    sub_base: cutlass.Uint32,
    valid_sub: cutlass.Int32,
    wg_tid: cutlass.Int32,
    fast_ps32_h1: cutlass.Constexpr[int],
):
    """Zero out-of-range FP8 V tail bytes (col >= valid_sub) in SMEM (prevents 0.0 * 0x7F NaN)."""
    if cutlass.const_expr(fast_ps32_h1 == 1):
        # Layout: (64, 128) Swizzle<3,4,3>; row r holds 4 D-rows x 32 KV cols (8 x 16B chunks).
        r = wg_tid >> cutlass.Int32(1)
        k_half = wg_tid & cutlass.Int32(1)
        k0 = k_half << cutlass.Int32(4)
        m0 = _v_tail_mask_word(valid_sub - k0)
        m1 = _v_tail_mask_word(valid_sub - (k0 + cutlass.Int32(4)))
        m2 = _v_tail_mask_word(valid_sub - (k0 + cutlass.Int32(8)))
        m3 = _v_tail_mask_word(valid_sub - (k0 + cutlass.Int32(12)))
        r_sw = r & cutlass.Int32(7)
        row_base = sub_base + cutlass.Uint32(r << cutlass.Int32(7))
        for sub_d in cutlass.range_constexpr(4):
            c16 = (cutlass.Int32(sub_d) << cutlass.Int32(1)) | k_half
            a = row_base + cutlass.Uint32((c16 ^ r_sw) << cutlass.Int32(4))
            sts32(a, lds32(a) & m0)
            sts32(a + cutlass.Uint32(4), lds32(a + cutlass.Uint32(4)) & m1)
            sts32(a + cutlass.Uint32(8), lds32(a + cutlass.Uint32(8)) & m2)
            sts32(a + cutlass.Uint32(12), lds32(a + cutlass.Uint32(12)) & m3)
    else:
        # Layout: two (128, 32) Swizzle<1,4,3> slabs (lo: d=0..127, hi: d=128..255).
        r = wg_tid
        r_sw = (r >> cutlass.Int32(2)) & cutlass.Int32(1)
        for k_half in cutlass.range_constexpr(2):
            k0 = cutlass.Int32(k_half * 16)
            m0 = _v_tail_mask_word(valid_sub - k0)
            m1 = _v_tail_mask_word(valid_sub - (k0 + cutlass.Int32(4)))
            m2 = _v_tail_mask_word(valid_sub - (k0 + cutlass.Int32(8)))
            m3 = _v_tail_mask_word(valid_sub - (k0 + cutlass.Int32(12)))
            off = cutlass.Uint32((r << cutlass.Int32(5)) + ((cutlass.Int32(k_half) ^ r_sw) << cutlass.Int32(4)))
            for slab in cutlass.range_constexpr(2):
                a = sub_base + cutlass.Uint32(slab * 4096) + off
                sts32(a, lds32(a) & m0)
                sts32(a + cutlass.Uint32(4), lds32(a + cutlass.Uint32(4)) & m1)
                sts32(a + cutlass.Uint32(8), lds32(a + cutlass.Uint32(8)) & m2)
                sts32(a + cutlass.Uint32(12), lds32(a + cutlass.Uint32(12)) & m3)


@cute.kernel
def _mxfp8_attn_paged_d256_kernel(
    tma_k,
    mK_tma: cute.Tensor,
    tma_v,
    mV_tma: cute.Tensor,
    sK_atom: cute.ComposedLayout,
    sV_atom: cute.ComposedLayout,
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    qo_indptr: cute.Tensor,
    paged_kv_indices: cute.Tensor,
    paged_kv_indptr: cute.Tensor,
    paged_kv_last_page_len: cute.Tensor,
    work_units: cute.Tensor,
    O_u32: cute.Tensor,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    pdl: cutlass.Int32,
    fast_ps32_h1: cutlass.Constexpr[int],
):
    """SM120 D=256 Round-4 4D-TMA paged-prefill fat-CTA kernel: 8 warps (2 WGs x 4M, strided Split-KV),
    Br=64, Bc=64, alternating K/V single-buffer 4D TMA pipeline over paged KV pools (82 KiB SMEM, 1 CTA/SM),
    Warp-0-only page-table lookup + TMA, Issue #11 compliant fences, 2-phase interleaved Softmax+PV,
    WG0/WG1 ping-pong stagger, and coalesced 128-bit streaming O epilogue.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    wg = tidx >> cutlass.Int32(7)
    wg_tid = tidx & cutlass.Int32(127)
    warp = wg_tid >> cutlass.Int32(5)
    lane = wg_tid & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)
    wg_bar = wg + cutlass.Int32(1)

    # 82 KiB SMEM: 16 KiB s_Q + 2 x (16 KiB s_K + 16 KiB s_V) + 4 mbarriers + 1 KiB s_ml.
    smem = cutlass.utils.SmemAllocator()
    s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_BR * 256,)), byte_alignment=1024)
    s_K0_0_lo = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K0_0_hi = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K0_1_lo = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K0_1_hi = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    if cutlass.const_expr(fast_ps32_h1 == 1):
        s_V0_0 = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
        s_V0_1 = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    else:
        s_V0_0_lo = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
        s_V0_0_hi = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
        s_V0_1_lo = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
        s_V0_1_hi = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_K1_0_lo = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K1_0_hi = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K1_1_lo = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K1_1_hi = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    if cutlass.const_expr(fast_ps32_h1 == 1):
        s_V1_0 = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
        s_V1_1 = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    else:
        s_V1_0_lo = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
        s_V1_0_hi = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
        s_V1_1_lo = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
        s_V1_1_hi = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_mbar = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((4,)), byte_alignment=128)
    s_ml = smem.allocate_tensor(cutlass.Float32, cute.make_layout((256,)), byte_alignment=128)

    s_K0_0_lo_g = cute.group_modes(s_K0_0_lo, 0, 2)
    s_K0_0_hi_g = cute.group_modes(s_K0_0_hi, 0, 2)
    s_K0_1_lo_g = cute.group_modes(s_K0_1_lo, 0, 2)
    s_K0_1_hi_g = cute.group_modes(s_K0_1_hi, 0, 2)
    s_K1_0_lo_g = cute.group_modes(s_K1_0_lo, 0, 2)
    s_K1_0_hi_g = cute.group_modes(s_K1_0_hi, 0, 2)
    s_K1_1_lo_g = cute.group_modes(s_K1_1_lo, 0, 2)
    s_K1_1_hi_g = cute.group_modes(s_K1_1_hi, 0, 2)
    if cutlass.const_expr(fast_ps32_h1 == 1):
        s_V0_0_g = cute.group_modes(s_V0_0, 0, 2)
        s_V0_1_g = cute.group_modes(s_V0_1, 0, 2)
        s_V1_0_g = cute.group_modes(s_V1_0, 0, 2)
        s_V1_1_g = cute.group_modes(s_V1_1, 0, 2)
    else:
        s_V0_0_lo_g = cute.group_modes(s_V0_0_lo, 0, 2)
        s_V0_0_hi_g = cute.group_modes(s_V0_0_hi, 0, 2)
        s_V0_1_lo_g = cute.group_modes(s_V0_1_lo, 0, 2)
        s_V0_1_hi_g = cute.group_modes(s_V0_1_hi, 0, 2)
        s_V1_0_lo_g = cute.group_modes(s_V1_0_lo, 0, 2)
        s_V1_0_hi_g = cute.group_modes(s_V1_0_hi, 0, 2)
        s_V1_1_lo_g = cute.group_modes(s_V1_1_lo, 0, 2)
        s_V1_1_hi_g = cute.group_modes(s_V1_1_hi, 0, 2)

    s_Q_base = cutlass.Uint32(s_Q.iterator.toint())
    s_KV_base = cutlass.Uint32(s_K0_0_lo.iterator.toint())
    s_ml_base = cutlass.Uint32(s_ml.iterator.toint())
    wg_k_base = s_KV_base + cutlass.Uint32(wg << cutlass.Int32(15))
    wg_v_base = wg_k_base + cutlass.Uint32(16384)

    mbar_base = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_k0_u32 = mbar_base
    mbar_v0_u32 = mbar_base + cutlass.Uint32(8)
    mbar_k1_u32 = mbar_base + cutlass.Uint32(16)
    mbar_v1_u32 = mbar_base + cutlass.Uint32(24)
    my_mbar_k = mbar_base + cutlass.Uint32(wg << cutlass.Int32(4))
    my_mbar_v = my_mbar_k + cutlass.Uint32(8)

    # Loop-invariant ldmatrix.x4 coordinates:
    # - K uses Swizzle<3,4,3> on (32, 128) (four 4 KiB slabs: sub0 lo/hi, sub1 lo/hi)
    # - V uses Swizzle<3,4,3> on (64, 128) when fast_ps32_h1==1, or Swizzle<1,4,3> on (128, 32) otherwise (0 bank conflicts!)
    # - Q uses _swizzle_off(r, c, 256)
    b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    k_c16 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_r16 & cutlass.Int32(7))
    k_base0 = (b_r16 << cutlass.Int32(7)) + (k_c16 << cutlass.Int32(4))
    if cutlass.const_expr(fast_ps32_h1 == 1):
        v_r4 = b_r16 >> cutlass.Int32(2)
        v_c16 = (((b_r16 & cutlass.Int32(3)) << cutlass.Int32(1)) | ((lane >> cutlass.Int32(3)) & cutlass.Int32(1))) ^ v_r4
        v_base0 = (v_r4 << cutlass.Int32(7)) + (v_c16 << cutlass.Int32(4))
    else:
        v_c16 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_r16 >> cutlass.Int32(2)) & cutlass.Int32(1))
        v_base0 = (b_r16 << cutlass.Int32(5)) + (v_c16 << cutlass.Int32(4))
    q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    q_ldm_base0 = cutlass.Uint32(_swizzle_off(q_ldm_row, lane & cutlass.Int32(16), 256))

    # Cooperative 256-thread ragged Q load coordinates (16 rows/iter x 4 iters = 16 KiB)
    qr0 = tidx >> cutlass.Int32(4)
    qc0 = (tidx & cutlass.Int32(15)) << cutlass.Int32(4)
    q_dst0 = s_Q_base + cutlass.Uint32(_swizzle_off(qr0, qc0, 256))

    page_bc_ratio = page_size >> cutlass.Int32(5)

    Q_gmem_base = cutlass.Uint64(Q_u32.iterator.toint())
    Qs_gmem_base = cutlass.Uint64(Qs_u8.iterator.toint())
    Ksc_gmem_base = cutlass.Uint64(K_chan_scale_u8.iterator.toint())
    kv_indices_gmem = cutlass.Uint64(paged_kv_indices.iterator.toint())

    gqa_group = num_q_heads // num_kv_heads
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    eff_scale_log2 = softmax_scale_log2
    if softmax_scale_log2 == cutlass.Float32(0.0):
        eff_scale_log2 = cutlass.Float32(1.0)

    s_frag = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(4, 1)), cutlass.Float32)
    pv_acc = cute.make_rmem_tensor(cute.make_layout((32, 4), stride=(4, 1)), cutlass.Float32)

    wu = bidx
    while wu < total_work:
        if tidx == cutlass.Int32(0):
            mbarrier_init_u32(mbar_k0_u32, cutlass.Int32(1))
            mbarrier_init_u32(mbar_v0_u32, cutlass.Int32(1))
            mbarrier_init_u32(mbar_k1_u32, cutlass.Int32(1))
            mbarrier_init_u32(mbar_v1_u32, cutlass.Int32(1))
            fence_mbarrier_init_release()
        cute.arch.barrier()
        fence_proxy_async_cta()

        wu_eff = wu
        if causal != cutlass.Int32(0):
            wu_eff = (total_work - cutlass.Int32(1)) - wu
        wu3 = wu_eff * cutlass.Int32(3)
        b = work_units[wu3]
        h = work_units[wu3 + cutlass.Int32(1)]
        q_tile_b = work_units[wu3 + cutlass.Int32(2)]
        h_kv = h // gqa_group

        q_lo = qo_indptr[b]
        q_hi = qo_indptr[b + cutlass.Int32(1)]
        q_seq_len = q_hi - q_lo

        kv_page_lo = paged_kv_indptr[b]
        kv_page_hi = paged_kv_indptr[b + cutlass.Int32(1)]
        kv_n_pages = kv_page_hi - kv_page_lo
        kv_last_len = paged_kv_last_page_len[b]
        kv_seq_len = cutlass.Int32(0)
        if kv_n_pages > cutlass.Int32(0):
            kv_seq_len = (kv_n_pages - cutlass.Int32(1)) * page_size + kv_last_len
        kv_offset_history = kv_seq_len - q_seq_len

        q_cta_base_b = q_tile_b << cutlass.Int32(6)
        q_row_base_b = q_cta_base_b + (warp << cutlass.Int32(4))
        q_row_lo_b = q_row_base_b + row
        q_row_hi_b = q_row_lo_b + cutlass.Int32(8)

        # Cooperative 256-thread ragged Q load (4 cp.async/thread!)
        q_byte_stride = cutlass.Int64(num_q_heads) * cutlass.Int64(256)
        q_src_p = Q_gmem_base + cutlass.Uint64(
            cutlass.Int64(q_lo + q_cta_base_b + qr0) * q_byte_stride + cutlass.Int64((h << cutlass.Int32(8)) + qc0)
        )
        q_src_step = cutlass.Uint64(cutlass.Int64(16) * q_byte_stride)
        q_dst_p = q_dst0
        for qi in cutlass.range_constexpr(4):
            qr = qr0 + cutlass.Int32(qi * 16)
            if q_cta_base_b + qr < q_seq_len:
                _cp_async_cg_16_u32(q_dst_p, q_src_p)
            else:
                _zero_shared_16_u32(q_dst_p)
            q_dst_p = q_dst_p + cutlass.Uint32(4096)
            q_src_p = q_src_p + q_src_step
        cute.arch.cp_async_commit_group()

        # Per-row exact Q UE8M0 scales
        qs0 = cutlass.Uint32(0x7F7F7F7F)
        qs1 = cutlass.Uint32(0x7F7F7F7F)
        q_row_sa_b = q_row_base_b + row + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        if q_row_sa_b < q_seq_len:
            qs_tile = (q_lo + q_row_sa_b) >> cutlass.Int32(4)
            Qs_addr = Qs_gmem_base + cutlass.Uint64(
                (cutlass.Int64(qs_tile) * cutlass.Int64(num_q_heads) + cutlass.Int64(h)) << cutlass.Int64(3)
            )
            qs0 = ldg32_nc(Qs_addr)
            qs1 = ldg32_nc(Qs_addr + cutlass.Uint64(4))

        # Global K channel scales (UE8M0, loaded ONCE per work-unit!)
        Ksc_addr = Ksc_gmem_base + cutlass.Uint64(cutlass.Int64(h_kv) << cutlass.Int64(3))
        ks0 = ldg32_nc(Ksc_addr)
        ks1 = ldg32_nc(Ksc_addr + cutlass.Uint64(4))

        kv_idx_base = kv_indices_gmem + cutlass.Uint64(cutlass.Int64(kv_page_lo) << cutlass.Int64(2))

        # Unified per-row inclusive max KV column limit + warp-uniform interior-tile bound
        k_max_lo = kv_seq_len - cutlass.Int32(1)
        k_max_hi = kv_seq_len - cutlass.Int32(1)
        k_max_warp_min = kv_seq_len - cutlass.Int32(1)
        if causal != cutlass.Int32(0):
            q_abs_lo = kv_offset_history + q_row_lo_b
            q_abs_hi = kv_offset_history + q_row_hi_b
            q_abs_warp0 = kv_offset_history + q_row_base_b
            if q_abs_lo < k_max_lo:
                k_max_lo = q_abs_lo
            if q_abs_hi < k_max_hi:
                k_max_hi = q_abs_hi
            if q_abs_warp0 < k_max_warp_min:
                k_max_warp_min = q_abs_warp0
        if q_row_lo_b >= q_seq_len:
            k_max_lo = cutlass.Int32(-1)
        if q_row_hi_b >= q_seq_len:
            k_max_hi = cutlass.Int32(-1)
        if q_row_base_b + cutlass.Int32(15) >= q_seq_len:
            k_max_warp_min = cutlass.Int32(-1)

        n_kv32 = cutlass.Int32(0)
        if kv_seq_len > cutlass.Int32(0):
            n_kv32 = (kv_seq_len + cutlass.Int32(31)) >> cutlass.Int32(5)
        if causal != cutlass.Int32(0):
            q_row_max_global = kv_offset_history + q_cta_base_b + cutlass.Int32(_BR - 1)
            if q_row_max_global < cutlass.Int32(0):
                n_kv32 = cutlass.Int32(0)
            else:
                n_eff32 = (q_row_max_global >> cutlass.Int32(5)) + cutlass.Int32(1)
                if n_eff32 < n_kv32:
                    n_kv32 = n_eff32

        n_kv64 = (n_kv32 + cutlass.Int32(1)) >> cutlass.Int32(1)
        wg_tiles = cutlass.Int32(0)
        if n_kv64 > wg:
            wg_tiles = (n_kv64 + cutlass.Int32(1) - wg) >> cutlass.Int32(1)

        # Warp-0-only prologue page lookup + TMA for K[wg] (overlaps with s_Q load & pv_acc zeroing!)
        pf_page = cutlass.Int32(0)
        pf_in_tile = cutlass.Int32(0)
        cur_phys0 = cutlass.Int32(0)
        cur_in0_tile = cutlass.Int32(0)
        cur_phys1 = cutlass.Int32(0)
        cur_in1_tile = cutlass.Int32(0)
        if wg_tiles > cutlass.Int32(0):
            if warp == cutlass.Int32(0):
                t32_0 = wg << cutlass.Int32(1)
                has_sub1_0 = cutlass.Int32(0)
                if t32_0 + cutlass.Int32(1) < n_kv32:
                    has_sub1_0 = cutlass.Int32(1)
                if cutlass.const_expr(fast_ps32_h1 == 1):
                    pf_page = t32_0
                    cur_phys0 = cutlass.Int32(ldg32_nc(kv_idx_base + cutlass.Uint64(cutlass.Int64(pf_page) << cutlass.Int64(2))))
                    if has_sub1_0 != cutlass.Int32(0):
                        cur_phys1 = cutlass.Int32(
                            ldg32_nc(kv_idx_base + cutlass.Uint64(cutlass.Int64(pf_page + cutlass.Int32(1)) << cutlass.Int64(2)))
                        )
                    if wg == cutlass.Int32(0):
                        _tma_load_k_paged_d256_fast32(
                            tma_k, mK_tma,
                            s_K0_0_lo_g, s_K0_0_hi_g, s_K0_1_lo_g, s_K0_1_hi_g,
                            s_mbar.iterator, mbar_k0_u32,
                            cur_phys0, cur_phys1, has_sub1_0, lane,
                        )
                    else:
                        _tma_load_k_paged_d256_fast32(
                            tma_k, mK_tma,
                            s_K1_0_lo_g, s_K1_0_hi_g, s_K1_1_lo_g, s_K1_1_hi_g,
                            s_mbar.iterator + 2, mbar_k1_u32,
                            cur_phys0, cur_phys1, has_sub1_0, lane,
                        )
                    pf_page = pf_page + cutlass.Int32(4)
                else:
                    pf_page = t32_0 // page_bc_ratio
                    pf_in_tile = t32_0 - pf_page * page_bc_ratio
                    cur_phys0, cur_in0_tile, cur_phys1, cur_in1_tile = _lookup_paged_pair_tile(
                        kv_idx_base, pf_page, pf_in_tile, page_bc_ratio, has_sub1_0
                    )
                    if wg == cutlass.Int32(0):
                        _tma_load_k_paged_d256(
                            tma_k, mK_tma,
                            s_K0_0_lo_g, s_K0_0_hi_g, s_K0_1_lo_g, s_K0_1_hi_g,
                            s_mbar.iterator, mbar_k0_u32,
                            cur_phys0, cur_in0_tile, cur_phys1, cur_in1_tile, h_kv, has_sub1_0, lane,
                        )
                    else:
                        _tma_load_k_paged_d256(
                            tma_k, mK_tma,
                            s_K1_0_lo_g, s_K1_0_hi_g, s_K1_1_lo_g, s_K1_1_hi_g,
                            s_mbar.iterator + 2, mbar_k1_u32,
                            cur_phys0, cur_in0_tile, cur_phys1, cur_in1_tile, h_kv, has_sub1_0, lane,
                        )
                    pf_page, pf_in_tile = _advance_paged_cursor_4(pf_page, pf_in_tile, page_bc_ratio)

        m_lo = neg_inf
        m_hi = neg_inf
        l_lo = cutlass.Float32(0.0)
        l_hi = cutlass.Float32(0.0)
        for nt in cutlass.range_constexpr(32):
            pv_acc[nt, 0] = cutlass.Float32(0.0)
            pv_acc[nt, 1] = cutlass.Float32(0.0)
            pv_acc[nt, 2] = cutlass.Float32(0.0)
            pv_acc[nt, 3] = cutlass.Float32(0.0)

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if wg_tiles > cutlass.Int32(0):
            mbarrier_wait_u32(my_mbar_k, cutlass.Int32(0))

        # One-shot half-tile ping-pong stagger: WG1 starts QK right as WG0 enters Softmax!
        if n_kv64 >= cutlass.Int32(2):
            if wg == cutlass.Int32(1):
                _bar_sync_3_256()

        k_phase = cutlass.Int32(1)
        v_phase = cutlass.Int32(0)
        my_it = cutlass.Int32(0)
        t64 = wg
        while my_it < wg_tiles:
            t32 = t64 << cutlass.Int32(1)
            has_sub1 = cutlass.Int32(0)
            if t32 + cutlass.Int32(1) < n_kv32:
                has_sub1 = cutlass.Int32(1)

            # 1. Warp-0-only TMA for V[t64] using cached page indices -> ZERO duplicate page reads!
            if warp == cutlass.Int32(0):
                if cutlass.const_expr(fast_ps32_h1 == 1):
                    if wg == cutlass.Int32(0):
                        _tma_load_v_paged_d256_fast32(
                            tma_v, mV_tma,
                            s_V0_0_g, s_V0_1_g,
                            s_mbar.iterator + 1, mbar_v0_u32,
                            cur_phys0, cur_phys1, has_sub1, lane,
                        )
                    else:
                        _tma_load_v_paged_d256_fast32(
                            tma_v, mV_tma,
                            s_V1_0_g, s_V1_1_g,
                            s_mbar.iterator + 3, mbar_v1_u32,
                            cur_phys0, cur_phys1, has_sub1, lane,
                        )
                else:
                    if wg == cutlass.Int32(0):
                        _tma_load_v_paged_d256(
                            tma_v, mV_tma,
                            s_V0_0_lo_g, s_V0_0_hi_g, s_V0_1_lo_g, s_V0_1_hi_g,
                            s_mbar.iterator + 1, mbar_v0_u32,
                            cur_phys0, cur_in0_tile, cur_phys1, cur_in1_tile, h_kv, has_sub1, lane,
                        )
                    else:
                        _tma_load_v_paged_d256(
                            tma_v, mV_tma,
                            s_V1_0_lo_g, s_V1_0_hi_g, s_V1_1_lo_g, s_V1_1_hi_g,
                            s_mbar.iterator + 3, mbar_v1_u32,
                            cur_phys0, cur_in0_tile, cur_phys1, cur_in1_tile, h_kv, has_sub1, lane,
                        )

            # 1.5 Pre-issue next tile's Warp-0 page lookup BEFORE QK -> hides 100% behind 64 QK QMMAs (1024 cyc)!
            has_next = cutlass.Int32(0)
            next_has_sub1 = cutlass.Int32(0)
            if my_it + cutlass.Int32(1) < wg_tiles:
                has_next = cutlass.Int32(1)
                if t32 + cutlass.Int32(5) < n_kv32:
                    next_has_sub1 = cutlass.Int32(1)
                if warp == cutlass.Int32(0):
                    if cutlass.const_expr(fast_ps32_h1 == 1):
                        cur_phys0 = cutlass.Int32(ldg32_nc(kv_idx_base + cutlass.Uint64(cutlass.Int64(pf_page) << cutlass.Int64(2))))
                        if next_has_sub1 != cutlass.Int32(0):
                            cur_phys1 = cutlass.Int32(
                                ldg32_nc(kv_idx_base + cutlass.Uint64(cutlass.Int64(pf_page + cutlass.Int32(1)) << cutlass.Int64(2)))
                            )
                        pf_page = pf_page + cutlass.Int32(4)
                    else:
                        cur_phys0, cur_in0_tile, cur_phys1, cur_in1_tile = _lookup_paged_pair_tile(
                            kv_idx_base, pf_page, pf_in_tile, page_bc_ratio, next_has_sub1
                        )
                        pf_page, pf_in_tile = _advance_paged_cursor_4(pf_page, pf_in_tile, page_bc_ratio)

            # 2. QK (OUTER-kb, INNER-np=0..3: K in four 4 KiB Swizzle<3,4,3> slabs!)
            q_cur = _live_u32(s_Q_base + q_ldm_base0)
            k_cur = _live_u32(wg_k_base + cutlass.Uint32(k_base0))
            for kb in cutlass.range_constexpr(8):
                q_off_kb = (q_cur ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 128)
                qa0, qa1, qa2, qa3 = ldmatrix_x4(q_off_kb)
                k_off_kb = (k_cur ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 4096)
                qsw = qs0 if kb < 4 else qs1
                ksw = ks0 if kb < 4 else ks1
                for np in cutlass.range_constexpr(4):
                    b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32((np >> 1) * 8192 + (np & 1) * 2048))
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

            if my_it == cutlass.Int32(0):
                if wg == cutlass.Int32(0):
                    if n_kv64 >= cutlass.Int32(2):
                        _bar_arrive_3_256()

            # 3. Release s_K (Issue #11 fence + WG barrier) & immediately fire K[t64+2] TMA (page lookup already done!)
            if has_next != cutlass.Int32(0):
                fence_proxy_async_cta()
                _wg_barrier_128(wg_bar)
                if warp == cutlass.Int32(0):
                    if cutlass.const_expr(fast_ps32_h1 == 1):
                        if wg == cutlass.Int32(0):
                            _tma_load_k_paged_d256_fast32(
                                tma_k, mK_tma,
                                s_K0_0_lo_g, s_K0_0_hi_g, s_K0_1_lo_g, s_K0_1_hi_g,
                                s_mbar.iterator, mbar_k0_u32,
                                cur_phys0, cur_phys1, next_has_sub1, lane,
                            )
                        else:
                            _tma_load_k_paged_d256_fast32(
                                tma_k, mK_tma,
                                s_K1_0_lo_g, s_K1_0_hi_g, s_K1_1_lo_g, s_K1_1_hi_g,
                                s_mbar.iterator + 2, mbar_k1_u32,
                                cur_phys0, cur_phys1, next_has_sub1, lane,
                            )
                    else:
                        if wg == cutlass.Int32(0):
                            _tma_load_k_paged_d256(
                                tma_k, mK_tma,
                                s_K0_0_lo_g, s_K0_0_hi_g, s_K0_1_lo_g, s_K0_1_hi_g,
                                s_mbar.iterator, mbar_k0_u32,
                                cur_phys0, cur_in0_tile, cur_phys1, cur_in1_tile, h_kv, next_has_sub1, lane,
                            )
                        else:
                            _tma_load_k_paged_d256(
                                tma_k, mK_tma,
                                s_K1_0_lo_g, s_K1_0_hi_g, s_K1_1_lo_g, s_K1_1_hi_g,
                                s_mbar.iterator + 2, mbar_k1_u32,
                                cur_phys0, cur_in0_tile, cur_phys1, cur_in1_tile, h_kv, next_has_sub1, lane,
                            )

            # 3. True warp-uniform branch skip of mask comparisons on all interior KV tiles
            kv_col_start = t64 << cutlass.Int32(6)
            if _warp_any_gt(kv_col_start + cutlass.Int32(63), k_max_warp_min) != cutlass.Int32(0):
                _no_ifcvt_fence()
                kc_base = kv_col_start + (tid_g << cutlass.Int32(1))
                for nt in cutlass.range_constexpr(8):
                    kc0 = kc_base + cutlass.Int32(nt * 8)
                    kc1 = kc0 + cutlass.Int32(1)
                    if kc0 > k_max_lo:
                        s_frag[nt, 0] = neg_inf
                    if kc1 > k_max_lo:
                        s_frag[nt, 1] = neg_inf
                    if kc0 > k_max_hi:
                        s_frag[nt, 2] = neg_inf
                    if kc1 > k_max_hi:
                        s_frag[nt, 3] = neg_inf

            if softmax_scale_log2 == cutlass.Float32(0.0):
                for nt in cutlass.range_constexpr(8):
                    for j in cutlass.range_constexpr(4):
                        if s_frag[nt, j] != neg_inf:
                            s_frag[nt, j] = mul_rn_f32(s_frag[nt, j], cutlass.Float32(0.0))

            # 4. Online softmax max reduction + alpha + warp-uniform pv_acc rescale skip
            lmax_lo = neg_inf
            lmax_hi = neg_inf
            for nt in cutlass.range_constexpr(8):
                lmax_lo = fmax_f32(lmax_lo, fmax_f32(s_frag[nt, 0], s_frag[nt, 1]))
                lmax_hi = fmax_f32(lmax_hi, fmax_f32(s_frag[nt, 2], s_frag[nt, 3]))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(2)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(2)))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(1)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(1)))

            # Lazy-rescale with exact FP8 headroom: 2^(8.0 + 0.50) = 362.0 < 448.0 (zero FP8 saturation!).
            # Skips BOTH alpha ex2s AND all 128 pv_acc FMULs whenever (lmax - m) * eff_scale_log2 <= 0.50.
            if m_lo == neg_inf:
                m_lo = lmax_lo
            if m_hi == neg_inf:
                m_hi = lmax_hi

            d_lo = (lmax_lo - m_lo) * eff_scale_log2
            d_hi = (lmax_hi - m_hi) * eff_scale_log2
            if _warp_any_gt_050_pair(d_lo, d_hi) != cutlass.Int32(0):
                _no_ifcvt_fence()
                alpha_lo = cutlass.Float32(1.0)
                if d_lo > cutlass.Float32(0.50):
                    alpha_lo = ex2_approx_f32(cutlass.Float32(0.0) - d_lo)
                    m_lo = lmax_lo
                alpha_hi = cutlass.Float32(1.0)
                if d_hi > cutlass.Float32(0.50):
                    alpha_hi = ex2_approx_f32(cutlass.Float32(0.0) - d_hi)
                    m_hi = lmax_hi
                l_lo = l_lo * alpha_lo
                l_hi = l_hi * alpha_hi
                for nt in cutlass.range_constexpr(32):
                    pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                    pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

            # Unfolded (s - m) * eff_scale_log2 + 8.0 avoids R2-C1 FP32 cancellation at huge |m| & scale=0 NaNs (R4-C3b)
            neg_m_lo = cutlass.Float32(0.0)
            if m_lo != neg_inf:
                neg_m_lo = cutlass.Float32(0.0) - m_lo
            neg_m_hi = cutlass.Float32(0.0)
            if m_hi != neg_inf:
                neg_m_hi = cutlass.Float32(0.0) - m_hi
            p_bias = cutlass.Float32(_P_EXP_BIAS_F32)

            # 5. Softmax Phase 1 (kb=0: nt=0..3) directly preceding mbarrier_wait_v so ptxas hoists TRYWAIT into MUFU.EX2!
            d00, d01 = add_rn_f32x2(s_frag[0, 0], s_frag[0, 1], neg_m_lo, neg_m_lo)
            d02, d03 = add_rn_f32x2(s_frag[0, 2], s_frag[0, 3], neg_m_hi, neg_m_hi)
            e00, e01 = fma_rn_f32x2(d00, d01, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e02, e03 = fma_rn_f32x2(d02, d03, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p00 = ex2_approx_f32(e00)
            p01 = ex2_approx_f32(e01)
            p02 = ex2_approx_f32(e02)
            p03 = ex2_approx_f32(e03)

            d10, d11 = add_rn_f32x2(s_frag[1, 0], s_frag[1, 1], neg_m_lo, neg_m_lo)
            d12, d13 = add_rn_f32x2(s_frag[1, 2], s_frag[1, 3], neg_m_hi, neg_m_hi)
            e10, e11 = fma_rn_f32x2(d10, d11, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e12, e13 = fma_rn_f32x2(d12, d13, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p10 = ex2_approx_f32(e10)
            p11 = ex2_approx_f32(e11)
            p12 = ex2_approx_f32(e12)
            p13 = ex2_approx_f32(e13)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(p00, p01, p10, p11)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(p02, p03, p12, p13)
            u01_lo = fp8x4_from_floats(p00, p01, p10, p11)
            u01_hi = fp8x4_from_floats(p02, p03, p12, p13)

            d20, d21 = add_rn_f32x2(s_frag[2, 0], s_frag[2, 1], neg_m_lo, neg_m_lo)
            d22, d23 = add_rn_f32x2(s_frag[2, 2], s_frag[2, 3], neg_m_hi, neg_m_hi)
            e20, e21 = fma_rn_f32x2(d20, d21, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e22, e23 = fma_rn_f32x2(d22, d23, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p20 = ex2_approx_f32(e20)
            p21 = ex2_approx_f32(e21)
            p22 = ex2_approx_f32(e22)
            p23 = ex2_approx_f32(e23)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p20, p21)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p22, p23)

            d30, d31 = add_rn_f32x2(s_frag[3, 0], s_frag[3, 1], neg_m_lo, neg_m_lo)
            d32, d33 = add_rn_f32x2(s_frag[3, 2], s_frag[3, 3], neg_m_hi, neg_m_hi)
            e30, e31 = fma_rn_f32x2(d30, d31, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            e32, e33 = fma_rn_f32x2(d32, d33, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
            p30 = ex2_approx_f32(e30)
            p31 = ex2_approx_f32(e31)
            p32 = ex2_approx_f32(e32)
            p33 = ex2_approx_f32(e33)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p30, p31)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p32, p33)
            u23_lo = fp8x4_from_floats(p20, p21, p30, p31)
            u23_hi = fp8x4_from_floats(p22, p23, p32, p33)

            a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)

            # 6. Wait for V[t64] TMA (zero CTA barrier needed — mbarrier orders async->generic!)
            mbarrier_wait_u32(my_mbar_v, v_phase)
            v_phase = v_phase ^ cutlass.Int32(1)

            # Cold-only tail V sanitization (R4-C3b): zero out-of-range V_pool tail bytes in SMEM
            # only on the final partial tile (kv_col_start + 64 > kv_seq_len) -> 0% cost on full pages.
            if kv_col_start + cutlass.Int32(64) > kv_seq_len:
                _no_ifcvt_fence()
                valid_sub0 = kv_seq_len - kv_col_start
                if valid_sub0 < cutlass.Int32(32):
                    _zero_v_subtile_tail_smem(wg_v_base, valid_sub0, wg_tid, fast_ps32_h1)
                if has_sub1 != cutlass.Int32(0):
                    valid_sub1 = valid_sub0 - cutlass.Int32(32)
                    if valid_sub1 < cutlass.Int32(32):
                        _zero_v_subtile_tail_smem(wg_v_base + cutlass.Uint32(8192), valid_sub1, wg_tid, fast_ps32_h1)
                _wg_barrier_128(wg_bar)

            # 7. PV kb=0 (full-rate MXFP8 MMA with unit UE8M0 scale 0x7F = 1.0 -> 2x RTX 5090 TC rate!) interleaved with Softmax kb=1
            unit_sf = cutlass.Uint32(0x7F7F7F7F)
            u01_lo1 = cutlass.Uint32(0)
            u01_hi1 = cutlass.Uint32(0)
            u23_lo1 = cutlass.Uint32(0)
            u23_hi1 = cutlass.Uint32(0)
            v_kb0 = wg_v_base + cutlass.Uint32(v_base0)
            v_kb0_odd = v_kb0 ^ cutlass.Uint32(64)
            for np in cutlass.range_constexpr(16):
                if cutlass.const_expr(fast_ps32_h1 == 1 and (np & 1) == 1):
                    b00, b01, b10, b11 = ldmatrix_x4(v_kb0_odd + cutlass.Uint32(np * 512))
                else:
                    b00, b01, b10, b11 = ldmatrix_x4(v_kb0 + cutlass.Uint32(np * 512))
                p_nt0 = np * 2
                p_nt1 = p_nt0 + 1
                pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                    a0, a1, a2, a3,
                    b00, b01,
                    unit_sf, unit_sf,
                    0, 0,
                )
                pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                    a0, a1, a2, a3,
                    b10, b11,
                    unit_sf, unit_sf,
                    0, 0,
                )
                if cutlass.const_expr(np == 0):
                    d40, d41 = add_rn_f32x2(s_frag[4, 0], s_frag[4, 1], neg_m_lo, neg_m_lo)
                    d42, d43 = add_rn_f32x2(s_frag[4, 2], s_frag[4, 3], neg_m_hi, neg_m_hi)
                    e40, e41 = fma_rn_f32x2(d40, d41, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    e42, e43 = fma_rn_f32x2(d42, d43, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    p40 = _ex2_approx_f32_ord(e40)
                    p41 = _ex2_approx_f32_ord(e41)
                    p42 = _ex2_approx_f32_ord(e42)
                    p43 = _ex2_approx_f32_ord(e43)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p40, p41)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p42, p43)
                    d50, d51 = add_rn_f32x2(s_frag[5, 0], s_frag[5, 1], neg_m_lo, neg_m_lo)
                    d52, d53 = add_rn_f32x2(s_frag[5, 2], s_frag[5, 3], neg_m_hi, neg_m_hi)
                    e50, e51 = fma_rn_f32x2(d50, d51, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    e52, e53 = fma_rn_f32x2(d52, d53, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    p50 = _ex2_approx_f32_ord(e50)
                    p51 = _ex2_approx_f32_ord(e51)
                    p52 = _ex2_approx_f32_ord(e52)
                    p53 = _ex2_approx_f32_ord(e53)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p50, p51)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p52, p53)
                    u01_lo1 = _fp8x4_from_floats_ord(p40, p41, p50, p51)
                    u01_hi1 = _fp8x4_from_floats_ord(p42, p43, p52, p53)
                if cutlass.const_expr(np == 5):
                    d60, d61 = add_rn_f32x2(s_frag[6, 0], s_frag[6, 1], neg_m_lo, neg_m_lo)
                    d62, d63 = add_rn_f32x2(s_frag[6, 2], s_frag[6, 3], neg_m_hi, neg_m_hi)
                    e60, e61 = fma_rn_f32x2(d60, d61, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    e62, e63 = fma_rn_f32x2(d62, d63, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    p60 = _ex2_approx_f32_ord(e60)
                    p61 = _ex2_approx_f32_ord(e61)
                    p62 = _ex2_approx_f32_ord(e62)
                    p63 = _ex2_approx_f32_ord(e63)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p60, p61)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p62, p63)
                    d70, d71 = add_rn_f32x2(s_frag[7, 0], s_frag[7, 1], neg_m_lo, neg_m_lo)
                    d72, d73 = add_rn_f32x2(s_frag[7, 2], s_frag[7, 3], neg_m_hi, neg_m_hi)
                    e70, e71 = fma_rn_f32x2(d70, d71, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    e72, e73 = fma_rn_f32x2(d72, d73, eff_scale_log2, eff_scale_log2, p_bias, p_bias)
                    p70 = _ex2_approx_f32_ord(e70)
                    p71 = _ex2_approx_f32_ord(e71)
                    p72 = _ex2_approx_f32_ord(e72)
                    p73 = _ex2_approx_f32_ord(e73)
                    lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p70, p71)
                    lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p72, p73)
                    u23_lo1 = _fp8x4_from_floats_ord(p60, p61, p70, p71)
                    u23_hi1 = _fp8x4_from_floats_ord(p62, p63, p72, p73)

            # 8. PV kb=1 (32 full-rate MXFP8 QMMAs over sV_1_lo/hi when has_sub1!=0; skipped on odd-32 tail!) + lsum warp reduction
            lsum_lo = lsum_lo0 + lsum_lo1
            lsum_hi = lsum_hi0 + lsum_hi1
            if has_sub1 != cutlass.Int32(0):
                a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo1, u01_hi1, u23_lo1, u23_hi1, lane)
                v_kb1 = wg_v_base + cutlass.Uint32(8192 + v_base0)
                v_kb1_odd = v_kb1 ^ cutlass.Uint32(64)
                for np in cutlass.range_constexpr(16):
                    if cutlass.const_expr(fast_ps32_h1 == 1 and (np & 1) == 1):
                        b00, b01, b10, b11 = ldmatrix_x4(v_kb1_odd + cutlass.Uint32(np * 512))
                    else:
                        b00, b01, b10, b11 = ldmatrix_x4(v_kb1 + cutlass.Uint32(np * 512))
                    p_nt0 = np * 2
                    p_nt1 = p_nt0 + 1
                    pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt0, 0], pv_acc[p_nt0, 1], pv_acc[p_nt0, 2], pv_acc[p_nt0, 3],
                        a0, a1, a2, a3,
                        b00, b01,
                        unit_sf, unit_sf,
                        0, 0,
                    )
                    pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3] = mma_m16n8k32_mxf8_f32(
                        pv_acc[p_nt1, 0], pv_acc[p_nt1, 1], pv_acc[p_nt1, 2], pv_acc[p_nt1, 3],
                        a0, a1, a2, a3,
                        b10, b11,
                        unit_sf, unit_sf,
                        0, 0,
                    )
                    if cutlass.const_expr(np == 0):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                    if cutlass.const_expr(np == 2):
                        lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                        lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                        l_lo = l_lo + lsum_lo
                        l_hi = l_hi + lsum_hi
            else:
                lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                l_lo = l_lo + lsum_lo
                l_hi = l_hi + lsum_hi

            # 9. Release s_V (Issue #11 fence + WG barrier) & wait for K[t64+2] TMA (out-of-line NANOSLEEP!)
            if has_next != cutlass.Int32(0):
                fence_proxy_async_cta()
                _wg_barrier_128(wg_bar)
                mbarrier_wait_u32(my_mbar_k, k_phase)
                k_phase = k_phase ^ cutlass.Int32(1)

            my_it = my_it + cutlass.Int32(1)
            t64 = t64 + cutlass.Int32(2)

        # 10. Parallel 2-WG epilogue merge + V_chan_scale_f32 + coalesced 128-bit streaming O store
        cute.arch.barrier()
        ep_tidx = _live_i32(tidx)
        ep_wg = ep_tidx >> cutlass.Int32(7)
        ep_warp = (ep_tidx >> cutlass.Int32(5)) & cutlass.Int32(3)
        ep_lane = ep_tidx & cutlass.Int32(31)
        ep_row = ep_lane >> cutlass.Int32(2)
        ep_tid_g = ep_lane & cutlass.Int32(3)
        ep_s_Q = _live_u32(s_Q_base)
        ep_s_KV = _live_u32(s_KV_base)
        ep_s_ml = _live_u32(s_ml_base)

        row_lo_cta = (ep_warp << cutlass.Int32(4)) + ep_row
        row_hi_cta = row_lo_cta + cutlass.Int32(8)
        my_ml_base = ep_s_ml + cutlass.Uint32(ep_wg << cutlass.Int32(9))
        if ep_tid_g == cutlass.Int32(0):
            sts_f32(my_ml_base + cutlass.Uint32(row_lo_cta << cutlass.Int32(2)), m_lo)
            sts_f32(my_ml_base + cutlass.Uint32(row_hi_cta << cutlass.Int32(2)), m_hi)
            sts_f32(my_ml_base + cutlass.Uint32(256 + (row_lo_cta << cutlass.Int32(2))), l_lo)
            sts_f32(my_ml_base + cutlass.Uint32(256 + (row_hi_cta << cutlass.Int32(2))), l_hi)

        ep_lane_off = cutlass.Uint32((ep_warp << cutlass.Int32(9)) + (ep_lane << cutlass.Int32(3)))
        if ep_wg == cutlass.Int32(0):
            ep_wr = ep_s_KV + cutlass.Uint32(32768) + ep_lane_off
            for lnt in cutlass.range_constexpr(16):
                off = ep_wr + cutlass.Uint32(lnt << 11)
                _sts64_f32(off, pv_acc[lnt + 16, 0], pv_acc[lnt + 16, 1])
                _sts64_f32(off + cutlass.Uint32(256), pv_acc[lnt + 16, 2], pv_acc[lnt + 16, 3])
        else:
            ep_wr = ep_s_KV + ep_lane_off
            for lnt in cutlass.range_constexpr(16):
                off = ep_wr + cutlass.Uint32(lnt << 11)
                _sts64_f32(off, pv_acc[lnt, 0], pv_acc[lnt, 1])
                _sts64_f32(off + cutlass.Uint32(256), pv_acc[lnt, 2], pv_acc[lnt, 3])
        cute.arch.barrier()

        peer_wg = cutlass.Int32(1) - ep_wg
        peer_ml_base = ep_s_ml + cutlass.Uint32(peer_wg << cutlass.Int32(9))
        m_p_lo = lds_f32(peer_ml_base + cutlass.Uint32(row_lo_cta << cutlass.Int32(2)))
        m_p_hi = lds_f32(peer_ml_base + cutlass.Uint32(row_hi_cta << cutlass.Int32(2)))
        l_p_lo = lds_f32(peer_ml_base + cutlass.Uint32(256 + (row_lo_cta << cutlass.Int32(2))))
        l_p_hi = lds_f32(peer_ml_base + cutlass.Uint32(256 + (row_hi_cta << cutlass.Int32(2))))

        m_new_lo = fmax_f32(m_lo, m_p_lo)
        a_my_lo = cutlass.Float32(0.0)
        if l_lo > cutlass.Float32(0.0) or l_lo != l_lo:
            a_my_lo = cutlass.Float32(1.0)
            if m_lo < m_new_lo:
                a_my_lo = ex2_approx_f32((m_lo - m_new_lo) * eff_scale_log2)
        a_p_lo = cutlass.Float32(0.0)
        if l_p_lo > cutlass.Float32(0.0) or l_p_lo != l_p_lo:
            a_p_lo = cutlass.Float32(1.0)
            if m_p_lo < m_new_lo:
                a_p_lo = ex2_approx_f32((m_p_lo - m_new_lo) * eff_scale_log2)
        l_tot_lo = l_lo * a_my_lo + l_p_lo * a_p_lo
        inv_l_lo = cutlass.Float32(0.0)
        if l_tot_lo > cutlass.Float32(0.0) or l_tot_lo != l_tot_lo:
            inv_l_lo = div_rn_f32(cutlass.Float32(1.0), l_tot_lo)
        w_my_lo = a_my_lo * inv_l_lo
        w_p_lo = a_p_lo * inv_l_lo

        m_new_hi = fmax_f32(m_hi, m_p_hi)
        a_my_hi = cutlass.Float32(0.0)
        if l_hi > cutlass.Float32(0.0) or l_hi != l_hi:
            a_my_hi = cutlass.Float32(1.0)
            if m_hi < m_new_hi:
                a_my_hi = ex2_approx_f32((m_hi - m_new_hi) * eff_scale_log2)
        a_p_hi = cutlass.Float32(0.0)
        if l_p_hi > cutlass.Float32(0.0) or l_p_hi != l_p_hi:
            a_p_hi = cutlass.Float32(1.0)
            if m_p_hi < m_new_hi:
                a_p_hi = ex2_approx_f32((m_p_hi - m_new_hi) * eff_scale_log2)
        l_tot_hi = l_hi * a_my_hi + l_p_hi * a_p_hi
        inv_l_hi = cutlass.Float32(0.0)
        if l_tot_hi > cutlass.Float32(0.0) or l_tot_hi != l_tot_hi:
            inv_l_hi = div_rn_f32(cutlass.Float32(1.0), l_tot_hi)
        w_my_hi = a_my_hi * inv_l_hi
        w_p_hi = a_p_hi * inv_l_hi

        vsc_gmem_base = cutlass.Uint64(V_chan_scale_f32.iterator.toint()) + cutlass.Uint64(
            ((cutlass.Int64(h_kv) * cutlass.Int64(256)) + cutlass.Int64(ep_tid_g << cutlass.Int32(1))) << cutlass.Int64(2)
        )
        o_row_stride_u8 = cutlass.Int64(num_q_heads) * cutlass.Int64(512)
        O_warp_u8 = cutlass.Uint64(O_u32.iterator.toint()) + cutlass.Uint64(
            cutlass.Int64(q_lo + q_row_base_b) * o_row_stride_u8 + cutlass.Int64(h << cutlass.Int32(9))
        )
        w_smem = ep_s_Q + cutlass.Uint32((ep_tidx >> cutlass.Int32(5)) << cutlass.Int32(11))
        r_in4 = ep_lane >> cutlass.Int32(3)
        c16_rd = ep_lane & cutlass.Int32(7)
        w_row_off = cutlass.Uint32((ep_row << cutlass.Int32(7)) + (ep_tid_g << cutlass.Int32(2)))

        if ep_wg == cutlass.Int32(0):
            ep_rd = ep_s_KV + ep_lane_off
            for ck in cutlass.range_constexpr(2):
                for lnt in cutlass.range_constexpr(8):
                    idx = ck * 8 + lnt
                    off = ep_rd + cutlass.Uint32(idx << 11)
                    po0, po1 = _lds64_f32(off)
                    po2, po3 = _lds64_f32(off + cutlass.Uint32(256))
                    vs0, vs1 = _ldg64_nc_f32(vsc_gmem_base + cutlass.Uint64(idx * 32))
                    t0, t1 = mul_rn_f32x2(pv_acc[idx, 0], pv_acc[idx, 1], w_my_lo, w_my_lo)
                    t2, t3 = mul_rn_f32x2(pv_acc[idx, 2], pv_acc[idx, 3], w_my_hi, w_my_hi)
                    m0, m1 = fma_rn_f32x2(po0, po1, w_p_lo, w_p_lo, t0, t1)
                    m2, m3 = fma_rn_f32x2(po2, po3, w_p_hi, w_p_hi, t2, t3)
                    o0, o1 = mul_rn_f32x2(m0, m1, vs0, vs1)
                    o2, o3 = mul_rn_f32x2(m2, m3, vs0, vs1)
                    c16_sw = cutlass.Int32(lnt) ^ ep_row
                    s_off = w_smem + w_row_off + cutlass.Uint32(c16_sw << cutlass.Int32(4))
                    sts32(s_off, f32x2_to_bf16x2(o0, o1))
                    sts32(s_off + cutlass.Uint32(1024), f32x2_to_bf16x2(o2, o3))
                _syncwarp()
                g_ck = O_warp_u8 + cutlass.Uint64(ck * 128 + (c16_rd << cutlass.Int32(4)))
                for p in cutlass.range_constexpr(4):
                    r_p = cutlass.Int32(p * 4) + r_in4
                    if q_row_base_b + r_p < q_seq_len:
                        c_sw = c16_rd ^ (r_p & cutlass.Int32(7))
                        v0, v1, v2, v3 = lds128(w_smem + cutlass.Uint32((r_p << cutlass.Int32(7)) + (c_sw << cutlass.Int32(4))))
                        _stg128_cs_u32(g_ck + cutlass.Uint64(cutlass.Int64(r_p) * o_row_stride_u8), v0, v1, v2, v3)
                if cutlass.const_expr(ck == 0):
                    _syncwarp()
        else:
            ep_rd = ep_s_KV + cutlass.Uint32(32768) + ep_lane_off
            for ck in cutlass.range_constexpr(2):
                for lnt in cutlass.range_constexpr(8):
                    idx = ck * 8 + lnt
                    off = ep_rd + cutlass.Uint32(idx << 11)
                    po0, po1 = _lds64_f32(off)
                    po2, po3 = _lds64_f32(off + cutlass.Uint32(256))
                    vs0, vs1 = _ldg64_nc_f32(vsc_gmem_base + cutlass.Uint64((16 + idx) * 32))
                    t0, t1 = mul_rn_f32x2(pv_acc[idx + 16, 0], pv_acc[idx + 16, 1], w_my_lo, w_my_lo)
                    t2, t3 = mul_rn_f32x2(pv_acc[idx + 16, 2], pv_acc[idx + 16, 3], w_my_hi, w_my_hi)
                    m0, m1 = fma_rn_f32x2(po0, po1, w_p_lo, w_p_lo, t0, t1)
                    m2, m3 = fma_rn_f32x2(po2, po3, w_p_hi, w_p_hi, t2, t3)
                    o0, o1 = mul_rn_f32x2(m0, m1, vs0, vs1)
                    o2, o3 = mul_rn_f32x2(m2, m3, vs0, vs1)
                    c16_sw = cutlass.Int32(lnt) ^ ep_row
                    s_off = w_smem + w_row_off + cutlass.Uint32(c16_sw << cutlass.Int32(4))
                    sts32(s_off, f32x2_to_bf16x2(o0, o1))
                    sts32(s_off + cutlass.Uint32(1024), f32x2_to_bf16x2(o2, o3))
                _syncwarp()
                g_ck = O_warp_u8 + cutlass.Uint64(256 + ck * 128 + (c16_rd << cutlass.Int32(4)))
                for p in cutlass.range_constexpr(4):
                    r_p = cutlass.Int32(p * 4) + r_in4
                    if q_row_base_b + r_p < q_seq_len:
                        c_sw = c16_rd ^ (r_p & cutlass.Int32(7))
                        v0, v1, v2, v3 = lds128(w_smem + cutlass.Uint32((r_p << cutlass.Int32(7)) + (c_sw << cutlass.Int32(4))))
                        _stg128_cs_u32(g_ck + cutlass.Uint64(cutlass.Int64(r_p) * o_row_stride_u8), v0, v1, v2, v3)
                if cutlass.const_expr(ck == 0):
                    _syncwarp()

        wu = wu + gdim
        if wu < total_work:
            cute.arch.barrier()

    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def mxfp8_attn_paged_d256_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    qo_ptr: cutlass.Int64,
    kv_idx_ptr: cutlass.Int64,
    kv_ind_ptr: cutlass.Int64,
    kv_last_ptr: cutlass.Int64,
    wu_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    num_pages: cutlass.Int32,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    ext_i64 = cutlass.Int64(total_work) + cutlass.Int64(_MAX_1D_ELEMS)
    Q_u32 = _gmem_1d(q_ptr, cutlass.Uint32, 16, ext_i64)
    Qs_u8 = _gmem_1d(qs_ptr, cutlass.Uint8, 1, ext_i64)
    K_chan_scale_u8 = _gmem_1d(ks_ptr, cutlass.Uint8, 1, ext_i64)
    V_chan_scale_f32 = _gmem_1d(vs_ptr, cutlass.Float32, 4, ext_i64)
    qo_indptr = _gmem_1d(qo_ptr, cutlass.Int32, 4, ext_i64)
    paged_kv_indices = _gmem_1d(kv_idx_ptr, cutlass.Int32, 4, ext_i64)
    paged_kv_indptr = _gmem_1d(kv_ind_ptr, cutlass.Int32, 4, ext_i64)
    paged_kv_last_page_len = _gmem_1d(kv_last_ptr, cutlass.Int32, 4, ext_i64)
    work_units = _gmem_1d(wu_ptr, cutlass.Int32, 4, ext_i64)
    O_u32 = _gmem_1d(o_ptr, cutlass.Uint32, 16, ext_i64)
    k_gptr = cute.make_ptr(cutlass.Uint8, k_ptr, cute.AddressSpace.gmem, assumed_align=16)
    v_gptr = cute.make_ptr(cutlass.Uint8, v_ptr, cute.AddressSpace.gmem, assumed_align=16)
    np_safe = num_pages
    if np_safe < cutlass.Int32(1):
        np_safe = cutlass.Int32(1)
    sK_atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 128), stride=(128, 1)),
    )
    if num_kv_heads == cutlass.Int32(1) and page_size == cutlass.Int32(32):
        sV_atom_f = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
        )
        K_3d = cute.make_tensor(
            k_gptr,
            cute.make_layout((32, 256, np_safe), stride=(256, 1, 8192)),
        )
        V_3d = cute.make_tensor(
            v_gptr,
            cute.make_layout((64, 128, np_safe), stride=(128, 1, 8192)),
        )
        tma_k_f, mK_tma_f = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), K_3d, sK_atom, (32, 128),
        )
        tma_v_f, mV_tma_f = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), V_3d, sV_atom_f, (64, 128),
        )
        if pdl != cutlass.Int32(0):
            _mxfp8_attn_paged_d256_kernel(
                tma_k_f, mK_tma_f, tma_v_f, mV_tma_f, sK_atom, sV_atom_f,
                Q_u32, Qs_u8, K_chan_scale_u8, V_chan_scale_f32,
                qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
                work_units, O_u32,
                total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
                1,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[_THREADS_D256, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
                preferred_smem_carveout=100,
            )
        else:
            _mxfp8_attn_paged_d256_kernel(
                tma_k_f, mK_tma_f, tma_v_f, mV_tma_f, sK_atom, sV_atom_f,
                Q_u32, Qs_u8, K_chan_scale_u8, V_chan_scale_f32,
                qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
                work_units, O_u32,
                total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
                1,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[_THREADS_D256, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
                use_pdl=False,
                min_blocks_per_mp=1,
                preferred_smem_carveout=100,
            )
    else:
        sV_atom = cute.make_composed_layout(
            cute.make_swizzle(1, 4, 3), 0, cute.make_layout((128, 32), stride=(32, 1)),
        )
        k_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(256)
        page_bytes = cutlass.Int64(page_size) * k_row_stride
        K_4d = cute.make_tensor(
            k_gptr,
            cute.make_layout(
                (page_size, 256, num_kv_heads, np_safe),
                stride=(k_row_stride, 1, 256, page_bytes),
            ),
        )
        v_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(page_size)
        V_4d = cute.make_tensor(
            v_gptr,
            cute.make_layout(
                (256, page_size, num_kv_heads, np_safe),
                stride=(v_row_stride, 1, cutlass.Int64(page_size), page_bytes),
            ),
        )
        tma_k, mK_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), K_4d, sK_atom, (32, 128),
        )
        tma_v, mV_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), V_4d, sV_atom, (128, 32),
        )
        if pdl != cutlass.Int32(0):
            _mxfp8_attn_paged_d256_kernel(
                tma_k, mK_tma, tma_v, mV_tma, sK_atom, sV_atom,
                Q_u32, Qs_u8, K_chan_scale_u8, V_chan_scale_f32,
                qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
                work_units, O_u32,
                total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
                0,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[_THREADS_D256, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
                preferred_smem_carveout=100,
            )
        else:
            _mxfp8_attn_paged_d256_kernel(
                tma_k, mK_tma, tma_v, mV_tma, sK_atom, sV_atom,
                Q_u32, Qs_u8, K_chan_scale_u8, V_chan_scale_f32,
                qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
                work_units, O_u32,
                total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
                0,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[_THREADS_D256, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
                use_pdl=False,
                min_blocks_per_mp=1,
                preferred_smem_carveout=100,
            )
