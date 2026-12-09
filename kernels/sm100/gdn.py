"""SM100/SM103 (B200 / B300) CuTe-DSL Gated Delta Network (GDN) decode & Conv1D kernels (v2).

All kernels are AOT-compiled to .o/.cubin with --enable-tvm-ffi and
use_tvm_ffi_env_stream=True (caller's active/captured CUDA stream, CUDA-Graph safe):

1. `sm100_gdn_decode_{fp32,bf16}_{plain,rmsnorm,rmsnorm_c4}`:
   - Streaming 128-bit evict-first memory traffic (`ld.global.cs.v4.u32` + `st.global.cs.v4.u32`,
     `L2::evict_first`) on `ssm_states` so huge state slabs never thrash L2 or incur
     Cold-L2 write-allocate RFO (`STACK=0, LOCAL=0` on all 6 kernels).
   - Interleaved row pipelining:
     * FP32 state (1 warp = 1 row = 512 B via `LDG/STG.CS.128`): 2x interleaved rows
       (`1 KiB/warp` in flight) with early write-back before output dot-product.
     * BF16 state (half-warp 16 lanes x 8 bf16 = 256 B/row via `LDG/STG.CS.128`): 2x
       interleaved rows (`512 B/half-warp = 1 KiB/warp` in flight) with SMEM Q/K and
       4-step width-16 `SHFL.BFLY` trees.
   - Small-B 4-CTA Cluster DSMEM Fused Gated-RMSNorm (`*_rmsnorm_c4`, `cluster=(1, 4, 1)`):
     splits `V=128` into `4 x 32` rows across 4 SMs and exchanges partial `sum(o^2)` across
     CTAs in ~40 ns via SM100 DSMEM (`mapa.shared::cluster` + `ld.shared::cluster.f32`) with
     zero extra kernel launch.
   - `grid=[B * HV, gx, 1]` (supports `B * HV` up to `2^31 - 1`), zero-copy `z`/`a`/`b` reads,
     native int32/int64 `ssm_state_indices`, 64-bit byte addressing, log-space overflow-safe
     decay, and strict `slot < 0 || slot >= num_slots || slot == pad_slot_id` padding isolation.

2. `sm100_gdn_conv1d_update` (v2):
   - Single-warp-per-CTA (`32` threads, `256` channels/CTA = `8` channels/lane), `grid=[B, gy, 1]`
     (supports `B` up to `2^31 - 1`), ZERO CTA `bar.sync` barriers (warp-only `sync_warp()`),
     only `1.5 KiB` SMEM (`384 x uint32`), runtime `can_vec128`-gated 128-bit vector path with
     2B-aligned scalar fallback (zero alignment faults on any legal BF16 slice), and PDL.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from kernels.common.mma_sm120 import f32x2_to_bf16x2, fma_rn_f32
from kernels.common.quant_math import (
    div_rn_f32,
    float_as_u32,
    mul_rn_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_prologue_gated, sync_warp
from kernels.sm120.moe_glue import (
    _cluster_arrive,
    _cluster_ctarank,
    _cluster_wait,
    _exp_f32,
    _mapa_shared_cluster_u32,
    shfl_bfly_f32,
)

_HEAD_DIM = 128
_LN2 = 0.6931471805599453
_CONV_TILE_C = 256


# =============================================================================
# SM100 PTX helpers (64-bit byte-addressed streaming LDG/STG + DSMEM + FP32 math)
# =============================================================================

@dsl_user_op
def _ptr_to_u64(ptr: cute.Pointer, *, loc=None, ip=None) -> cutlass.Uint64:
    return cutlass.Uint64(ptr.toint(loc=loc, ip=ip).ir_value())


@dsl_user_op
def _ldg_cs_v4_u32_addr(addr: cutlass.Uint64, *, loc=None, ip=None):
    """Streaming 128-bit global load (ld.global.cs.v4.u32, L2::evict_first)."""
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stg_cs_v4_u32_addr(
    addr: cutlass.Uint64,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Streaming 128-bit global store (st.global.cs.v4.u32, zero L2 write-allocate)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_v4_u32_addr(addr: cutlass.Uint64, *, loc=None, ip=None):
    """Cacheable 128-bit global load (ld.global.v4.u32)."""
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldg_nc_v4_u32_addr(addr: cutlass.Uint64, *, loc=None, ip=None):
    """Read-only L1-cached 128-bit global load (ld.global.nc.v4.u32)."""
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ldg_v2_u32_addr(addr: cutlass.Uint64, *, loc=None, ip=None):
    """Cacheable 64-bit global load (ld.global.v2.u32)."""
    ret_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        ret_ty,
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stg_v4_u32_addr(
    addr: cutlass.Uint64,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Cacheable 128-bit global store (st.global.v4.u32)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_u16_addr(addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint16:
    res = llvm.inline_asm(
        T.i16(),
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.u16 $0, [$1];",
        "=h,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint16(res)


@dsl_user_op
def _stg_u16_addr(addr: cutlass.Uint64, val: cutlass.Uint16, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            cutlass.Uint64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint16(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u16 [$0], $1;",
        "l,h,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_f32_addr(addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.f32 $0, [$1];",
        "=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _ldg_i32_addr(addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.s32 $0, [$1];",
        "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _ldg_i64_addr(addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Int64:
    res = llvm.inline_asm(
        T.i64(),
        [cutlass.Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.s64 $0, [$1];",
        "=l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(res)


@dsl_user_op
def _lds_cluster_f32(cluster_smem_addr: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Uint32(cluster_smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared::cluster.f32 $0, [$1];",
        "=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _f32_to_bf16_u16(val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint16:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 (as uint16)."""
    res = llvm.inline_asm(
        T.i16(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16.f32 $0, $1;",
        "=h,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint16(res)


@dsl_user_op
def _sqrt_rn_f32(val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Exact IEEE 0.5-ULP FP32 square root."""
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "sqrt.rn.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _lg2_approx_f32(val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "lg2.approx.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _shfl_bfly_f32_w16(val: cutlass.Float32, offset: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Float32:
    """Width-16 half-warp butterfly shuffle (segMask=16, maxLane=31 -> 0x101f)."""
    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.bfly.b32 $0, $1, $2, 0x101f, 0xffffffff;",
        "=f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@cute.jit
def _reduce_sum_w16(val: cutlass.Float32) -> cutlass.Float32:
    v = val + _shfl_bfly_f32_w16(val, cutlass.Int32(8))
    v = v + _shfl_bfly_f32_w16(v, cutlass.Int32(4))
    v = v + _shfl_bfly_f32_w16(v, cutlass.Int32(2))
    v = v + _shfl_bfly_f32_w16(v, cutlass.Int32(1))
    return v


@cute.jit
def _bf16_u16_to_f32(u: cutlass.Uint16) -> cutlass.Float32:
    return u32_as_float(cutlass.Uint32(u) << cutlass.Uint32(16))


@cute.jit
def _reduce_sum_w32(val: cutlass.Float32) -> cutlass.Float32:
    v = val + shfl_bfly_f32(val, cutlass.Int32(16))
    v = v + shfl_bfly_f32(v, cutlass.Int32(8))
    v = v + shfl_bfly_f32(v, cutlass.Int32(4))
    v = v + shfl_bfly_f32(v, cutlass.Int32(2))
    v = v + shfl_bfly_f32(v, cutlass.Int32(1))
    return v


@cute.jit
def _reduce_sum_w32_pair(a: cutlass.Float32, b: cutlass.Float32):
    """Interleaved 2-way warp reduction: overlaps 24-cycle SHFL.BFLY latencies in lockstep."""
    a = a + shfl_bfly_f32(a, cutlass.Int32(16))
    b = b + shfl_bfly_f32(b, cutlass.Int32(16))
    a = a + shfl_bfly_f32(a, cutlass.Int32(8))
    b = b + shfl_bfly_f32(b, cutlass.Int32(8))
    a = a + shfl_bfly_f32(a, cutlass.Int32(4))
    b = b + shfl_bfly_f32(b, cutlass.Int32(4))
    a = a + shfl_bfly_f32(a, cutlass.Int32(2))
    b = b + shfl_bfly_f32(b, cutlass.Int32(2))
    a = a + shfl_bfly_f32(a, cutlass.Int32(1))
    b = b + shfl_bfly_f32(b, cutlass.Int32(1))
    return a, b


@cute.jit
def _softplus_f32(x: cutlass.Float32) -> cutlass.Float32:
    """Overflow- and cancellation-safe FP32 softplus(x) matching threshold=20.0."""
    sp = x
    if x <= cutlass.Float32(20.0):
        t = _exp_f32(x)
        if x < cutlass.Float32(-4.0):
            # 4th-order Horner log1p(t) = t * (1 - t*(1/2 - t*(1/3 - t/4))); err < 0.5 ULP for x < -4.
            p = fma_rn_f32(t, cutlass.Float32(-0.25), cutlass.Float32(1.0 / 3.0))
            p = fma_rn_f32(t, p, cutlass.Float32(-0.5))
            p = fma_rn_f32(t, p, cutlass.Float32(1.0))
            sp = mul_rn_f32(t, p)
        else:
            sp = mul_rn_f32(_lg2_approx_f32(cutlass.Float32(1.0) + t), cutlass.Float32(_LN2))
    return sp


@cute.jit
def _decay_f32(a_log_val: cutlass.Float32, x: cutlass.Float32) -> cutlass.Float32:
    """Compute exp(-exp(a_log_val) * softplus(x)) with zero Inf*0 NaN across all finite inputs."""
    g_val = cutlass.Float32(0.0)
    if x < cutlass.Float32(-16.0):
        # For x < -16, softplus(x) == exp(x) to <0.5 ULP; evaluate in log-space to avoid Inf*0.
        log_g = a_log_val + x
        if log_g > cutlass.Float32(5.0):
            g_val = cutlass.Float32(-200.0)
        else:
            g_val = -_exp_f32(log_g)
    else:
        if a_log_val > cutlass.Float32(22.0):
            g_val = cutlass.Float32(-200.0)
        else:
            g_val = -mul_rn_f32(_exp_f32(a_log_val), _softplus_f32(x))
    return _exp_f32(g_val)


@cute.jit
def _sigmoid_f32(x: cutlass.Float32) -> cutlass.Float32:
    return div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) + _exp_f32(-x))


@cute.jit
def _silu_f32(x: cutlass.Float32) -> cutlass.Float32:
    return div_rn_f32(x, cutlass.Float32(1.0) + _exp_f32(-x))


@cute.jit
def _load_state_idx(idx_base: cutlass.Uint64, batch_i: cutlass.Int32, idx_is_i64: cutlass.Int32) -> cutlass.Int64:
    slot = cutlass.Int64(0)
    if idx_is_i64 != cutlass.Int32(0):
        slot = _ldg_i64_addr(idx_base + cutlass.Uint64(cutlass.Int64(batch_i) << cutlass.Int64(3)))
    else:
        slot = cutlass.Int64(_ldg_i32_addr(idx_base + cutlass.Uint64(cutlass.Int64(batch_i) << cutlass.Int64(2))))
    return slot


@cute.jit
def _load_bf16_or_f32(base: cutlass.Uint64, elem_idx: cutlass.Int64, is_f32: cutlass.Int32) -> cutlass.Float32:
    val = cutlass.Float32(0.0)
    if is_f32 != cutlass.Int32(0):
        val = _ldg_f32_addr(base + cutlass.Uint64(elem_idx << cutlass.Int64(2)))
    else:
        val = _bf16_u16_to_f32(_ldg_u16_addr(base + cutlass.Uint64(elem_idx << cutlass.Int64(1))))
    return val


# =============================================================================
# Kernel Family A: Parameterized SM100 GDN Decode (+ Fused RMSNorm + 4-CTA DSMEM)
# =============================================================================

def _make_gdn_decode_kernel(*, state_bf16: bool, fused_rmsnorm: bool, cluster_v: int = 1):
    """Build an AOT SM100 GDN decode kernel for (state_bf16, fused_rmsnorm, cluster_v).

    - `cluster_v == 1, fused_rmsnorm == False`: 128 threads (4 warps), dynamic `split_v in {1,2,4}`.
    - `cluster_v == 1, fused_rmsnorm == True` : 256 threads (8 warps), 1 CTA per `(b, hv)` head.
    - `cluster_v == 4, fused_rmsnorm == True` : 128 threads (4 warps), 4-CTA cluster `(1, 4, 1)`
      where each CTA owns 32 `v`-rows and exchanges 1 partial `sum(o^2)` float via SM100 DSMEM.
    """
    assert cluster_v in (1, 4)
    assert cluster_v == 1 or fused_rmsnorm
    threads = 256 if (fused_rmsnorm and cluster_v == 1) else 128
    n_warps = threads // 32
    local_v_cap = (_HEAD_DIM // cluster_v) if fused_rmsnorm else _HEAD_DIM

    @cute.kernel
    def _gdn_decode_kernel(
        mixed_qkv: cute.Tensor,
        a_buf: cute.Tensor,
        b_buf: cute.Tensor,
        A_log: cute.Tensor,
        dt_bias: cute.Tensor,
        ssm_states: cute.Tensor,
        ssm_state_indices: cute.Tensor,
        z_buf: cute.Tensor,
        norm_w: cute.Tensor,
        out: cute.Tensor,
        B: cutlass.Int32,
        H: cutlass.Int32,
        HV: cutlass.Int32,
        num_slots: cutlass.Int32,
        stride_qkv_row: cutlass.Int32,
        stride_a_row: cutlass.Int32,
        a_col_off: cutlass.Int32,
        stride_b_row: cutlass.Int32,
        b_col_off: cutlass.Int32,
        stride_state_slot: cutlass.Int64,
        stride_z_row: cutlass.Int32,
        z_col_off: cutlass.Int32,
        scale: cutlass.Float32,
        norm_eps: cutlass.Float32,
        use_qk_l2norm: cutlass.Int32,
        idx_is_i64: cutlass.Int32,
        a_log_is_f32: cutlass.Int32,
        dt_bias_is_f32: cutlass.Int32,
        norm_w_is_f32: cutlass.Int32,
        split_v: cutlass.Int32,
        pad_slot_id: cutlass.Int32,
        pdl: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        smem = cutlass.utils.SmemAllocator()
        s_v = smem.allocate_tensor(cutlass.Float32, cute.make_layout((local_v_cap,)), byte_alignment=16)
        s_o = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((local_v_cap if fused_rmsnorm else 4,)),
            byte_alignment=16,
        )
        s_sq = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)
        # Keep normalized Q/K in SMEM for BF16 half-warp path (saves 16 regs/thread -> 100% occ!)
        s_q = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((_HEAD_DIM if state_bf16 else 4,)),
            byte_alignment=16,
        )
        s_k = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((_HEAD_DIM if state_bf16 else 4,)),
            byte_alignment=16,
        )

        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))

        batch_i = bidx // HV
        i_hv = bidx - batch_i * HV
        if batch_i < B:
            if cutlass.const_expr(cluster_v == 4):
                crank = _cluster_ctarank()
                v_per_cta = cutlass.Int32(32)
                v_base = crank * cutlass.Int32(32)
            elif cutlass.const_expr(fused_rmsnorm):
                v_per_cta = cutlass.Int32(_HEAD_DIM)
                v_base = cutlass.Int32(0)
            else:
                v_per_cta = cutlass.Int32(_HEAD_DIM) // split_v
                v_base = bidy * v_per_cta

            out_base = _ptr_to_u64(out.iterator)
            out_head_off = (cutlass.Int64(batch_i) * cutlass.Int64(HV) + cutlass.Int64(i_hv)) * cutlass.Int64(_HEAD_DIM)

            idx_base = _ptr_to_u64(ssm_state_indices.iterator)
            slot = _load_state_idx(idx_base, batch_i, idx_is_i64)

            # Strict padding / OOB sentinel guard (uniform across all 4 CTAs in cluster).
            if slot < cutlass.Int64(0) or slot >= cutlass.Int64(num_slots) or slot == cutlass.Int64(pad_slot_id):
                if tidx < v_per_cta:
                    _stg_u16_addr(
                        out_base + cutlass.Uint64((out_head_off + cutlass.Int64(v_base + tidx)) << cutlass.Int64(1)),
                        cutlass.Uint16(0),
                    )
            else:
                qkv_base = _ptr_to_u64(mixed_qkv.iterator)
                qkv_row_base = qkv_base + cutlass.Uint64((cutlass.Int64(batch_i) * cutlass.Int64(stride_qkv_row)) << cutlass.Int64(1))

                # Coalesced load of this CTA's v slice into s_v[0 .. v_per_cta).
                v_col_start = cutlass.Int64(2 * H * _HEAD_DIM) + cutlass.Int64(i_hv * _HEAD_DIM)
                if tidx < v_per_cta:
                    v_u16 = _ldg_u16_addr(
                        qkv_row_base + cutlass.Uint64((v_col_start + cutlass.Int64(v_base + tidx)) << cutlass.Int64(1))
                    )
                    s_v[tidx] = _bf16_u16_to_f32(v_u16)
                cute.arch.barrier()

                # Scalar gating parameters (decay, beta) — uniform across the CTA.
                a_base = _ptr_to_u64(a_buf.iterator)
                b_base = _ptr_to_u64(b_buf.iterator)
                a_off = cutlass.Int64(batch_i) * cutlass.Int64(stride_a_row) + cutlass.Int64(a_col_off + i_hv)
                b_off = cutlass.Int64(batch_i) * cutlass.Int64(stride_b_row) + cutlass.Int64(b_col_off + i_hv)
                a_val = _bf16_u16_to_f32(_ldg_u16_addr(a_base + cutlass.Uint64(a_off << cutlass.Int64(1))))
                b_val = _bf16_u16_to_f32(_ldg_u16_addr(b_base + cutlass.Uint64(b_off << cutlass.Int64(1))))
                a_log_val = _load_bf16_or_f32(_ptr_to_u64(A_log.iterator), cutlass.Int64(i_hv), a_log_is_f32)
                dt_bias_val = _load_bf16_or_f32(_ptr_to_u64(dt_bias.iterator), cutlass.Int64(i_hv), dt_bias_is_f32)

                decay = _decay_f32(a_log_val, a_val + dt_bias_val)
                beta = _sigmoid_f32(b_val)

                # Unified 32-lane Q/K load + L2 norm (4 elems/lane -> 8 regs total!).
                i_h = i_hv // (HV // H)
                q_head_byte = cutlass.Uint64(cutlass.Int64(i_h * _HEAD_DIM) << cutlass.Int64(1))
                k_head_byte = cutlass.Uint64(cutlass.Int64((H + i_h) * _HEAD_DIM) << cutlass.Int64(1))

                warp = tidx >> cutlass.Int32(5)
                lane = tidx & cutlass.Int32(31)

                lane_q_addr = qkv_row_base + q_head_byte + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3))
                lane_k_addr = qkv_row_base + k_head_byte + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3))
                qw0, qw1 = _ldg_v2_u32_addr(lane_q_addr)
                kw0, kw1 = _ldg_v2_u32_addr(lane_k_addr)
                q0, q1 = unpack_bf16x2_to_f32_pair(qw0)
                q2, q3 = unpack_bf16x2_to_f32_pair(qw1)
                k0, k1 = unpack_bf16x2_to_f32_pair(kw0)
                k2, k3 = unpack_bf16x2_to_f32_pair(kw1)

                if use_qk_l2norm != cutlass.Int32(0):
                    q_sq_p = fma_rn_f32(q0, q0, fma_rn_f32(q1, q1, fma_rn_f32(q2, q2, mul_rn_f32(q3, q3))))
                    k_sq_p = fma_rn_f32(k0, k0, fma_rn_f32(k1, k1, fma_rn_f32(k2, k2, mul_rn_f32(k3, k3))))
                    q_sq, k_sq = _reduce_sum_w32_pair(q_sq_p, k_sq_p)
                    inv_q = div_rn_f32(scale, _sqrt_rn_f32(q_sq + cutlass.Float32(1e-6)))
                    inv_k = div_rn_f32(cutlass.Float32(1.0), _sqrt_rn_f32(k_sq + cutlass.Float32(1e-6)))
                    q0 = mul_rn_f32(q0, inv_q); q1 = mul_rn_f32(q1, inv_q)
                    q2 = mul_rn_f32(q2, inv_q); q3 = mul_rn_f32(q3, inv_q)
                    k0 = mul_rn_f32(k0, inv_k); k1 = mul_rn_f32(k1, inv_k)
                    k2 = mul_rn_f32(k2, inv_k); k3 = mul_rn_f32(k3, inv_k)
                else:
                    q0 = mul_rn_f32(q0, scale); q1 = mul_rn_f32(q1, scale)
                    q2 = mul_rn_f32(q2, scale); q3 = mul_rn_f32(q3, scale)

                elem_shift = cutlass.Int64(1) if cutlass.const_expr(state_bf16) else cutlass.Int64(2)
                state_head_elems = slot * stride_state_slot + cutlass.Int64(i_hv) * cutlass.Int64(_HEAD_DIM * _HEAD_DIM)
                state_head_addr = _ptr_to_u64(ssm_states.iterator) + cutlass.Uint64(state_head_elems << elem_shift)

                row_step = cutlass.Int32(n_warps)
                row_step2 = cutlass.Int32(n_warps * 2)

                if cutlass.const_expr(not state_bf16):
                    # ---------------------------------------------------------
                    # FP32 State: 1 warp = 1 row (512 B via LDG/STG.CS.128), 2x pipelined,
                    # issuing STG(row0) BEFORE dq0/row1 to maximize write-back overlap!
                    # ---------------------------------------------------------
                    lane_h_byte = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4))
                    lv = warp
                    while lv + row_step < v_per_cta:
                        v0_g = v_base + lv
                        v1_g = v_base + lv + row_step
                        addr0 = state_head_addr + cutlass.Uint64(cutlass.Int64(v0_g) << cutlass.Int64(9)) + lane_h_byte
                        addr1 = state_head_addr + cutlass.Uint64(cutlass.Int64(v1_g) << cutlass.Int64(9)) + lane_h_byte
                        u00, u01, u02, u03 = _ldg_cs_v4_u32_addr(addr0)
                        u10, u11, u12, u13 = _ldg_cs_v4_u32_addr(addr1)

                        # Row 0 (store immediately after update so LSU drains while dq0/row1 run)
                        h0 = mul_rn_f32(u32_as_float(u00), decay)
                        h1 = mul_rn_f32(u32_as_float(u01), decay)
                        h2 = mul_rn_f32(u32_as_float(u02), decay)
                        h3 = mul_rn_f32(u32_as_float(u03), decay)
                        dk0 = _reduce_sum_w32(fma_rn_f32(h0, k0, fma_rn_f32(h1, k1, fma_rn_f32(h2, k2, mul_rn_f32(h3, k3)))))
                        vn0 = mul_rn_f32(s_v[lv] - dk0, beta)
                        h0 = fma_rn_f32(vn0, k0, h0)
                        h1 = fma_rn_f32(vn0, k1, h1)
                        h2 = fma_rn_f32(vn0, k2, h2)
                        h3 = fma_rn_f32(vn0, k3, h3)
                        _stg_cs_v4_u32_addr(addr0, float_as_u32(h0), float_as_u32(h1), float_as_u32(h2), float_as_u32(h3))
                        dq0 = _reduce_sum_w32(fma_rn_f32(h0, q0, fma_rn_f32(h1, q1, fma_rn_f32(h2, q2, mul_rn_f32(h3, q3)))))

                        # Row 1
                        h0 = mul_rn_f32(u32_as_float(u10), decay)
                        h1 = mul_rn_f32(u32_as_float(u11), decay)
                        h2 = mul_rn_f32(u32_as_float(u12), decay)
                        h3 = mul_rn_f32(u32_as_float(u13), decay)
                        dk1 = _reduce_sum_w32(fma_rn_f32(h0, k0, fma_rn_f32(h1, k1, fma_rn_f32(h2, k2, mul_rn_f32(h3, k3)))))
                        vn1 = mul_rn_f32(s_v[lv + row_step] - dk1, beta)
                        h0 = fma_rn_f32(vn1, k0, h0)
                        h1 = fma_rn_f32(vn1, k1, h1)
                        h2 = fma_rn_f32(vn1, k2, h2)
                        h3 = fma_rn_f32(vn1, k3, h3)
                        _stg_cs_v4_u32_addr(addr1, float_as_u32(h0), float_as_u32(h1), float_as_u32(h2), float_as_u32(h3))
                        dq1 = _reduce_sum_w32(fma_rn_f32(h0, q0, fma_rn_f32(h1, q1, fma_rn_f32(h2, q2, mul_rn_f32(h3, q3)))))

                        if lane == cutlass.Int32(0):
                            if cutlass.const_expr(fused_rmsnorm):
                                s_o[lv] = dq0
                                s_o[lv + row_step] = dq1
                            else:
                                _stg_u16_addr(
                                    out_base + cutlass.Uint64((out_head_off + cutlass.Int64(v0_g)) << cutlass.Int64(1)),
                                    _f32_to_bf16_u16(dq0),
                                )
                                _stg_u16_addr(
                                    out_base + cutlass.Uint64((out_head_off + cutlass.Int64(v1_g)) << cutlass.Int64(1)),
                                    _f32_to_bf16_u16(dq1),
                                )
                        lv = lv + row_step2
                else:
                    # ---------------------------------------------------------
                    # BF16 State: Half-warp (16 lanes x 8 bf16) = 1 row via 128-bit
                    # LDG.CS.128 / STG.CS.128 + 4-step SHFL.BFLY + SMEM Q/K
                    # (frees 16 regs/thread -> ~40 regs -> high occupancy + 128-bit LSU!).
                    # ---------------------------------------------------------
                    # Warp 0 writes normalized Q/K (128 floats each) into SMEM once.
                    if warp == cutlass.Int32(0):
                        b4 = lane * cutlass.Int32(4)
                        s_q[b4 + 0] = q0; s_q[b4 + 1] = q1; s_q[b4 + 2] = q2; s_q[b4 + 3] = q3
                        s_k[b4 + 0] = k0; s_k[b4 + 1] = k1; s_k[b4 + 2] = k2; s_k[b4 + 3] = k3
                    cute.arch.barrier()

                    hw_id = tidx >> cutlass.Int32(4)
                    hw_lane = tidx & cutlass.Int32(15)
                    n_hw = threads // 16
                    hw_step = cutlass.Int32(n_hw)
                    hw_step2 = cutlass.Int32(n_hw * 2)
                    k_off8 = hw_lane * cutlass.Int32(8)
                    lane_h_byte = cutlass.Uint64(cutlass.Int64(hw_lane) << cutlass.Int64(4))

                    lv = hw_id
                    while lv + hw_step < v_per_cta:
                        v0_g = v_base + lv
                        v1_g = v_base + lv + hw_step
                        addr0 = state_head_addr + cutlass.Uint64(cutlass.Int64(v0_g) << cutlass.Int64(8)) + lane_h_byte
                        addr1 = state_head_addr + cutlass.Uint64(cutlass.Int64(v1_g) << cutlass.Int64(8)) + lane_h_byte

                        # 2x 128-bit streaming loads back-to-back (512 B/half-warp = 1 KiB/warp in flight!)
                        u00, u01, u02, u03 = _ldg_cs_v4_u32_addr(addr0)
                        u10, u11, u12, u13 = _ldg_cs_v4_u32_addr(addr1)

                        # Row 0 (stream K from SMEM, immediate STG.CS.128, then stream Q from SMEM)
                        h0, h1 = unpack_bf16x2_to_f32_pair(u00)
                        h2, h3 = unpack_bf16x2_to_f32_pair(u01)
                        h4, h5 = unpack_bf16x2_to_f32_pair(u02)
                        h6, h7 = unpack_bf16x2_to_f32_pair(u03)
                        h0 = mul_rn_f32(h0, decay); h1 = mul_rn_f32(h1, decay)
                        h2 = mul_rn_f32(h2, decay); h3 = mul_rn_f32(h3, decay)
                        h4 = mul_rn_f32(h4, decay); h5 = mul_rn_f32(h5, decay)
                        h6 = mul_rn_f32(h6, decay); h7 = mul_rn_f32(h7, decay)
                        sk0 = s_k[k_off8 + 0]; sk1 = s_k[k_off8 + 1]
                        sk2 = s_k[k_off8 + 2]; sk3 = s_k[k_off8 + 3]
                        sk4 = s_k[k_off8 + 4]; sk5 = s_k[k_off8 + 5]
                        sk6 = s_k[k_off8 + 6]; sk7 = s_k[k_off8 + 7]
                        dk = fma_rn_f32(h0, sk0, fma_rn_f32(h1, sk1, fma_rn_f32(h2, sk2, mul_rn_f32(h3, sk3))))
                        dk = fma_rn_f32(h4, sk4, fma_rn_f32(h5, sk5, fma_rn_f32(h6, sk6, fma_rn_f32(h7, sk7, dk))))
                        dk0 = _reduce_sum_w16(dk)
                        vn0 = mul_rn_f32(s_v[lv] - dk0, beta)
                        h0 = fma_rn_f32(vn0, sk0, h0); h1 = fma_rn_f32(vn0, sk1, h1)
                        h2 = fma_rn_f32(vn0, sk2, h2); h3 = fma_rn_f32(vn0, sk3, h3)
                        h4 = fma_rn_f32(vn0, sk4, h4); h5 = fma_rn_f32(vn0, sk5, h5)
                        h6 = fma_rn_f32(vn0, sk6, h6); h7 = fma_rn_f32(vn0, sk7, h7)
                        _stg_cs_v4_u32_addr(
                            addr0,
                            f32x2_to_bf16x2(h0, h1),
                            f32x2_to_bf16x2(h2, h3),
                            f32x2_to_bf16x2(h4, h5),
                            f32x2_to_bf16x2(h6, h7),
                        )
                        dq = fma_rn_f32(h0, s_q[k_off8 + 0], fma_rn_f32(h1, s_q[k_off8 + 1], fma_rn_f32(h2, s_q[k_off8 + 2], mul_rn_f32(h3, s_q[k_off8 + 3]))))
                        dq = fma_rn_f32(h4, s_q[k_off8 + 4], fma_rn_f32(h5, s_q[k_off8 + 5], fma_rn_f32(h6, s_q[k_off8 + 6], fma_rn_f32(h7, s_q[k_off8 + 7], dq))))
                        dq0 = _reduce_sum_w16(dq)

                        # Row 1
                        h0, h1 = unpack_bf16x2_to_f32_pair(u10)
                        h2, h3 = unpack_bf16x2_to_f32_pair(u11)
                        h4, h5 = unpack_bf16x2_to_f32_pair(u12)
                        h6, h7 = unpack_bf16x2_to_f32_pair(u13)
                        h0 = mul_rn_f32(h0, decay); h1 = mul_rn_f32(h1, decay)
                        h2 = mul_rn_f32(h2, decay); h3 = mul_rn_f32(h3, decay)
                        h4 = mul_rn_f32(h4, decay); h5 = mul_rn_f32(h5, decay)
                        h6 = mul_rn_f32(h6, decay); h7 = mul_rn_f32(h7, decay)
                        dk = fma_rn_f32(h0, sk0, fma_rn_f32(h1, sk1, fma_rn_f32(h2, sk2, mul_rn_f32(h3, sk3))))
                        dk = fma_rn_f32(h4, sk4, fma_rn_f32(h5, sk5, fma_rn_f32(h6, sk6, fma_rn_f32(h7, sk7, dk))))
                        dk1 = _reduce_sum_w16(dk)
                        vn1 = mul_rn_f32(s_v[lv + hw_step] - dk1, beta)
                        h0 = fma_rn_f32(vn1, sk0, h0); h1 = fma_rn_f32(vn1, sk1, h1)
                        h2 = fma_rn_f32(vn1, sk2, h2); h3 = fma_rn_f32(vn1, sk3, h3)
                        h4 = fma_rn_f32(vn1, sk4, h4); h5 = fma_rn_f32(vn1, sk5, h5)
                        h6 = fma_rn_f32(vn1, sk6, h6); h7 = fma_rn_f32(vn1, sk7, h7)
                        _stg_cs_v4_u32_addr(
                            addr1,
                            f32x2_to_bf16x2(h0, h1),
                            f32x2_to_bf16x2(h2, h3),
                            f32x2_to_bf16x2(h4, h5),
                            f32x2_to_bf16x2(h6, h7),
                        )
                        dq = fma_rn_f32(h0, s_q[k_off8 + 0], fma_rn_f32(h1, s_q[k_off8 + 1], fma_rn_f32(h2, s_q[k_off8 + 2], mul_rn_f32(h3, s_q[k_off8 + 3]))))
                        dq = fma_rn_f32(h4, s_q[k_off8 + 4], fma_rn_f32(h5, s_q[k_off8 + 5], fma_rn_f32(h6, s_q[k_off8 + 6], fma_rn_f32(h7, s_q[k_off8 + 7], dq))))
                        dq1 = _reduce_sum_w16(dq)

                        if hw_lane == cutlass.Int32(0):
                            if cutlass.const_expr(fused_rmsnorm):
                                s_o[lv] = dq0
                                s_o[lv + hw_step] = dq1
                            else:
                                _stg_u16_addr(
                                    out_base + cutlass.Uint64((out_head_off + cutlass.Int64(v0_g)) << cutlass.Int64(1)),
                                    _f32_to_bf16_u16(dq0),
                                )
                                _stg_u16_addr(
                                    out_base + cutlass.Uint64((out_head_off + cutlass.Int64(v1_g)) << cutlass.Int64(1)),
                                    _f32_to_bf16_u16(dq1),
                                )
                        lv = lv + hw_step2

                # -------------------------------------------------------------
                # Fused Gated-RMSNorm Epilogue: y[v] = (o[v] * rstd * w[v]) * silu(z[v])
                # -------------------------------------------------------------
                if cutlass.const_expr(fused_rmsnorm and cluster_v == 1):
                    cute.arch.barrier()
                    if tidx < cutlass.Int32(_HEAD_DIM):
                        ov = s_o[tidx]
                        w_sq = _reduce_sum_w32(mul_rn_f32(ov, ov))
                        if lane == cutlass.Int32(0):
                            s_sq[warp] = w_sq
                    cute.arch.barrier()
                    if tidx < cutlass.Int32(_HEAD_DIM):
                        ov = s_o[tidx]
                        total_sq = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3])
                        rstd = div_rn_f32(
                            cutlass.Float32(1.0),
                            _sqrt_rn_f32(fma_rn_f32(total_sq, cutlass.Float32(1.0 / 128.0), norm_eps)),
                        )
                        nw = _load_bf16_or_f32(_ptr_to_u64(norm_w.iterator), cutlass.Int64(tidx), norm_w_is_f32)
                        z_off = (
                            cutlass.Int64(batch_i) * cutlass.Int64(stride_z_row)
                            + cutlass.Int64(z_col_off + i_hv * _HEAD_DIM + tidx)
                        )
                        zv = _bf16_u16_to_f32(_ldg_u16_addr(_ptr_to_u64(z_buf.iterator) + cutlass.Uint64(z_off << cutlass.Int64(1))))
                        yv = mul_rn_f32(mul_rn_f32(mul_rn_f32(ov, rstd), nw), _silu_f32(zv))
                        _stg_u16_addr(
                            out_base + cutlass.Uint64((out_head_off + cutlass.Int64(tidx)) << cutlass.Int64(1)),
                            _f32_to_bf16_u16(yv),
                        )

                if cutlass.const_expr(fused_rmsnorm and cluster_v == 4):
                    # Each CTA holds 32 o[v] values in s_o[0..31]; warp 0 reduces partial sq.
                    cute.arch.barrier()
                    if tidx < cutlass.Int32(32):
                        ov = s_o[tidx]
                        local_sq = _reduce_sum_w32(mul_rn_f32(ov, ov))
                        if tidx == cutlass.Int32(0):
                            s_sq[0] = local_sq
                    # Cluster sync: publish s_sq[0] across all 4 CTAs via DSMEM.
                    _cluster_arrive()
                    _cluster_wait()
                    if tidx < cutlass.Int32(32):
                        s_sq_addr = cutlass.Uint32(s_sq.iterator.toint())
                        sq0 = _lds_cluster_f32(_mapa_shared_cluster_u32(s_sq_addr, cutlass.Uint32(0)))
                        sq1 = _lds_cluster_f32(_mapa_shared_cluster_u32(s_sq_addr, cutlass.Uint32(1)))
                        sq2 = _lds_cluster_f32(_mapa_shared_cluster_u32(s_sq_addr, cutlass.Uint32(2)))
                        sq3 = _lds_cluster_f32(_mapa_shared_cluster_u32(s_sq_addr, cutlass.Uint32(3)))
                        total_sq = (sq0 + sq1) + (sq2 + sq3)
                        rstd = div_rn_f32(
                            cutlass.Float32(1.0),
                            _sqrt_rn_f32(fma_rn_f32(total_sq, cutlass.Float32(1.0 / 128.0), norm_eps)),
                        )
                        v_g = v_base + tidx
                        ov = s_o[tidx]
                        nw = _load_bf16_or_f32(_ptr_to_u64(norm_w.iterator), cutlass.Int64(v_g), norm_w_is_f32)
                        z_off = (
                            cutlass.Int64(batch_i) * cutlass.Int64(stride_z_row)
                            + cutlass.Int64(z_col_off + i_hv * _HEAD_DIM + v_g)
                        )
                        zv = _bf16_u16_to_f32(_ldg_u16_addr(_ptr_to_u64(z_buf.iterator) + cutlass.Uint64(z_off << cutlass.Int64(1))))
                        yv = mul_rn_f32(mul_rn_f32(mul_rn_f32(ov, rstd), nw), _silu_f32(zv))
                        _stg_u16_addr(
                            out_base + cutlass.Uint64((out_head_off + cutlass.Int64(v_g)) << cutlass.Int64(1)),
                            _f32_to_bf16_u16(yv),
                        )
                    # Wait for all peer DSMEM reads before any CTA exits and frees SMEM.
                    _cluster_arrive()
                    _cluster_wait()

    @cute.jit
    def _entry(
        mixed_qkv: cute.Tensor,
        a_buf: cute.Tensor,
        b_buf: cute.Tensor,
        A_log: cute.Tensor,
        dt_bias: cute.Tensor,
        ssm_states: cute.Tensor,
        ssm_state_indices: cute.Tensor,
        z_buf: cute.Tensor,
        norm_w: cute.Tensor,
        out: cute.Tensor,
        B: cutlass.Int32,
        H: cutlass.Int32,
        HV: cutlass.Int32,
        num_slots: cutlass.Int32,
        stride_qkv_row: cutlass.Int32,
        stride_a_row: cutlass.Int32,
        a_col_off: cutlass.Int32,
        stride_b_row: cutlass.Int32,
        b_col_off: cutlass.Int32,
        stride_state_slot: cutlass.Int64,
        stride_z_row: cutlass.Int32,
        z_col_off: cutlass.Int32,
        scale: cutlass.Float32,
        norm_eps: cutlass.Float32,
        use_qk_l2norm: cutlass.Int32,
        idx_is_i64: cutlass.Int32,
        a_log_is_f32: cutlass.Int32,
        dt_bias_is_f32: cutlass.Int32,
        norm_w_is_f32: cutlass.Int32,
        split_v: cutlass.Int32,
        pad_slot_id: cutlass.Int32,
        pdl: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        gy = cutlass.Int32(cluster_v) if cutlass.const_expr(fused_rmsnorm) else split_v
        gx = B * HV
        if gx > cutlass.Int32(0):
            if cutlass.const_expr(cluster_v > 1):
                if pdl != cutlass.Int32(0):
                    _gdn_decode_kernel(
                        mixed_qkv, a_buf, b_buf, A_log, dt_bias, ssm_states, ssm_state_indices,
                        z_buf, norm_w, out,
                        B, H, HV, num_slots,
                        stride_qkv_row, stride_a_row, a_col_off, stride_b_row, b_col_off,
                        stride_state_slot, stride_z_row, z_col_off,
                        scale, norm_eps, use_qk_l2norm,
                        idx_is_i64, a_log_is_f32, dt_bias_is_f32, norm_w_is_f32,
                        split_v, pad_slot_id, pdl,
                    ).launch(
                        grid=[gx, gy, 1],
                        block=[threads, 1, 1],
                        cluster=[1, cluster_v, 1],
                        stream=stream,
                        use_pdl=True,
                    )
                else:
                    _gdn_decode_kernel(
                        mixed_qkv, a_buf, b_buf, A_log, dt_bias, ssm_states, ssm_state_indices,
                        z_buf, norm_w, out,
                        B, H, HV, num_slots,
                        stride_qkv_row, stride_a_row, a_col_off, stride_b_row, b_col_off,
                        stride_state_slot, stride_z_row, z_col_off,
                        scale, norm_eps, use_qk_l2norm,
                        idx_is_i64, a_log_is_f32, dt_bias_is_f32, norm_w_is_f32,
                        split_v, pad_slot_id, pdl,
                    ).launch(
                        grid=[gx, gy, 1],
                        block=[threads, 1, 1],
                        cluster=[1, cluster_v, 1],
                        stream=stream,
                        use_pdl=False,
                    )
            else:
                if pdl != cutlass.Int32(0):
                    _gdn_decode_kernel(
                        mixed_qkv, a_buf, b_buf, A_log, dt_bias, ssm_states, ssm_state_indices,
                        z_buf, norm_w, out,
                        B, H, HV, num_slots,
                        stride_qkv_row, stride_a_row, a_col_off, stride_b_row, b_col_off,
                        stride_state_slot, stride_z_row, z_col_off,
                        scale, norm_eps, use_qk_l2norm,
                        idx_is_i64, a_log_is_f32, dt_bias_is_f32, norm_w_is_f32,
                        split_v, pad_slot_id, pdl,
                    ).launch(
                        grid=[gx, gy, 1],
                        block=[threads, 1, 1],
                        stream=stream,
                        use_pdl=True,
                    )
                else:
                    _gdn_decode_kernel(
                        mixed_qkv, a_buf, b_buf, A_log, dt_bias, ssm_states, ssm_state_indices,
                        z_buf, norm_w, out,
                        B, H, HV, num_slots,
                        stride_qkv_row, stride_a_row, a_col_off, stride_b_row, b_col_off,
                        stride_state_slot, stride_z_row, z_col_off,
                        scale, norm_eps, use_qk_l2norm,
                        idx_is_i64, a_log_is_f32, dt_bias_is_f32, norm_w_is_f32,
                        split_v, pad_slot_id, pdl,
                    ).launch(
                        grid=[gx, gy, 1],
                        block=[threads, 1, 1],
                        stream=stream,
                        use_pdl=False,
                    )

    return _entry


sm100_gdn_decode_fp32_plain = _make_gdn_decode_kernel(state_bf16=False, fused_rmsnorm=False, cluster_v=1)
sm100_gdn_decode_fp32_rmsnorm = _make_gdn_decode_kernel(state_bf16=False, fused_rmsnorm=True, cluster_v=1)
sm100_gdn_decode_fp32_rmsnorm_c4 = _make_gdn_decode_kernel(state_bf16=False, fused_rmsnorm=True, cluster_v=4)
sm100_gdn_decode_bf16_plain = _make_gdn_decode_kernel(state_bf16=True, fused_rmsnorm=False, cluster_v=1)
sm100_gdn_decode_bf16_rmsnorm = _make_gdn_decode_kernel(state_bf16=True, fused_rmsnorm=True, cluster_v=1)
sm100_gdn_decode_bf16_rmsnorm_c4 = _make_gdn_decode_kernel(state_bf16=True, fused_rmsnorm=True, cluster_v=4)


# =============================================================================
# Kernel Family B: Warp-Level Zero-Barrier Causal Conv1D Decode Update (v2)
# =============================================================================

@cute.jit
def _conv_pair_step(
    uA: cutlass.Uint32,
    uB: cutlass.Uint32,
    uC: cutlass.Uint32,
    x_pair: cutlass.Uint32,
    w_base_addr: cutlass.Uint64,
    bias_base_addr: cutlass.Uint64,
    has_bias: cutlass.Int32,
    silu_act: cutlass.Int32,
):
    """Compute 2 consecutive channels of W=4 BF16 causal Conv1D in exact FP32 + 6-op state shift."""
    s0_e, s1_e = unpack_bf16x2_to_f32_pair(uA)
    s2_e, s0_o = unpack_bf16x2_to_f32_pair(uB)
    s1_o, s2_o = unpack_bf16x2_to_f32_pair(uC)
    x_e, x_o = unpack_bf16x2_to_f32_pair(x_pair)

    # 2 channels x 4 bf16 weights = 16 bytes -> single L1-cached LDG.NC.128!
    wp0, wp1, wp2, wp3 = _ldg_nc_v4_u32_addr(w_base_addr)
    w0_e, w1_e = unpack_bf16x2_to_f32_pair(wp0)
    w2_e, w3_e = unpack_bf16x2_to_f32_pair(wp1)
    w0_o, w1_o = unpack_bf16x2_to_f32_pair(wp2)
    w2_o, w3_o = unpack_bf16x2_to_f32_pair(wp3)

    acc_e = cutlass.Float32(0.0)
    acc_o = cutlass.Float32(0.0)
    if has_bias != cutlass.Int32(0):
        # Load bias as 2x u16 so odd 2B-aligned BF16 slices (conv_bias[1:]) never fault.
        acc_e = _bf16_u16_to_f32(_ldg_u16_addr(bias_base_addr))
        acc_o = _bf16_u16_to_f32(_ldg_u16_addr(bias_base_addr + cutlass.Uint64(2)))

    acc_e = fma_rn_f32(s0_e, w0_e, acc_e)
    acc_e = fma_rn_f32(s1_e, w1_e, acc_e)
    acc_e = fma_rn_f32(s2_e, w2_e, acc_e)
    acc_e = fma_rn_f32(x_e, w3_e, acc_e)

    acc_o = fma_rn_f32(s0_o, w0_o, acc_o)
    acc_o = fma_rn_f32(s1_o, w1_o, acc_o)
    acc_o = fma_rn_f32(s2_o, w2_o, acc_o)
    acc_o = fma_rn_f32(x_o, w3_o, acc_o)

    if silu_act != cutlass.Int32(0):
        acc_e = _silu_f32(acc_e)
        acc_o = _silu_f32(acc_o)

    out_pair = f32x2_to_bf16x2(acc_e, acc_o)
    # Bit-exact raw-halfword shift: (s0, s1, s2) -> (s1, s2, x) for both even & odd channels!
    new_uA = (uA >> cutlass.Uint32(16)) | ((uB & cutlass.Uint32(0xFFFF)) << cutlass.Uint32(16))
    new_uB = (x_pair & cutlass.Uint32(0xFFFF)) | ((uC & cutlass.Uint32(0xFFFF)) << cutlass.Uint32(16))
    new_uC = (uC >> cutlass.Uint32(16)) | (x_pair & cutlass.Uint32(0xFFFF0000))
    return out_pair, new_uA, new_uB, new_uC


@cute.kernel
def _sm100_gdn_conv1d_update_kernel(
    mixed_qkvz: cute.Tensor,
    conv_state: cute.Tensor,
    conv_weight: cute.Tensor,
    conv_bias: cute.Tensor,
    conv_state_indices: cute.Tensor,
    out_qkv: cute.Tensor,
    B: cutlass.Int32,
    qkv_dim: cutlass.Int32,
    num_slots: cutlass.Int32,
    stride_qkvz_row: cutlass.Int32,
    stride_state_slot: cutlass.Int64,
    has_bias: cutlass.Int32,
    silu_act: cutlass.Int32,
    pad_slot_id: cutlass.Int32,
    idx_is_i64: cutlass.Int32,
    can_vec128: cutlass.Int32,
    pdl: cutlass.Int32,
):
    """Single-warp-per-CTA (32 threads, 256 channels = 8 ch/lane) W=4 causal Conv1D update.

    Zero CTA bar.sync barriers (warp-only sync_warp), 1.5 KiB SMEM (`384 x uint32`),
    100% coalesced 128-bit LDG/STG when `can_vec128 != 0` with 2B-safe scalar fallback.
    """
    lane, _, _ = cute.arch.thread_idx()
    batch_i, tile_c, _ = cute.arch.block_idx()

    smem = cutlass.utils.SmemAllocator()
    # 256 channels x 3 bf16 = 768 bf16 = 384 uint32 (1,536 bytes)
    s_st = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((384,)), byte_alignment=16)

    pdl_prologue_gated(pdl, lane, cutlass.Int32(1))

    if batch_i < B:
        c0 = tile_c * cutlass.Int32(_CONV_TILE_C)
        c_end = c0 + cutlass.Int32(_CONV_TILE_C)
        if c_end > qkv_dim:
            c_end = qkv_dim
        full_tile = (can_vec128 != cutlass.Int32(0)) and ((c0 + cutlass.Int32(_CONV_TILE_C)) <= qkv_dim)

        qkvz_row_addr = _ptr_to_u64(mixed_qkvz.iterator) + cutlass.Uint64(
            (cutlass.Int64(batch_i) * cutlass.Int64(stride_qkvz_row)) << cutlass.Int64(1)
        )
        out_row_addr = _ptr_to_u64(out_qkv.iterator) + cutlass.Uint64(
            (cutlass.Int64(batch_i) * cutlass.Int64(qkv_dim)) << cutlass.Int64(1)
        )

        slot = _load_state_idx(_ptr_to_u64(conv_state_indices.iterator), batch_i, idx_is_i64)
        valid_slot = (
            slot >= cutlass.Int64(0)
            and slot < cutlass.Int64(num_slots)
            and slot != cutlass.Int64(pad_slot_id)
        )

        # Padded / invalid slot: copy x unchanged to out_qkv, NEVER touch conv_state.
        if not valid_slot:
            if full_tile:
                off16 = cutlass.Uint64((cutlass.Int64(c0) << cutlass.Int64(1)) + (cutlass.Int64(lane) << cutlass.Int64(4)))
                v0, v1, v2, v3 = _ldg_v4_u32_addr(qkvz_row_addr + off16)
                _stg_v4_u32_addr(out_row_addr + off16, v0, v1, v2, v3)
            else:
                c = c0 + lane
                while c < c_end:
                    xv = _ldg_u16_addr(qkvz_row_addr + cutlass.Uint64(cutlass.Int64(c) << cutlass.Int64(1)))
                    _stg_u16_addr(out_row_addr + cutlass.Uint64(cutlass.Int64(c) << cutlass.Int64(1)), xv)
                    c = c + cutlass.Int32(32)
        else:
            state_slot_addr = _ptr_to_u64(conv_state.iterator) + cutlass.Uint64(
                (slot * stride_state_slot) << cutlass.Int64(1)
            )
            weight_base = _ptr_to_u64(conv_weight.iterator)
            bias_base = _ptr_to_u64(conv_bias.iterator)

            if full_tile:
                # 1) Direct 128-bit load of x[c0 + lane*8 .. +7] into 4 u32 regs (ZERO SMEM!)
                off_x = cutlass.Uint64((cutlass.Int64(c0) << cutlass.Int64(1)) + (cutlass.Int64(lane) << cutlass.Int64(4)))
                xw0, xw1, xw2, xw3 = _ldg_v4_u32_addr(qkvz_row_addr + off_x)

                # 2) Coalesced 128-bit streaming load of 1,536 B conv_state into s_st[0..383]
                #    3 chunks of 512 B (32 lanes x 16 B) -> 100% coalesced!
                st_tile_addr = state_slot_addr + cutlass.Uint64(cutlass.Int64(c0) * cutlass.Int64(6))
                for chunk in cutlass.range_constexpr(3):
                    g_off = cutlass.Uint64((cutlass.Int64(chunk * 32) + cutlass.Int64(lane)) << cutlass.Int64(4))
                    a0, a1, a2, a3 = _ldg_cs_v4_u32_addr(st_tile_addr + g_off)
                    s_off = (cutlass.Int32(chunk * 32) + lane) * cutlass.Int32(4)
                    s_st[s_off + 0] = a0
                    s_st[s_off + 1] = a1
                    s_st[s_off + 2] = a2
                    s_st[s_off + 3] = a3
                sync_warp()

                # 3) Each lane owns 8 consecutive channels = 4 pairs = 12 uint32 in s_st[lane*12 .. +11]!
                sb = lane * cutlass.Int32(12)
                c_lane = c0 + lane * cutlass.Int32(8)
                w_lane_addr = weight_base + cutlass.Uint64(cutlass.Int64(c_lane) * cutlass.Int64(8))
                b_lane_addr = bias_base + cutlass.Uint64(cutlass.Int64(c_lane) << cutlass.Int64(1))

                out0, n00, n01, n02 = _conv_pair_step(
                    s_st[sb + 0], s_st[sb + 1], s_st[sb + 2], xw0,
                    w_lane_addr + cutlass.Uint64(0), b_lane_addr + cutlass.Uint64(0),
                    has_bias, silu_act,
                )
                out1, n10, n11, n12 = _conv_pair_step(
                    s_st[sb + 3], s_st[sb + 4], s_st[sb + 5], xw1,
                    w_lane_addr + cutlass.Uint64(16), b_lane_addr + cutlass.Uint64(4),
                    has_bias, silu_act,
                )
                out2, n20, n21, n22 = _conv_pair_step(
                    s_st[sb + 6], s_st[sb + 7], s_st[sb + 8], xw2,
                    w_lane_addr + cutlass.Uint64(32), b_lane_addr + cutlass.Uint64(8),
                    has_bias, silu_act,
                )
                out3, n30, n31, n32 = _conv_pair_step(
                    s_st[sb + 9], s_st[sb + 10], s_st[sb + 11], xw3,
                    w_lane_addr + cutlass.Uint64(48), b_lane_addr + cutlass.Uint64(12),
                    has_bias, silu_act,
                )

                # 4) Direct 128-bit store of out_qkv[c0 + lane*8 .. +7] (ZERO SMEM!)
                _stg_v4_u32_addr(out_row_addr + off_x, out0, out1, out2, out3)

                # 5) Write shifted state back to s_st & issue 3 coalesced 128-bit streaming stores!
                s_st[sb + 0] = n00; s_st[sb + 1] = n01; s_st[sb + 2] = n02
                s_st[sb + 3] = n10; s_st[sb + 4] = n11; s_st[sb + 5] = n12
                s_st[sb + 6] = n20; s_st[sb + 7] = n21; s_st[sb + 8] = n22
                s_st[sb + 9] = n30; s_st[sb + 10] = n31; s_st[sb + 11] = n32
                sync_warp()

                for chunk in cutlass.range_constexpr(3):
                    s_off = (cutlass.Int32(chunk * 32) + lane) * cutlass.Int32(4)
                    g_off = cutlass.Uint64((cutlass.Int64(chunk * 32) + cutlass.Int64(lane)) << cutlass.Int64(4))
                    _stg_cs_v4_u32_addr(
                        st_tile_addr + g_off,
                        s_st[s_off + 0], s_st[s_off + 1], s_st[s_off + 2], s_st[s_off + 3],
                    )
            else:
                # 2B-aligned scalar fallback for tail channels or unaligned slices (zero OOB/misalign).
                c = c0 + lane
                while c < c_end:
                    x_u = _ldg_u16_addr(qkvz_row_addr + cutlass.Uint64(cutlass.Int64(c) << cutlass.Int64(1)))
                    st_c_addr = state_slot_addr + cutlass.Uint64(cutlass.Int64(c) * cutlass.Int64(6))
                    s0_u = _ldg_u16_addr(st_c_addr)
                    s1_u = _ldg_u16_addr(st_c_addr + cutlass.Uint64(2))
                    s2_u = _ldg_u16_addr(st_c_addr + cutlass.Uint64(4))
                    w_c_addr = weight_base + cutlass.Uint64(cutlass.Int64(c) * cutlass.Int64(8))
                    w0 = _bf16_u16_to_f32(_ldg_u16_addr(w_c_addr))
                    w1 = _bf16_u16_to_f32(_ldg_u16_addr(w_c_addr + cutlass.Uint64(2)))
                    w2 = _bf16_u16_to_f32(_ldg_u16_addr(w_c_addr + cutlass.Uint64(4)))
                    w3 = _bf16_u16_to_f32(_ldg_u16_addr(w_c_addr + cutlass.Uint64(6)))
                    acc = cutlass.Float32(0.0)
                    if has_bias != cutlass.Int32(0):
                        acc = _bf16_u16_to_f32(_ldg_u16_addr(bias_base + cutlass.Uint64(cutlass.Int64(c) << cutlass.Int64(1))))
                    acc = fma_rn_f32(_bf16_u16_to_f32(s0_u), w0, acc)
                    acc = fma_rn_f32(_bf16_u16_to_f32(s1_u), w1, acc)
                    acc = fma_rn_f32(_bf16_u16_to_f32(s2_u), w2, acc)
                    acc = fma_rn_f32(_bf16_u16_to_f32(x_u), w3, acc)
                    if silu_act != cutlass.Int32(0):
                        acc = _silu_f32(acc)
                    _stg_u16_addr(out_row_addr + cutlass.Uint64(cutlass.Int64(c) << cutlass.Int64(1)), _f32_to_bf16_u16(acc))
                    _stg_u16_addr(st_c_addr, s1_u)
                    _stg_u16_addr(st_c_addr + cutlass.Uint64(2), s2_u)
                    _stg_u16_addr(st_c_addr + cutlass.Uint64(4), x_u)
                    c = c + cutlass.Int32(32)


@cute.jit
def sm100_gdn_conv1d_update(
    mixed_qkvz: cute.Tensor,
    conv_state: cute.Tensor,
    conv_weight: cute.Tensor,
    conv_bias: cute.Tensor,
    conv_state_indices: cute.Tensor,
    out_qkv: cute.Tensor,
    B: cutlass.Int32,
    qkv_dim: cutlass.Int32,
    num_slots: cutlass.Int32,
    stride_qkvz_row: cutlass.Int32,
    stride_state_slot: cutlass.Int64,
    has_bias: cutlass.Int32,
    silu_act: cutlass.Int32,
    pad_slot_id: cutlass.Int32,
    idx_is_i64: cutlass.Int32,
    can_vec128: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    if B > cutlass.Int32(0) and qkv_dim > cutlass.Int32(0):
        gy = (qkv_dim + cutlass.Int32(_CONV_TILE_C - 1)) // cutlass.Int32(_CONV_TILE_C)
        if pdl != cutlass.Int32(0):
            _sm100_gdn_conv1d_update_kernel(
                mixed_qkvz, conv_state, conv_weight, conv_bias, conv_state_indices, out_qkv,
                B, qkv_dim, num_slots, stride_qkvz_row, stride_state_slot,
                has_bias, silu_act, pad_slot_id, idx_is_i64, can_vec128, pdl,
            ).launch(
                grid=[B, gy, 1],
                block=[32, 1, 1],
                stream=stream,
                use_pdl=True,
            )
        else:
            _sm100_gdn_conv1d_update_kernel(
                mixed_qkvz, conv_state, conv_weight, conv_bias, conv_state_indices, out_qkv,
                B, qkv_dim, num_slots, stride_qkvz_row, stride_state_slot,
                has_bias, silu_act, pad_slot_id, idx_is_i64, can_vec128, pdl,
            ).launch(
                grid=[B, gy, 1],
                block=[32, 1, 1],
                stream=stream,
                use_pdl=False,
            )
