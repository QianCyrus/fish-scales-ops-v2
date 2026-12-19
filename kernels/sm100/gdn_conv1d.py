"""SM100 single-warp zero-barrier causal Conv1D decode update kernel."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.mma_sm120 import f32x2_to_bf16x2, fma_rn_f32
from kernels.common.quant_math import unpack_bf16x2_to_f32_pair
from kernels.common.sync import pdl_prologue_gated, sync_warp
from .gdn_decode import (
    _CONV_TILE_C,
    _bf16_u16_to_f32,
    _f32_to_bf16_u16,
    _ldg_cs_v4_u32_addr,
    _ldg_nc_v4_u32_addr,
    _ldg_u16_addr,
    _ldg_v4_u32_addr,
    _load_state_idx,
    _ptr_to_u64,
    _silu_f32,
    _stg_cs_v4_u32_addr,
    _stg_u16_addr,
    _stg_v4_u32_addr,
)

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
