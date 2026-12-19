"""SM120 TMA-pipelined d256 non-paged MXFP8 prefill attention kernel."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from kernels.common.epilogue import (
    fence_mbarrier_init_release,
    ldg32_nc,
    ldmatrix_x4,
    lds128,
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
    fma_rn_f32x2,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_launch_dependents_fence,
    pdl_wait_fence,
)
from .attn_prefill_ptx import (
    _BR,
    _P_EXP_BIAS_F32,
    _P_SCALE_UE8M0,
    _THREADS_D256,
    _bar_arrive_3_256,
    _bar_sync_3_256,
    _cp_async_cg_16_u32,
    _ex2_approx_f32_ord,
    _fp8x4_from_floats_ord,
    _inv_l_p256_f32,
    _ldg_nc_u8,
    _lds64_f32,
    _live_i32,
    _live_u32,
    _no_ifcvt_fence,
    _pack_p_reg_to_a,
    _stg128_cs_u32,
    _sts64_f32,
    _swizzle_off,
    _syncwarp,
    _warp_any_gt_075_pair,
    _wg_barrier_128,
    _wg_merge_alpha_f32,
)

@cute.jit
def _tma_load_k_d256(
    tma_k,
    mK_tma: cute.Tensor,
    sK_lo_g: cute.Tensor,
    sK_hi_g: cute.Tensor,
    mbar_ptr,
    mbar_u32: cutlass.Uint32,
    t64: cutlass.Int32,
    h_kv: cutlass.Int32,
    b: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Issue two 4D TMA (64x128 Swizzle<3,4,3>) copies for K[b, t64*64:(t64+1)*64, h_kv, 0:256].
    Must be called warp-uniformly by all 32 lanes (cute.copy elects lane 0 via elect.sync -1).
    """
    gK0 = cute.group_modes(
        cute.slice_(cute.local_tile(mK_tma, (64, 128, 1, 1), (t64, cutlass.Int32(0), h_kv, b)), (None, None, 0, 0)),
        0, 2,
    )
    gK1 = cute.group_modes(
        cute.slice_(cute.local_tile(mK_tma, (64, 128, 1, 1), (t64, cutlass.Int32(1), h_kv, b)), (None, None, 0, 0)),
        0, 2,
    )
    tKs0, tKg0 = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK_lo_g, gK0)
    tKs1, tKg1 = cpasync.tma_partition(tma_k, cutlass.Int32(0), cute.make_layout(1), sK_hi_g, gK1)
    if lane == cutlass.Int32(0):
        mbarrier_arrive_expect_tx_u32(mbar_u32, cutlass.Uint32(16384))
    cute.copy(tma_k, tKg0, tKs0, tma_bar_ptr=mbar_ptr)
    cute.copy(tma_k, tKg1, tKs1, tma_bar_ptr=mbar_ptr)


@cute.jit
def _tma_load_v_d256(
    tma_v,
    mV_tma: cute.Tensor,
    sV_lo_g: cute.Tensor,
    sV_hi_g: cute.Tensor,
    mbar_ptr,
    mbar_u32: cutlass.Uint32,
    t64: cutlass.Int32,
    h_kv: cutlass.Int32,
    b: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Issue two 4D TMA (128x64 Swizzle<2,4,3>) copies for V[b, 0:256, h_kv, t64*64:(t64+1)*64].
    Must be called warp-uniformly by all 32 lanes (cute.copy elects lane 0 via elect.sync -1).
    """
    gV0 = cute.group_modes(
        cute.slice_(cute.local_tile(mV_tma, (128, 64, 1, 1), (cutlass.Int32(0), t64, h_kv, b)), (None, None, 0, 0)),
        0, 2,
    )
    gV1 = cute.group_modes(
        cute.slice_(cute.local_tile(mV_tma, (128, 64, 1, 1), (cutlass.Int32(1), t64, h_kv, b)), (None, None, 0, 0)),
        0, 2,
    )
    tVs0, tVg0 = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV_lo_g, gV0)
    tVs1, tVg1 = cpasync.tma_partition(tma_v, cutlass.Int32(0), cute.make_layout(1), sV_hi_g, gV1)
    if lane == cutlass.Int32(0):
        mbarrier_arrive_expect_tx_u32(mbar_u32, cutlass.Uint32(16384))
    cute.copy(tma_v, tVg0, tVs0, tma_bar_ptr=mbar_ptr)
    cute.copy(tma_v, tVg1, tVs1, tma_bar_ptr=mbar_ptr)


@cute.kernel
def _mxfp8_attn_fwd_d256_kernel(
    tma_k,
    mK_tma: cute.Tensor,
    tma_v,
    mV_tma: cute.Tensor,
    sK_atom: cute.ComposedLayout,
    sV_atom: cute.ComposedLayout,
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    Ks_u8: cute.Tensor,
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
):
    """SM120 D=256 Round-4 4D-TMA fat-CTA kernel: 8 warps (2 warpgroups x 4M, strided Split-KV),
    Br=64, Bc=64, alternating K/V single-buffer 4D TMA pipeline (81 KiB SMEM, 1 CTA/SM, 2 warps/SP),
    early K-TMA issued before Softmax, 2-phase interleaved Softmax+PV, Issue #11 compliant fences,
    WG0/WG1 ping-pong stagger, and parallel 2-WG epilogue.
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

    # 82 KiB SMEM: 16 KiB shared s_Q + 2 x (16 KiB s_K + 16 KiB s_V) + 4 mbarriers + 1 KiB s_ml.
    smem = cutlass.utils.SmemAllocator()
    s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_BR * 256,)), byte_alignment=1024)
    s_K0_lo = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K0_hi = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_V0_lo = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_V0_hi = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_K1_lo = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_K1_hi = smem.allocate_tensor(cutlass.Uint8, sK_atom, byte_alignment=1024)
    s_V1_lo = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_V1_hi = smem.allocate_tensor(cutlass.Uint8, sV_atom, byte_alignment=1024)
    s_mbar = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((4,)), byte_alignment=128)
    s_ml = smem.allocate_tensor(cutlass.Float32, cute.make_layout((256,)), byte_alignment=128)

    s_K0_lo_g = cute.group_modes(s_K0_lo, 0, 2)
    s_K0_hi_g = cute.group_modes(s_K0_hi, 0, 2)
    s_V0_lo_g = cute.group_modes(s_V0_lo, 0, 2)
    s_V0_hi_g = cute.group_modes(s_V0_hi, 0, 2)
    s_K1_lo_g = cute.group_modes(s_K1_lo, 0, 2)
    s_K1_hi_g = cute.group_modes(s_K1_hi, 0, 2)
    s_V1_lo_g = cute.group_modes(s_V1_lo, 0, 2)
    s_V1_hi_g = cute.group_modes(s_V1_hi, 0, 2)

    s_Q_base = cutlass.Uint32(s_Q.iterator.toint())
    s_KV_base = cutlass.Uint32(s_K0_lo.iterator.toint())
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
    # - K uses Swizzle<3,4,3> on (64, 128) (two 8 KiB slabs for d=0..127 and d=128..255)
    # - V uses Swizzle<2,4,3> on (128, 64) (TMA SWIZZLE_64B: c16 ^ ((row >> 1) & 3))
    # - Q uses _swizzle_off(r, c, 256)
    b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    k_c16 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ (b_r16 & cutlass.Int32(7))
    k_base0 = (b_r16 << cutlass.Int32(7)) + (k_c16 << cutlass.Int32(4))
    v_c16 = ((lane >> cutlass.Int32(3)) & cutlass.Int32(1)) ^ ((b_r16 >> cutlass.Int32(1)) & cutlass.Int32(3))
    v_base0 = (b_r16 << cutlass.Int32(6)) + (v_c16 << cutlass.Int32(4))
    q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
    q_ldm_addr = s_Q_base + cutlass.Uint32(_swizzle_off(q_ldm_row, lane & cutlass.Int32(16), 256))
    k_ldm_addr = wg_k_base + cutlass.Uint32(k_base0)
    v_ldm_addr = wg_v_base + cutlass.Uint32(v_base0)

    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    eff_scale_log2 = softmax_scale_log2
    if softmax_scale_log2 == cutlass.Float32(0.0):
        eff_scale_log2 = cutlass.Float32(1.0)
    p_sf_u32 = cutlass.Uint32(_P_SCALE_UE8M0)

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

        q_tiles_per_head = seq_q >> cutlass.Int32(6)
        wu_per_batch = num_q_heads * q_tiles_per_head
        gqa_group = num_q_heads // num_kv_heads
        n_kv32_full = seq_k >> cutlass.Int32(5)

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
                bh_count = batch * num_q_heads
                qt_rev = wu // bh_count
                bh = wu - qt_rev * bh_count
                b = bh // num_q_heads
                h = bh - b * num_q_heads
                q_tile = (q_tiles_per_head - cutlass.Int32(1)) - qt_rev
            else:
                wu_per_kv = q_tiles_per_head * gqa_group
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

        # Cooperative 256-thread s_Q load (4 cp.async/thread!)
        qr0 = tidx >> cutlass.Int32(4)
        qc0 = (tidx & cutlass.Int32(15)) << cutlass.Int32(4)
        q_dst_p = s_Q_base + cutlass.Uint32(_swizzle_off(qr0, qc0, 256))
        q_byte_stride = cutlass.Int64(num_q_heads) * cutlass.Int64(256)
        q_src_p = cutlass.Uint64(Q_u32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_cta_min) + cutlass.Int64(qr0)) * q_byte_stride
            + cutlass.Int64((h << cutlass.Int32(8)) + qc0)
        )
        q_src_step = cutlass.Uint64(cutlass.Int64(16) * q_byte_stride)
        for _ in cutlass.range_constexpr(4):
            _cp_async_cg_16_u32(q_dst_p, q_src_p)
            q_dst_p = q_dst_p + cutlass.Uint32(4096)
            q_src_p = q_src_p + q_src_step
        cute.arch.cp_async_commit_group()

        # Vectorized Q UE8M0 scales
        Qs_addr = cutlass.Uint64(Qs_u8.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(seq_q >> cutlass.Int32(4)) + cutlass.Int64((q_tile << cutlass.Int32(2)) + warp))
            * cutlass.Int64(num_q_heads << cutlass.Int32(3))
            + cutlass.Int64(h << cutlass.Int32(3))
        )
        qs0 = ldg32_nc(Qs_addr)
        qs1 = ldg32_nc(Qs_addr + cutlass.Uint64(4))

        # KV tile counts
        n_kv32 = n_kv32_full
        if causal != cutlass.Int32(0):
            n_eff32 = ((q_cta_min + cutlass.Int32(63)) >> cutlass.Int32(5)) + cutlass.Int32(1)
            if n_eff32 < n_kv32:
                n_kv32 = n_eff32
        n_kv64 = (n_kv32 + cutlass.Int32(1)) >> cutlass.Int32(1)

        wg_t32_start = cutlass.Uint64(wg << cutlass.Int32(1))
        hkv_s0 = _live_i32(num_kv_heads)
        ks_s0 = cutlass.Uint64(hkv_s0 << cutlass.Int32(3))
        vs_s0 = cutlass.Uint64(hkv_s0)
        ks_ptr = cutlass.Uint64(Ks_u8.iterator.toint()) + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(n_kv32_full) * cutlass.Int64(hkv_s0 << cutlass.Int32(3))
            + cutlass.Int64(h_kv << cutlass.Int32(3))
        ) + wg_t32_start * ks_s0
        vs_ptr = cutlass.Uint64(Vs_u8.iterator.toint()) + cutlass.Uint64(
            cutlass.Int64(b) * cutlass.Int64(n_kv32_full) * cutlass.Int64(hkv_s0)
            + cutlass.Int64(h_kv)
        ) + wg_t32_start * vs_s0

        # Prologue 4D TMA for K[wg] + Ks[wg] scale preload (overlapped with s_Q load & pv_acc zeroing!)
        ks0_0 = cutlass.Uint32(0x7F7F7F7F)
        ks0_1 = cutlass.Uint32(0x7F7F7F7F)
        ks1_0 = cutlass.Uint32(0x7F7F7F7F)
        ks1_1 = cutlass.Uint32(0x7F7F7F7F)
        if wg < n_kv64:
            if warp == cutlass.Int32(0):
                if wg == cutlass.Int32(0):
                    _tma_load_k_d256(tma_k, mK_tma, s_K0_lo_g, s_K0_hi_g, s_mbar.iterator, mbar_k0_u32, wg, h_kv, b, lane)
                else:
                    _tma_load_k_d256(tma_k, mK_tma, s_K1_lo_g, s_K1_hi_g, s_mbar.iterator + 2, mbar_k1_u32, wg, h_kv, b, lane)
            t32_0 = wg << cutlass.Int32(1)
            ks0_0 = ldg32_nc(ks_ptr)
            ks0_1 = ldg32_nc(ks_ptr + cutlass.Uint64(4))
            if t32_0 + cutlass.Int32(1) < n_kv32:
                ks1_0 = ldg32_nc(ks_ptr + ks_s0)
                ks1_1 = ldg32_nc(ks_ptr + ks_s0 + cutlass.Uint64(4))
            ks_ptr = ks_ptr + (ks_s0 << cutlass.Uint64(2))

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
        if wg < n_kv64:
            mbarrier_wait_u32(my_mbar_k, cutlass.Int32(0))

        # One-shot half-tile ping-pong stagger: WG1 starts QK right as WG0 enters Softmax!
        if n_kv64 >= cutlass.Int32(2):
            if wg == cutlass.Int32(1):
                _bar_sync_3_256()

        k_phase = cutlass.Int32(1)
        v_phase = cutlass.Int32(0)
        t64 = wg
        while t64 < n_kv64:
            t32 = t64 << cutlass.Int32(1)
            has_sub1 = cutlass.Int32(0)
            if t32 + cutlass.Int32(1) < n_kv32:
                has_sub1 = cutlass.Int32(1)

            # 1. Async 4D TMA for V[t64] into free wg_v_base (warp 0 elects lane 0 -> zero LSU contention!)
            if warp == cutlass.Int32(0):
                if wg == cutlass.Int32(0):
                    _tma_load_v_d256(tma_v, mV_tma, s_V0_lo_g, s_V0_hi_g, s_mbar.iterator + 1, mbar_v0_u32, t64, h_kv, b, lane)
                else:
                    _tma_load_v_d256(tma_v, mV_tma, s_V1_lo_g, s_V1_hi_g, s_mbar.iterator + 3, mbar_v1_u32, t64, h_kv, b, lane)

            # 2. QK (OUTER-kb, INNER-np=0..3: K in two 8 KiB Swizzle<3,4,3> slabs!)
            q_cur = _live_u32(q_ldm_addr)
            k_cur = _live_u32(k_ldm_addr)
            for kb in cutlass.range_constexpr(8):
                q_off_kb = (q_cur ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 128)
                qa0, qa1, qa2, qa3 = ldmatrix_x4(q_off_kb)
                k_off_kb = (k_cur ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 8192)
                qsw = qs0 if kb < 4 else qs1
                ksw0 = ks0_0 if kb < 4 else ks0_1
                ksw1 = ks1_0 if kb < 4 else ks1_1
                for np in cutlass.range_constexpr(4):
                    b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 2048))
                    nt0 = np * 2
                    nt1 = nt0 + 1
                    ksw = ksw0 if np < 2 else ksw1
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

            # Release WG1 right as WG0 finishes iter-0 QK!
            if t64 == cutlass.Int32(0):
                if n_kv64 >= cutlass.Int32(2):
                    _bar_arrive_3_256()

            # 3. IMMEDIATELY release s_K (Issue #11 fence + WG barrier) and launch K[t64+2] TMA BEFORE Softmax!
            has_next = cutlass.Int32(0)
            next_has_sub1 = cutlass.Int32(0)
            t64_nxt = t64 + cutlass.Int32(2)
            if t64_nxt < n_kv64:
                has_next = cutlass.Int32(1)
                if t32 + cutlass.Int32(5) < n_kv32:
                    next_has_sub1 = cutlass.Int32(1)
                fence_proxy_async_cta()
                _wg_barrier_128(wg_bar)
                if warp == cutlass.Int32(0):
                    if wg == cutlass.Int32(0):
                        _tma_load_k_d256(tma_k, mK_tma, s_K0_lo_g, s_K0_hi_g, s_mbar.iterator, mbar_k0_u32, t64_nxt, h_kv, b, lane)
                    else:
                        _tma_load_k_d256(tma_k, mK_tma, s_K1_lo_g, s_K1_hi_g, s_mbar.iterator + 2, mbar_k1_u32, t64_nxt, h_kv, b, lane)

            # 4. Vectorized L1/L2-cached V scales
            hkv_vs = cutlass.Uint64(_live_i32(num_kv_heads))
            vs0 = _ldg_nc_u8(vs_ptr)
            vs1 = cutlass.Uint32(127)
            if has_sub1 != cutlass.Int32(0):
                vs1 = _ldg_nc_u8(vs_ptr + hkv_vs)
            vs_word = vs0 | (vs1 << cutlass.Uint32(8))
            vs_ptr = vs_ptr + (hkv_vs << cutlass.Uint64(2))

            # 5. Masking: odd-Sk sub1 tail + WG-uniform causal diagonal branch skip
            if has_sub1 == cutlass.Int32(0):
                _no_ifcvt_fence()
                for nt in cutlass.range_constexpr(4):
                    s_frag[nt + 4, 0] = neg_inf
                    s_frag[nt + 4, 1] = neg_inf
                    s_frag[nt + 4, 2] = neg_inf
                    s_frag[nt + 4, 3] = neg_inf
            if causal != cutlass.Int32(0):
                kv_col_start = t64 << cutlass.Int32(6)
                if kv_col_start + cutlass.Int32(64) > q_cta_min:
                    _no_ifcvt_fence()
                    q0 = q_row_base + row
                    q8 = q0 + cutlass.Int32(8)
                    kc_base = kv_col_start + (tid_g << cutlass.Int32(1))
                    for nt in cutlass.range_constexpr(8):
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

            if softmax_scale_log2 == cutlass.Float32(0.0):
                for nt in cutlass.range_constexpr(8):
                    for j in cutlass.range_constexpr(4):
                        if s_frag[nt, j] != neg_inf:
                            s_frag[nt, j] = s_frag[nt, j] * cutlass.Float32(0.0)

            # 6. Online softmax max reduction + alpha + warp-uniform pv_acc rescale skip
            lmax_lo = neg_inf
            lmax_hi = neg_inf
            for nt in cutlass.range_constexpr(8):
                lmax_lo = fmax_f32(lmax_lo, fmax_f32(s_frag[nt, 0], s_frag[nt, 1]))
                lmax_hi = fmax_f32(lmax_hi, fmax_f32(s_frag[nt, 2], s_frag[nt, 3]))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(2)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(2)))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(1)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(1)))

            # Lazy-rescale with exact FP8 headroom: 2^(8.0 + 0.75) = 430.5 < 448.0 (zero FP8 saturation!).
            # Skips BOTH alpha ex2s AND all 128 pv_acc FMULs whenever (lmax - m) * eff_scale_log2 <= 0.75.
            if m_lo == neg_inf:
                m_lo = lmax_lo
            if m_hi == neg_inf:
                m_hi = lmax_hi

            d_lo = (lmax_lo - m_lo) * eff_scale_log2
            d_hi = (lmax_hi - m_hi) * eff_scale_log2
            if _warp_any_gt_075_pair(d_lo, d_hi) != cutlass.Int32(0):
                _no_ifcvt_fence()
                alpha_lo = cutlass.Float32(1.0)
                if d_lo > cutlass.Float32(0.75):
                    alpha_lo = ex2_approx_f32(cutlass.Float32(0.0) - d_lo)
                    m_lo = lmax_lo
                alpha_hi = cutlass.Float32(1.0)
                if d_hi > cutlass.Float32(0.75):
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

            # 7. Softmax Phase 1 (kb=0: nt=0..3) directly preceding mbarrier_wait_v so ptxas hoists TRYWAIT into MUFU.EX2!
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

            # 8. Wait for V[t64] TMA (zero CTA barrier needed — mbarrier orders async->generic!)
            mbarrier_wait_u32(my_mbar_v, v_phase)
            v_phase = v_phase ^ cutlass.Int32(1)

            # 9. PV kb=0 (32 QMMAs) interleaved with Softmax kb=1 (16 MUFU.EX2)!
            u01_lo1 = cutlass.Uint32(0)
            u01_hi1 = cutlass.Uint32(0)
            u23_lo1 = cutlass.Uint32(0)
            u23_hi1 = cutlass.Uint32(0)
            v_kb0 = _live_u32(v_ldm_addr)
            for np in cutlass.range_constexpr(16):
                b00, b01, b10, b11 = ldmatrix_x4(v_kb0 + cutlass.Uint32(np * 1024))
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

            # 10. PV kb=1 (32 QMMAs) interleaved with lsum reduce + next Ks prefetch!
            a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo1, u01_hi1, u23_lo1, u23_hi1, lane)
            lsum_lo = lsum_lo0 + lsum_lo1
            lsum_hi = lsum_hi0 + lsum_hi1
            v_kb1 = _live_u32(v_ldm_addr ^ cutlass.Uint32(32))
            for np in cutlass.range_constexpr(16):
                b00, b01, b10, b11 = ldmatrix_x4(v_kb1 + cutlass.Uint32(np * 1024))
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
                if cutlass.const_expr(np == 2):
                    lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                    lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                    l_lo = l_lo + lsum_lo
                    l_hi = l_hi + lsum_hi
                if cutlass.const_expr(np == 4):
                    if has_next != cutlass.Int32(0):
                        ks_s1 = cutlass.Uint64(_live_i32(num_kv_heads) << cutlass.Int32(3))
                        ks0_0 = ldg32_nc(ks_ptr)
                        ks0_1 = ldg32_nc(ks_ptr + cutlass.Uint64(4))
                        if next_has_sub1 != cutlass.Int32(0):
                            ks1_0 = ldg32_nc(ks_ptr + ks_s1)
                            ks1_1 = ldg32_nc(ks_ptr + ks_s1 + cutlass.Uint64(4))
                        else:
                            ks1_0 = cutlass.Uint32(0x7F7F7F7F)
                            ks1_1 = cutlass.Uint32(0x7F7F7F7F)
                        ks_ptr = ks_ptr + (ks_s1 << cutlass.Uint64(2))

            # 11. Release s_V (Issue #11 fence + WG barrier) & wait for K[t64+2] TMA (out-of-line NANOSLEEP!)
            if has_next != cutlass.Int32(0):
                fence_proxy_async_cta()
                _wg_barrier_128(wg_bar)
                mbarrier_wait_u32(my_mbar_k, k_phase)
                k_phase = k_phase ^ cutlass.Int32(1)

            t64 = t64_nxt

        # 12. Parallel 2-WG epilogue merge + coalesced 128-bit streaming O store (aliases s_KV + s_Q, 1 CTA barrier!)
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
        a_my_lo = _wg_merge_alpha_f32(l_lo, m_lo, m_new_lo, eff_scale_log2)
        a_p_lo = _wg_merge_alpha_f32(l_p_lo, m_p_lo, m_new_lo, eff_scale_log2)
        l_tot_lo = l_lo * a_my_lo + l_p_lo * a_p_lo
        inv_l_lo = _inv_l_p256_f32(l_tot_lo)
        w_my_lo = a_my_lo * inv_l_lo
        w_p_lo = a_p_lo * inv_l_lo

        m_new_hi = fmax_f32(m_hi, m_p_hi)
        a_my_hi = _wg_merge_alpha_f32(l_hi, m_hi, m_new_hi, eff_scale_log2)
        a_p_hi = _wg_merge_alpha_f32(l_p_hi, m_p_hi, m_new_hi, eff_scale_log2)
        l_tot_hi = l_hi * a_my_hi + l_p_hi * a_p_hi
        inv_l_hi = _inv_l_p256_f32(l_tot_hi)
        w_my_hi = a_my_hi * inv_l_hi
        w_p_hi = a_p_hi * inv_l_hi

        # Coalesced 128-bit streaming O store: 8 warps x 2 KiB swizzled slice of dead s_Q (zero CTA barriers!)
        o_row_stride_u8 = cutlass.Int64(num_q_heads) * cutlass.Int64(512)
        O_warp_u8 = cutlass.Uint64(O_u32.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(seq_q) + cutlass.Int64(q_row_base)) * o_row_stride_u8
            + cutlass.Int64(h << cutlass.Int32(9))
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
                    t0, t1 = mul_rn_f32x2(pv_acc[idx, 0], pv_acc[idx, 1], w_my_lo, w_my_lo)
                    t2, t3 = mul_rn_f32x2(pv_acc[idx, 2], pv_acc[idx, 3], w_my_hi, w_my_hi)
                    o0, o1 = fma_rn_f32x2(po0, po1, w_p_lo, w_p_lo, t0, t1)
                    o2, o3 = fma_rn_f32x2(po2, po3, w_p_hi, w_p_hi, t2, t3)
                    c16_sw = cutlass.Int32(lnt) ^ ep_row
                    s_off = w_smem + w_row_off + cutlass.Uint32(c16_sw << cutlass.Int32(4))
                    sts32(s_off, f32x2_to_bf16x2(o0, o1))
                    sts32(s_off + cutlass.Uint32(1024), f32x2_to_bf16x2(o2, o3))
                _syncwarp()
                g_ck = O_warp_u8 + cutlass.Uint64(ck * 128 + (c16_rd << cutlass.Int32(4)))
                for p in cutlass.range_constexpr(4):
                    r_p = cutlass.Int32(p * 4) + r_in4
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
                    t0, t1 = mul_rn_f32x2(pv_acc[idx + 16, 0], pv_acc[idx + 16, 1], w_my_lo, w_my_lo)
                    t2, t3 = mul_rn_f32x2(pv_acc[idx + 16, 2], pv_acc[idx + 16, 3], w_my_hi, w_my_hi)
                    o0, o1 = fma_rn_f32x2(po0, po1, w_p_lo, w_p_lo, t0, t1)
                    o2, o3 = fma_rn_f32x2(po2, po3, w_p_hi, w_p_hi, t2, t3)
                    c16_sw = cutlass.Int32(lnt) ^ ep_row
                    s_off = w_smem + w_row_off + cutlass.Uint32(c16_sw << cutlass.Int32(4))
                    sts32(s_off, f32x2_to_bf16x2(o0, o1))
                    sts32(s_off + cutlass.Uint32(1024), f32x2_to_bf16x2(o2, o3))
                _syncwarp()
                g_ck = O_warp_u8 + cutlass.Uint64(256 + ck * 128 + (c16_rd << cutlass.Int32(4)))
                for p in cutlass.range_constexpr(4):
                    r_p = cutlass.Int32(p * 4) + r_in4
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
    sK_atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, 128), stride=(128, 1)),
    )
    sV_atom = cute.make_composed_layout(
        cute.make_swizzle(2, 4, 3), 0, cute.make_layout((128, 64), stride=(64, 1)),
    )
    k_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(256)
    k_batch_stride = cutlass.Int64(seq_k) * k_row_stride
    K_4d = cute.make_tensor(
        K_u8.iterator,
        cute.make_layout(
            (seq_k, 256, num_kv_heads, batch),
            stride=(k_row_stride, 1, 256, k_batch_stride),
        ),
    )
    v_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(seq_k)
    v_batch_stride = cutlass.Int64(256) * v_row_stride
    V_4d = cute.make_tensor(
        V_u8.iterator,
        cute.make_layout(
            (256, seq_k, num_kv_heads, batch),
            stride=(v_row_stride, 1, cutlass.Int64(seq_k), v_batch_stride),
        ),
    )
    tma_k, mK_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), K_4d, sK_atom, (64, 128),
    )
    tma_v, mV_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), V_4d, sV_atom, (128, 64),
    )
    if pdl != cutlass.Int32(0):
        _mxfp8_attn_fwd_d256_kernel(
            tma_k, mK_tma, tma_v, mV_tma, sK_atom, sV_atom,
            Q_u32, Qs_u8, Ks_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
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
        _mxfp8_attn_fwd_d256_kernel(
            tma_k, mK_tma, tma_v, mV_tma, sK_atom, sV_atom,
            Q_u32, Qs_u8, Ks_u8, Vs_u8, O_u32,
            batch, num_q_heads, num_kv_heads, seq_q, seq_k,
            softmax_scale_log2, causal, total_work, prefill_tile_order, pdl,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_THREADS_D256, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )
