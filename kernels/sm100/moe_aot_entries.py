"""SM100 MoE AOT compilation factories and exported entry instances."""
from __future__ import annotations
import cuda.bindings.driver as _cuda_drv
import cutlass.cute as cute
from cutlass import Int32, Int64
from .moe_slot import Sm100MoESlotGemm
from .moe_fused_fc1_fc2 import Sm100MoEFusedFc1Fc2Gemm
from .moe_prefill import Sm100MoEPrefillGemm

# =============================================================================
# AOT Compilation Factories (unique closure names for Gate 6 integrity)
# =============================================================================
def make_sm100_moe_slot_aot(fused_swiglu: bool, unique_name: str, fp4_weights: bool = False):
    k = Sm100MoESlotGemm(fused_swiglu=fused_swiglu, enable_pdl=True, fp4_weights=fp4_weights)

    @cute.jit
    def _entry(
        mAct: cute.Tensor,
        mW: cute.Tensor,
        mSAct_u8: cute.Tensor,
        mSW_u8: cute.Tensor,
        mOut0: cute.Tensor,
        mOut1: cute.Tensor,
        mMaskedM: cute.Tensor,
        mBlk0: cute.Tensor,
        mSlots: cute.Tensor,
        mSched: cute.Tensor,
        mTiles: cute.Tensor,
        N_w: Int32,
        K: Int32,
        G: Int32,
        b_rows: Int32,
        b_groups: Int32,
        sf_b_m: Int64,
        m_cap: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        is_compact: Int32,
        list_mode: Int32,
        use_slots: Int32,
        use_sched: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        k.aot_entry(
            mAct, mW, mSAct_u8, mSW_u8, mOut0, mOut1,
            mMaskedM, mBlk0, mSlots, mSched, mTiles,
            N_w, K, G, b_rows, b_groups, sf_b_m, m_cap, max_active, tiles_cap,
            is_compact, list_mode, use_slots, use_sched, grid_x, pdl, stream,
        )

    _entry.__name__ = unique_name
    _entry.__qualname__ = unique_name
    return _entry


def make_sm100_moe_fused_fc1_fc2_aot(unique_name: str, fp4_weights: bool = False):
    k = Sm100MoEFusedFc1Fc2Gemm(enable_pdl=True, fp4_weights=fp4_weights)

    @cute.jit
    def _entry(
        mA1: cute.Tensor,
        mW13: cute.Tensor,
        mSA1_u8: cute.Tensor,
        mSW13_u8: cute.Tensor,
        mW2: cute.Tensor,
        mSW2_u8: cute.Tensor,
        mDQ: cute.Tensor,
        mSD_u8: cute.Tensor,
        mDN_u16: cute.Tensor,
        mBlk0: cute.Tensor,
        mSched: cute.Tensor,
        mTiles: cute.Tensor,
        R: Int32,
        G: Int32,
        H: Int32,
        I: Int32,
        max_active: Int32,
        tiles_cap: Int32,
        list_mode: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        k.aot_entry(
            mA1, mW13, mSA1_u8, mSW13_u8, mW2, mSW2_u8, mDQ, mSD_u8, mDN_u16,
            mBlk0, mSched, mTiles, R, G, H, I, max_active, tiles_cap, list_mode, grid_x, pdl, stream,
        )

    _entry.__name__ = unique_name
    _entry.__qualname__ = unique_name
    return _entry


def make_sm100_moe_prefill_aot(tile_n: int, fused_swiglu: bool, unique_name: str, fp4_weights: bool = False):
    k = Sm100MoEPrefillGemm(tile_n=tile_n, fused_swiglu=fused_swiglu, enable_pdl=True, fp4_weights=fp4_weights)

    @cute.jit
    def _entry(
        mAct: cute.Tensor,
        mW: cute.Tensor,
        mSAct_u8: cute.Tensor,
        mSW_u8: cute.Tensor,
        mOut0: cute.Tensor,
        mOut1: cute.Tensor,
        mMaskedM: cute.Tensor,
        mBlk0: cute.Tensor,
        N_w: Int32,
        K: Int32,
        G: Int32,
        a_rows: Int32,
        a_groups: Int32,
        sf_a_m: Int64,
        m_cap: Int32,
        is_compact: Int32,
        grid_x: Int32,
        pdl: Int32,
        stream: _cuda_drv.CUstream,
    ):
        k.aot_entry(
            mAct, mW, mSAct_u8, mSW_u8, mOut0, mOut1, mMaskedM, mBlk0,
            N_w, K, G, a_rows, a_groups, sf_a_m, m_cap, is_compact, grid_x, pdl, stream,
        )

    _entry.__name__ = unique_name
    _entry.__qualname__ = unique_name
    return _entry


# Exported AOT entry symbols (unique names for Gate 6 cubin integrity)
sm100_moe_slot_plain = make_sm100_moe_slot_aot(False, "sm100_moe_slot_plain")
sm100_moe_slot_swiglu = make_sm100_moe_slot_aot(True, "sm100_moe_slot_swiglu")
sm100_moe_fused_fc1_fc2 = make_sm100_moe_fused_fc1_fc2_aot("sm100_moe_fused_fc1_fc2")
sm100_moe_prefill_128x128_plain = make_sm100_moe_prefill_aot(128, False, "sm100_moe_prefill_128x128_plain")
sm100_moe_prefill_128x128_swiglu = make_sm100_moe_prefill_aot(128, True, "sm100_moe_prefill_128x128_swiglu")
sm100_moe_prefill_128x192_plain = make_sm100_moe_prefill_aot(192, False, "sm100_moe_prefill_128x192_plain")
sm100_moe_prefill_128x192_swiglu = make_sm100_moe_prefill_aot(192, True, "sm100_moe_prefill_128x192_swiglu")
sm100_moe_prefill_128x256_plain = make_sm100_moe_prefill_aot(256, False, "sm100_moe_prefill_128x256_plain")
sm100_moe_prefill_128x256_swiglu = make_sm100_moe_prefill_aot(256, True, "sm100_moe_prefill_128x256_swiglu")

sm100_moe_slot_plain_fp4 = make_sm100_moe_slot_aot(False, "sm100_moe_slot_plain_fp4", fp4_weights=True)
sm100_moe_slot_swiglu_fp4 = make_sm100_moe_slot_aot(True, "sm100_moe_slot_swiglu_fp4", fp4_weights=True)
sm100_moe_fused_fc1_fc2_fp4 = make_sm100_moe_fused_fc1_fc2_aot("sm100_moe_fused_fc1_fc2_fp4", fp4_weights=True)
sm100_moe_prefill_128x128_plain_fp4 = make_sm100_moe_prefill_aot(128, False, "sm100_moe_prefill_128x128_plain_fp4", fp4_weights=True)
sm100_moe_prefill_128x128_swiglu_fp4 = make_sm100_moe_prefill_aot(128, True, "sm100_moe_prefill_128x128_swiglu_fp4", fp4_weights=True)
sm100_moe_prefill_128x192_plain_fp4 = make_sm100_moe_prefill_aot(192, False, "sm100_moe_prefill_128x192_plain_fp4", fp4_weights=True)
sm100_moe_prefill_128x192_swiglu_fp4 = make_sm100_moe_prefill_aot(192, True, "sm100_moe_prefill_128x192_swiglu_fp4", fp4_weights=True)
sm100_moe_prefill_128x256_plain_fp4 = make_sm100_moe_prefill_aot(256, False, "sm100_moe_prefill_128x256_plain_fp4", fp4_weights=True)
sm100_moe_prefill_128x256_swiglu_fp4 = make_sm100_moe_prefill_aot(256, True, "sm100_moe_prefill_128x256_swiglu_fp4", fp4_weights=True)
