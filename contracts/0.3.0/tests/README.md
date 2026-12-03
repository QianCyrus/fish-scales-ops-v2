# 0.3.0 Test Classification (`contracts/0.3.0/tests/`)

Source: `fish-scales-ops` `0.3.0` (`a2f2334`, 49 files in `tests/gemm/unit/` + 4 files in `tests/attention/` = **53 files**).

Tests copied into this directory are **read-only contract tests** (Category A + Category B) and must not be modified.

## Category A — Contract Tests (28 files, run verbatim against `fso_v2` on RTX 5090)

### GEMM / Dense / MoE / Surface (24 files)
- `test_public_surface.py` — pinned public surface, `__all__`, `fso.gemm` deprecation path, 4 custom op schemas, `CALLER_FAKED` / `INTERNAL_FAKED` Meta/Fake isolation, CPU-only `-W error::DeprecationWarning` import.
- `test_batch_invariance.py` — `FSO_BATCH_INVARIANT=1` (on `sm_120`: single `RuntimeWarning`, unchanged outputs).
- `test_correctness.py` — block-FP8 cosine sanity vs BF16.
- `test_cuda_graph.py` — CUDA graph capture & replay bit-exactness with in-place mutation.
- `test_dense.py` — `fso.dense` (`prepare_weight`, `linear`, `supported`, `describe`).
- `test_fp8_k128_sm120.py` — `sm_120` block-FP8 (`1x128`/`128x128`) including `K % 512 != 0`.
- `test_fp8_quantization.py` — numerical regression for public FP8 quantizers.
- `test_linear_qx.py` — `linear_qx` vs two-step quantize + `linear_fp8`.
- `test_misaligned_x.py` — misaligned BF16 input handling (`ValueError` on raw ops, copy on high-level ops).
- `test_moe_block_sm120.py` — `moe_block_mxfp8_sm120` (router + routed + shared overlap).
- `test_moe_layer_determinism_sm120.py` — bitwise run-to-run & graph-replay determinism on `sm_120`.
- `test_moe_layer_padded_ids_sm120.py` — skipped `-1` and `>= E_local` expert ids on `sm_120`.
- `test_moe_router_topk.py` — `moe_topk_from_logits` / `moe_router_topk`.
- `test_moe_routing_compact.py` — `moe_build_routing_compact` 128-row-block contract.
- `test_moe_routing_masked_ids.py` — out-of-range expert ids in masked builders & gather-quantize.
- `test_moe_routing_threads.py` — two-thread / two-stream routing stress test.
- `test_moe_transient_bytes.py` — `fso.moe.transient_bytes` upper bound vs real allocation.
- `test_moe_unified.py` — `fso.moe` unified surface (`prepare_experts`, `layer`, `supported`, `describe`).
- `test_mxfp8_compact_sm120.py` — `sm_120` compact grouped MXFP8 GEMMs.
- `test_mxfp8_correctness.py` — MXFP8 `1x32` UE8M0 quantize round-trip + dense GEMM correctness.
- `test_mxfp8_fused_combine_sm120.py` — `linear_mxfp8_grouped_masked_combine` parity vs unfused.
- `test_mxfp8_fused_fc1_sm120.py` — `linear_mxfp8_grouped_masked_swiglu` parity vs unfused.
- `test_mxfp8_grouped.py` — masked grouped MXFP8 correctness on `sm_120`.
- `test_prequant_mxfp8.py` — pre-quantized arch-neutral UE8M0 checkpoint loading (issue #9).

### Attention (4 files, under `attention/`)
- `attention/test_smoke.py` — `flash_attn_fwd` and attention module import smoke.
- `attention/test_d256_smoke.py` — `D=256` contiguous MXFP8 prefill correctness vs SDPA.
- `attention/test_mxfp8_paged_prefill.py` — `sm_120` MXFP8 paged-KV prefill correctness.
- `attention/test_mxfp8_page_size_sweep.py` — `sm_120` MXFP8 paged-KV decode page_size sweep.

## Category B — Mixed Tests (2 files, run verbatim; internal-detail sub-checks evaluated individually)
- `test_dense_v1.py` — `fso.dense` interface v1 (`linear_quantized`, `quantize_activation`, `activation_contract`, `bias`/`residual`/`gelu_erf`, bit-exact `linear(xq, w, x_scale=sx) == linear(x, w)`). Mostly public contract; minor internal route sub-checks.
- `test_env_knobs.py` — `fish_scales_ops._env.env_flag` boolean semantics (public/contract) + `sm_100` CuTe-DSL notice checks (internal/sm100-only).

## Category C — Implementation / Non-SM120 Tests (23 files, NOT run directly on `fso_v2`)

### 0.3.0 SM120 Internal Implementation Tests (4 files)
- `test_sm120_pack_pool_growth.py` — tests 0.3.0's `thread_local` `Sm120BfPackPool` (removed in v2; replaced by caching allocator).
- `test_sm120_ring_stages.py` — tests 0.3.0 C++ CUTLASS ring-mainloop stage cascade.
- `test_sm120_smallm_rules.py` — tests 0.3.0 host-side `sm120_smallm_rules` R1/R2 table internals.
- `test_sm120_wave_fill.py` — tests 0.3.0 C++ wave-fill cascade tile selection.

### 0.3.0 Wheel Packaging Internal Test (1 file)
- `test_wheel_layout.py` — asserts 0.3.0 internal bundle paths (`_nvrtc/`, `_jit_include/`, `_dsl/`). Its public assertions (`build_info()` 14 keys, `describe()` line 2 format, `torch` version mismatch `ImportError`) are ported into `tests/test_packaging_contract.py`.

### Non-SM120 Architecture Tests (18 files)
- SM90 (15 files): `test_dense_dg2_sm90.py`, `test_fp8_contiguous_2wg_sm90.py`, `test_fp8_contiguous_sm90.py`, `test_fp8_contiguous_swapab_sm90.py`, `test_fp8_fused_fc1_sm90.py`, `test_fp8_fused_fc1_swapab_sm90.py`, `test_fp8_grouped_sm90.py`, `test_jit_cache_sm90.py`, `test_jit_nvrtc_pin_sm90.py`, `test_moe_layer_determinism_sm90.py`, `test_moe_layer_dispatch_sm90.py`, `test_moe_layer_padded_ids_sm90.py`, `test_moe_sorted_sm90.py`, `test_stage_release_audit_sm90.py`, `test_stage_release_sm90.py`.
- SM100 (3 files): `test_mxfp8_compact_sm100.py`, `test_mxfp8_decode_sm100.py`, `test_sm100_workspace_growth.py`.

---

# 0.3.0 Test Classification for B300 (`sm_100` / `sm_103`)

## Category A — Contract Tests (15 files, run verbatim against `fso_v2` on B300)
- `test_public_surface.py` — non-`sm_120` attention refusals naming `flash_attn_fwd`, Blackwell scale repack ops available, 59 op schemas, `CALLER_FAKED` / `INTERNAL_FAKED` isolation.
- `test_cuda_graph.py` — CUDA graph capture & replay bit-exactness with in-place mutation.
- `test_moe_unified.py` — `fso.moe` unified surface (`prepare_experts`, `layer`, `supported`, `describe`) + bit-exact parity vs split ops (`torch.equal`).
- `test_moe_transient_bytes.py` — `fso.moe.transient_bytes` upper bound vs real allocation (including separate `dn` buffer for fused FC1+FC2).
- `test_mxfp8_correctness.py` — MXFP8 `1x32` UE8M0 atom-layout quantize + dense GEMM correctness.
- `test_mxfp8_grouped.py` — masked grouped MXFP8 correctness on `sm_100/sm_103`.
- `test_prequant_mxfp8.py` — arch-neutral UE8M0 checkpoint loading (issue #9).
- `test_fp8_quantization.py` — numerical regression for public FP8 quantizers.
- `test_fp8_k128_sm120.py` — block-FP8 (`1x128`/`128x128`) on Blackwell including `K % 512 != 0`.
- `test_misaligned_x.py` — misaligned BF16 input handling (`ValueError` on raw ops, copy on high-level ops).
- `test_moe_routing_compact.py` — `moe_build_routing_compact` 128-row-block contract (including `with_slots` / `with_tiles`).
- `test_moe_routing_masked_ids.py` — out-of-range expert ids in masked builders & gather-quantize.
- `test_moe_routing_threads.py` — multi-thread / multi-stream routing stress test.
- `test_dense.py` — `fso.dense` (`prepare_weight`, `linear`, `supported`, `describe`).
- `test_correctness.py` — block-FP8 cosine sanity vs BF16.
- `attention/test_smoke.py` — `flash_attn_fwd` SDPA fallback smoke on `sm_100/sm_103`.

## Category B — Mixed Tests (4 files, run verbatim; internal-detail sub-checks evaluated individually)
- `test_dense_v1.py` — public contract for `fso.dense` interface v1 (`bias`/`residual`/`gelu_erf`, `linear_quantized`, bit-exact `linear(xq, w, x_scale=sx) == linear(x, w)`); case `q` (`_sm100_dispatch.plan` vs `route` and `_sm100_decode._WEIGHTS_FIRST`) checks 0.3.0 4-tier internals.
- `test_env_knobs.py` — part 1 (`env_flag` boolean rule) is contract; part 2 (DSL source path & version < 4.5.0 stderr notices) is 0.3.0 JIT implementation detail.
- `test_mxfp8_compact_sm100.py` — compact grouped MXFP8 correctness, `fc1fc2` fused parity, `slotx`, `chain` are contract; uses `FSO_GROUPED_SLOT`, `FSO_FORCE_TILE`, and `fish_scales_ops.gemm.mxfp8._sm100_atom_word_index` (exported by v2).
- `test_batch_invariance.py` — on `sm_100/sm_103`, checks single `RuntimeWarning` and unchanged outputs (contract).

## Category C — Implementation / Non-SM100 Tests (NOT run directly on `fso_v2` on B300)
- `test_mxfp8_decode_sm100.py` — imports 0.3.0 private `_sm100_decode` / `_sm100_dispatch` / `_sm100_dsl` / `_sm100_smm` tactic configs.
- `test_sm100_workspace_growth.py` — checks 0.3.0 C++ cascade two-launch split-K workspace pool stderr messages; its underlying contract (per-call stream-scoped caching allocator workspace under capture) is tested in v2's own B300 test suite.
- `test_wheel_layout.py` — checks 0.3.0 internal `_dsl/` / `_nvrtc/` bundle layout.
- SM90-only (15 files) and SM120-only (11 files, including `test_linear_qx.py`, `test_moe_block_sm120.py`, `test_mxfp8_compact_sm120.py`, `test_mxfp8_fused_combine_sm120.py`, `test_mxfp8_fused_fc1_sm120.py`, `test_moe_layer_{determinism,padded_ids}_sm120.py`, `test_sm120_*`, SM120 MXFP8 attention tests).
