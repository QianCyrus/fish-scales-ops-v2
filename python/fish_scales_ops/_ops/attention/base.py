"""Shared validation, alignment guards, output allocation, and ArchDispatcher for MXFP8 attention raw ops."""
from __future__ import annotations

from typing import Optional

import torch

from ..._core.device_ctx import ArchDispatcher, DeviceContext

_LOG2E = 1.4426950408889634
_BC_BY_D = {32: 128, 64: 64, 128: 64, 256: 32}
_SUPPORTED_D = (32, 64, 128, 256)
_MIN_PAGE_SIZE = 32


def _contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _align_clone(t: torch.Tensor, align_bytes: int, *, pre_contig: bool = False) -> torch.Tensor:
    """Return a contiguous tensor whose data pointer satisfies `align_bytes` alignment (KDA R4-C3a)."""
    c = t if pre_contig else _contig(t)
    if (c.data_ptr() & (align_bytes - 1)) != 0:
        c = c.clone()
    return c


def _require_aligned16(
    t: torch.Tensor,
    op_name: str,
    tensor_name: str,
    *,
    pre_contig: bool = False,
) -> torch.Tensor:
    c = t if pre_contig else _contig(t)
    if c.numel() > 0 and (c.data_ptr() & 15) != 0:
        raise RuntimeError(f"{op_name}: {tensor_name} data_ptr must be 16-byte aligned")
    return c


def _alloc_out(
    shape: tuple[int, ...],
    device: torch.device,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, bool]:
    """Return `(kernel_out, needs_copy_back)` reusing `out` directly when compatible."""
    if (
        out is not None
        and out.is_cuda
        and out.device == device
        and out.dtype == torch.bfloat16
        and tuple(out.shape) == shape
        and out.is_contiguous()
        and (out.data_ptr() & 15) == 0
    ):
        return out, False
    return torch.empty(shape, dtype=torch.bfloat16, device=device), (out is not None)


def _finalize_out(
    kernel_out: torch.Tensor,
    out: Optional[torch.Tensor],
    needs_copy: bool,
) -> torch.Tensor:
    if out is None:
        return kernel_out
    if needs_copy:
        out.copy_(kernel_out)
    return out


class PrefillBase:
    """Base class for contiguous MXFP8 attention prefill ops."""

    __slots__ = ("ctx", "sm_count", "sm_major")
    _op_name: str = "mxfp8_attn_fwd"
    _supported: bool = True

    def __init__(self, ctx: DeviceContext) -> None:
        self.ctx = ctx
        self.sm_count = max(1, ctx.sm_count)
        self.sm_major = ctx.sm_major

    @staticmethod
    def validate_inputs(
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scales: torch.Tensor,
        v_fp8: torch.Tensor,
        v_scales: torch.Tensor,
    ) -> tuple[torch.device, int, int, int, int, int, int]:
        if not (q_fp8.is_cuda and k_fp8.is_cuda and v_fp8.is_cuda):
            raise RuntimeError("q/k/v must be CUDA tensors")
        if not (q_scales.is_cuda and k_scales.is_cuda and v_scales.is_cuda):
            raise RuntimeError("q/k/v scales must be CUDA tensors")
        dev = q_fp8.device
        if not (
            k_fp8.device == dev
            and v_fp8.device == dev
            and q_scales.device == dev
            and k_scales.device == dev
            and v_scales.device == dev
        ):
            raise RuntimeError(f"mxfp8_attn_fwd: all tensors must be on {dev}")
        if not (
            q_fp8.dtype == torch.float8_e4m3fn
            and k_fp8.dtype == torch.float8_e4m3fn
            and v_fp8.dtype == torch.float8_e4m3fn
        ):
            raise RuntimeError("q_fp8 / k_fp8 / v_fp8 must be float8_e4m3fn")
        if not (
            q_scales.dtype == torch.uint8
            and k_scales.dtype == torch.uint8
            and v_scales.dtype == torch.uint8
        ):
            raise RuntimeError("q/k/v scales must be uint8 (UE8M0)")
        if not (q_fp8.dim() == 4 and k_fp8.dim() == 4 and v_fp8.dim() == 4):
            raise RuntimeError("q/k/v must be 4D")

        B = int(q_fp8.size(0))
        Sq = int(q_fp8.size(1))
        H_q = int(q_fp8.size(2))
        D = int(q_fp8.size(3))
        Sk = int(k_fp8.size(1))
        H_kv = int(k_fp8.size(2))
        if k_fp8.size(0) != B or k_fp8.size(3) != D:
            raise RuntimeError("K shape mismatch: expected [B,Sk,H_kv,D]")
        if v_fp8.size(0) != B or v_fp8.size(1) != D or v_fp8.size(2) != H_kv or v_fp8.size(3) != Sk:
            raise RuntimeError("V must be pre-transposed [B,D,H_kv,Sk]")
        if H_kv <= 0 or H_q % H_kv != 0:
            raise RuntimeError("H_q must be a multiple of H_kv (GQA)")
        return dev, B, Sq, H_q, D, Sk, H_kv

    def __call__(
        self,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scales: torch.Tensor,
        v_fp8: torch.Tensor,
        v_scales: torch.Tensor,
        softmax_scale: float,
        causal: bool,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev, B, Sq, H_q, D, Sk, H_kv = self.validate_inputs(
            q_fp8, q_scales, k_fp8, k_scales, v_fp8, v_scales
        )
        if not self._supported:
            raise RuntimeError(f"{self._op_name} launch failed: operation not supported")
        if D not in _BC_BY_D:
            raise RuntimeError(f"mxfp8_attn_fwd launch failed: unsupported head_dim={D}")
        bc = _BC_BY_D[D]
        if Sq % 64 != 0 or Sk % bc != 0:
            raise RuntimeError(
                f"mxfp8_attn_fwd launch failed: invalid Sq={Sq} or Sk={Sk} for D={D} (Br=64, Bc={bc})"
            )

        o, needs_copy = _alloc_out((B, Sq, H_q, D), dev, out)
        total_work = B * H_q * (Sq // 64)
        if total_work == 0:
            return _finalize_out(o, out, needs_copy)

        q_c = _align_clone(q_fp8, 16)
        qs_c = _align_clone(q_scales, 4)
        k_c = _align_clone(k_fp8, 16)
        ks_c = _align_clone(k_scales, 4)
        v_c = _align_clone(v_fp8, 16)
        vs_c = _align_clone(v_scales, 4)

        self._launch(
            q_c,
            qs_c,
            k_c,
            ks_c,
            v_c,
            vs_c,
            o,
            B,
            H_q,
            H_kv,
            Sq,
            Sk,
            float(softmax_scale) * _LOG2E,
            1 if causal else 0,
            total_work,
            D,
            dev,
        )
        return _finalize_out(o, out, needs_copy)

    def _launch(
        self,
        q_c: torch.Tensor,
        qs_c: torch.Tensor,
        k_c: torch.Tensor,
        ks_c: torch.Tensor,
        v_c: torch.Tensor,
        vs_c: torch.Tensor,
        o: torch.Tensor,
        B: int,
        H_q: int,
        H_kv: int,
        Sq: int,
        Sk: int,
        scale_log2: float,
        causal_i: int,
        total_work: int,
        D: int,
        dev: torch.device,
    ) -> None:
        raise NotImplementedError


class PagedPrefillBase:
    """Base class for paged-KV ragged MXFP8 attention prefill/extend ops."""

    __slots__ = ("ctx", "sm_count", "sm_major")
    _op_name: str = "mxfp8_attn_fwd_paged"
    _supported: bool = True

    def __init__(self, ctx: DeviceContext) -> None:
        self.ctx = ctx
        self.sm_count = max(1, ctx.sm_count)
        self.sm_major = ctx.sm_major

    @staticmethod
    def validate_inputs(
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_pool: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_pool: torch.Tensor,
        v_chan_scale: torch.Tensor,
        qo_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        work_units: Optional[torch.Tensor] = None,
    ) -> tuple[torch.device, int, int, int, int, int]:
        if not (q_fp8.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
            raise RuntimeError("q / k_pool / v_pool must be CUDA")
        dev = q_fp8.device
        tensors_to_check = [
            ("q_scales", q_scales),
            ("k_pool", k_pool),
            ("k_chan_scale", k_chan_scale),
            ("v_pool", v_pool),
            ("v_chan_scale", v_chan_scale),
            ("qo_indptr", qo_indptr),
            ("paged_kv_indices", paged_kv_indices),
            ("paged_kv_indptr", paged_kv_indptr),
            ("paged_kv_last_page_len", paged_kv_last_page_len),
        ]
        if work_units is not None:
            tensors_to_check.append(("work_units", work_units))
        for _name, _t in tensors_to_check:
            if _t.device != dev:
                raise RuntimeError(f"mxfp8_attn_fwd_paged: {_name} must be on {dev}")
        if not (
            q_fp8.dtype == torch.float8_e4m3fn
            and k_pool.dtype == torch.float8_e4m3fn
            and v_pool.dtype == torch.float8_e4m3fn
        ):
            raise RuntimeError("q/k/v must be float8_e4m3fn")
        if not (q_scales.dtype == torch.uint8 and k_chan_scale.dtype == torch.uint8):
            raise RuntimeError("q_scales / k_chan_scale must be uint8 (UE8M0)")
        if v_chan_scale.dtype != torch.float32:
            raise RuntimeError("v_chan_scale must be fp32 [H_kv, D]")
        idx_tensors = [
            qo_indptr,
            paged_kv_indices,
            paged_kv_indptr,
            paged_kv_last_page_len,
        ]
        if work_units is not None:
            idx_tensors.append(work_units)
        if not all(t.dtype == torch.int32 for t in idx_tensors):
            raise RuntimeError("index/length tensors must be int32")
        if q_fp8.dim() != 3:
            raise RuntimeError("q must be 3D [total_q, H_q, D]")
        if k_pool.dim() != 4:
            raise RuntimeError("k_pool must be 4D [num_pages, page_size, H_kv, D]")
        if v_pool.dim() != 4:
            raise RuntimeError("v_pool must be 4D [num_pages, D, H_kv, page_size]")

        total_q = int(q_fp8.size(0))
        H_q = int(q_fp8.size(1))
        D = int(q_fp8.size(2))
        num_pages = int(k_pool.size(0))
        page_size = int(k_pool.size(1))
        H_kv = int(k_pool.size(2))
        if k_pool.size(3) != D:
            raise RuntimeError("k_pool head_dim mismatch")
        if v_pool.size(0) != num_pages:
            raise RuntimeError("v_pool num_pages mismatch")
        if v_pool.size(1) != D:
            raise RuntimeError("v_pool head_dim mismatch")
        if v_pool.size(2) != H_kv:
            raise RuntimeError("v_pool H_kv mismatch")
        if v_pool.size(3) != page_size:
            raise RuntimeError("v_pool page_size mismatch: K and V pools must share page_size")
        if k_chan_scale.dim() != 2 or k_chan_scale.size(0) != H_kv or k_chan_scale.size(1) != D // 32:
            raise RuntimeError("k_chan_scale must be [H_kv, D/32] UE8M0")
        if v_chan_scale.dim() != 2 or v_chan_scale.size(0) != H_kv or v_chan_scale.size(1) != D:
            raise RuntimeError("v_chan_scale must be [H_kv, D] fp32")
        if page_size <= 0 or page_size % _MIN_PAGE_SIZE != 0:
            raise NotImplementedError(
                f"page_size={page_size} must be a positive multiple of {_MIN_PAGE_SIZE} (MXFP8 sf_vec_size)."
            )
        if H_kv <= 0 or H_q % H_kv != 0:
            raise RuntimeError("H_q must be a multiple of H_kv (GQA)")

        expected_qs = ((total_q + 15) // 16, H_q, D // 32)
        if q_scales.dim() == 3:
            if tuple(q_scales.shape) != expected_qs:
                raise RuntimeError(f"q_scales shape {tuple(q_scales.shape)} != expected {expected_qs}")
        elif q_scales.dim() == 1:
            if q_scales.numel() != expected_qs[0] * expected_qs[1] * expected_qs[2]:
                raise RuntimeError(f"q_scales numel {q_scales.numel()} != expected for {expected_qs}")
        else:
            raise RuntimeError(f"q_scales must be 3D {expected_qs} or flat 1D")

        B = int(paged_kv_last_page_len.numel())
        if tuple(qo_indptr.shape) != (B + 1,):
            raise RuntimeError(f"qo_indptr shape {tuple(qo_indptr.shape)} != ({B + 1},)")
        if tuple(paged_kv_indptr.shape) != (B + 1,):
            raise RuntimeError(f"paged_kv_indptr shape {tuple(paged_kv_indptr.shape)} != ({B + 1},)")

        return dev, total_q, H_q, D, H_kv, page_size

    def __call__(
        self,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_pool: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_pool: torch.Tensor,
        v_chan_scale: torch.Tensor,
        qo_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        work_units: torch.Tensor,
        total_work: int,
        causal: bool,
        softmax_scale: float,
        *,
        pre_contig: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev, total_q, H_q, D, H_kv, page_size = self.validate_inputs(
            q_fp8,
            q_scales,
            k_pool,
            k_chan_scale,
            v_pool,
            v_chan_scale,
            qo_indptr,
            paged_kv_indices,
            paged_kv_indptr,
            paged_kv_last_page_len,
            work_units=work_units,
        )
        return self.run_validated(
            q_fp8,
            q_scales,
            k_pool,
            k_chan_scale,
            v_pool,
            v_chan_scale,
            qo_indptr,
            paged_kv_indices,
            paged_kv_indptr,
            paged_kv_last_page_len,
            work_units,
            total_work,
            causal,
            softmax_scale,
            dev=dev,
            total_q=total_q,
            H_q=H_q,
            D=D,
            H_kv=H_kv,
            page_size=page_size,
            pre_contig=pre_contig,
            out=out,
        )

    def run_validated(
        self,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_pool: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_pool: torch.Tensor,
        v_chan_scale: torch.Tensor,
        qo_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        work_units: torch.Tensor,
        total_work: int,
        causal: bool,
        softmax_scale: float,
        *,
        dev: torch.device,
        total_q: int,
        H_q: int,
        D: int,
        H_kv: int,
        page_size: int,
        pre_contig: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._supported:
            raise RuntimeError(f"{self._op_name} launch failed: operation not supported")
        if D not in _SUPPORTED_D:
            raise NotImplementedError(f"mxfp8_attn_fwd_paged launch failed: unsupported head_dim={D}")

        tw = int(total_work)
        if tw <= 0 or total_q == 0:
            return out if out is not None else torch.empty((total_q, H_q, D), dtype=torch.bfloat16, device=dev)

        o, needs_copy = _alloc_out((total_q, H_q, D), dev, out)

        q_c = _align_clone(q_fp8, 16, pre_contig=pre_contig)
        qs_c = _align_clone(q_scales, 4, pre_contig=pre_contig)
        k_c = _require_aligned16(k_pool, self._op_name, "k_pool", pre_contig=pre_contig)
        ks_c = _align_clone(k_chan_scale, 4, pre_contig=pre_contig)
        v_c = _require_aligned16(v_pool, self._op_name, "v_pool", pre_contig=pre_contig)
        vs_c = _align_clone(v_chan_scale, 16, pre_contig=pre_contig)
        qo_c = qo_indptr if pre_contig else _contig(qo_indptr)
        kv_idx_c = (paged_kv_indices if pre_contig else _contig(paged_kv_indices)) if paged_kv_indices.numel() > 0 else qo_c
        kv_ind_c = paged_kv_indptr if pre_contig else _contig(paged_kv_indptr)
        kv_last_c = paged_kv_last_page_len if pre_contig else _contig(paged_kv_last_page_len)
        wu_c = work_units if pre_contig else _contig(work_units)

        # Safe non-null placeholders if page pool has 0 pages (only possible when all kv_lens == 0)
        k_u8 = k_c.view(torch.uint8).view(-1) if k_c.numel() > 0 else q_c.view(torch.uint8).view(-1)
        v_u8 = v_c.view(torch.uint8).view(-1) if v_c.numel() > 0 else q_c.view(torch.uint8).view(-1)

        self._launch(
            q_c,
            qs_c,
            k_u8,
            ks_c,
            v_u8,
            vs_c,
            qo_c,
            kv_idx_c,
            kv_ind_c,
            kv_last_c,
            wu_c,
            o,
            tw,
            H_q,
            H_kv,
            page_size,
            1 if causal else 0,
            float(softmax_scale) * _LOG2E,
            D,
            dev,
        )
        return _finalize_out(o, out, needs_copy)

    def _launch(
        self,
        q_c: torch.Tensor,
        qs_c: torch.Tensor,
        k_u8: torch.Tensor,
        ks_c: torch.Tensor,
        v_u8: torch.Tensor,
        vs_c: torch.Tensor,
        qo_c: torch.Tensor,
        kv_idx_c: torch.Tensor,
        kv_ind_c: torch.Tensor,
        kv_last_c: torch.Tensor,
        wu_c: torch.Tensor,
        o: torch.Tensor,
        tw: int,
        H_q: int,
        H_kv: int,
        page_size: int,
        causal_i: int,
        scale_log2: float,
        D: int,
        dev: torch.device,
    ) -> None:
        raise NotImplementedError


class DecodeBase:
    """Base class for paged-KV single-token MXFP8 decode ops (with pre-validated plan fast path)."""

    __slots__ = ("ctx", "sm_count", "sm_major")
    _op_name: str = "mxfp8_decode_paged"
    _supported: bool = True

    def __init__(self, ctx: DeviceContext) -> None:
        self.ctx = ctx
        self.sm_count = max(1, ctx.sm_count)
        self.sm_major = ctx.sm_major

    @staticmethod
    def validate_inputs(
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_pool: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_pool: torch.Tensor,
        v_chan_scale: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> tuple[torch.device, int, int, int, int, int, int, int]:
        if not (q_fp8.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
            raise RuntimeError("q / k_pool / v_pool must be CUDA")
        dev = q_fp8.device
        for _name, _t in (
            ("q_scales", q_scales),
            ("k_pool", k_pool),
            ("k_chan_scale", k_chan_scale),
            ("v_pool", v_pool),
            ("v_chan_scale", v_chan_scale),
            ("block_table", block_table),
            ("seq_lens", seq_lens),
        ):
            if _t.device != dev:
                raise RuntimeError(f"mxfp8_decode_paged: {_name} must be on {dev}")
        if not (
            q_fp8.dtype == torch.float8_e4m3fn
            and k_pool.dtype == torch.float8_e4m3fn
            and v_pool.dtype == torch.float8_e4m3fn
        ):
            raise RuntimeError("q/k/v must be float8_e4m3fn")
        if not (q_scales.dtype == torch.uint8 and k_chan_scale.dtype == torch.uint8):
            raise RuntimeError("q_scales / k_chan_scale must be uint8 (UE8M0)")
        if v_chan_scale.dtype != torch.float32:
            raise RuntimeError("v_chan_scale must be fp32 [H_kv, D]")
        if not (block_table.dtype == torch.int32 and seq_lens.dtype == torch.int32):
            raise RuntimeError("block_table / seq_lens must be int32")
        if q_fp8.dim() != 3:
            raise RuntimeError("q must be 3D [B, H_q, D] for single-token decode")
        if k_pool.dim() != 4:
            raise RuntimeError("k_pool must be 4D [num_pages, page_size, H_kv, D]")
        if v_pool.dim() != 4:
            raise RuntimeError("v_pool must be 4D [num_pages, D, H_kv, page_size]")
        if block_table.dim() != 2:
            raise RuntimeError("block_table must be 2D [B, max_blocks]")
        if seq_lens.dim() != 1:
            raise RuntimeError("seq_lens must be 1D [B]")

        B = int(q_fp8.size(0))
        H_q = int(q_fp8.size(1))
        D = int(q_fp8.size(2))
        num_pages = int(k_pool.size(0))
        page_size = int(k_pool.size(1))
        H_kv = int(k_pool.size(2))
        max_blocks = int(block_table.size(1))
        if k_pool.size(3) != D:
            raise RuntimeError("k_pool head_dim mismatch")
        if v_pool.size(0) != num_pages:
            raise RuntimeError("v_pool num_pages mismatch")
        if v_pool.size(1) != D:
            raise RuntimeError("v_pool head_dim mismatch")
        if v_pool.size(2) != H_kv:
            raise RuntimeError("v_pool H_kv mismatch")
        if v_pool.size(3) != page_size:
            raise RuntimeError("v_pool page_size mismatch: K and V pools must share page_size")
        if k_chan_scale.dim() != 2 or k_chan_scale.size(0) != H_kv or k_chan_scale.size(1) != D // 32:
            raise RuntimeError("k_chan_scale must be [H_kv, D/32] UE8M0")
        if v_chan_scale.dim() != 2 or v_chan_scale.size(0) != H_kv or v_chan_scale.size(1) != D:
            raise RuntimeError("v_chan_scale must be [H_kv, D] fp32")
        if page_size <= 0 or page_size % _MIN_PAGE_SIZE != 0:
            raise NotImplementedError(
                f"page_size={page_size} must be a positive multiple of {_MIN_PAGE_SIZE} (MXFP8 sf_vec_size)."
            )
        if block_table.size(0) != B or seq_lens.size(0) != B:
            raise RuntimeError("block_table/seq_lens batch mismatch")
        if H_kv <= 0 or H_q % H_kv != 0:
            raise RuntimeError("H_q must be a multiple of H_kv (GQA)")

        gqa_group = H_q // H_kv
        if gqa_group > 64:
            raise NotImplementedError(f"gqa_group={gqa_group} > 64 exceeds kernel M-row capacity (kBr=64)")

        expected_qs = (B, H_kv, D // 32)
        if q_scales.dim() == 3:
            if tuple(q_scales.shape) != expected_qs:
                raise RuntimeError(f"q_scales shape {tuple(q_scales.shape)} != expected {expected_qs}")
        elif q_scales.dim() == 1:
            if q_scales.numel() != B * H_kv * (D // 32):
                raise RuntimeError(f"q_scales numel {q_scales.numel()} != expected for {expected_qs}")
        else:
            raise RuntimeError(f"q_scales must be 3D {expected_qs} or flat 1D")

        return dev, B, H_q, H_kv, D, max_blocks, page_size, gqa_group

    def __call__(
        self,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_pool: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_pool: torch.Tensor,
        v_chan_scale: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        m_partial: torch.Tensor,
        l_partial: torch.Tensor,
        o_partial: torch.Tensor,
        sync_counter: torch.Tensor,
        num_splits: int,
        target_counter: int,
        softmax_scale: float,
    ) -> torch.Tensor:
        dev, B, H_q, H_kv, D, max_blocks, page_size, gqa_group = self.validate_inputs(
            q_fp8, q_scales, k_pool, k_chan_scale, v_pool, v_chan_scale, block_table, seq_lens
        )
        ns = int(num_splits)
        if ns <= 0:
            raise RuntimeError("num_splits must be >= 1")
        if not self._supported:
            raise RuntimeError(f"{self._op_name} launch failed: operation not supported")
        if D not in _SUPPORTED_D:
            raise NotImplementedError(f"mxfp8_decode_paged launch failed: unsupported head_dim={D}")

        if ns > 1:
            if (
                m_partial.numel() < B * H_q * ns
                or l_partial.numel() < B * H_q * ns
                or o_partial.numel() < B * H_q * ns * D
            ):
                raise RuntimeError(
                    "mxfp8_decode_paged: num_splits > 1 requires partial buffers sized for B * H_q * num_splits"
                )
            if m_partial.device != dev or l_partial.device != dev or o_partial.device != dev:
                raise RuntimeError(f"mxfp8_decode_paged: partial buffers must be on {dev}")
            if sync_counter.numel() > 0:
                if sync_counter.device != dev or sync_counter.numel() < B * H_q:
                    raise RuntimeError(
                        "mxfp8_decode_paged: sync_counter must be on same device with >= B * H_q entries"
                    )

        return self.run_fast(
            q_fp8,
            q_scales,
            k_pool,
            k_chan_scale,
            v_pool,
            v_chan_scale,
            block_table,
            seq_lens,
            m_partial,
            l_partial,
            o_partial,
            sync_counter,
            ns,
            int(target_counter),
            float(softmax_scale),
            B=B,
            H_q=H_q,
            H_kv=H_kv,
            D=D,
            max_blocks=max_blocks,
            page_size=page_size,
            gqa_group=gqa_group,
            dev=dev,
            pre_contig=False,
            out=None,
        )

    def run_fast(
        self,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_pool: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_pool: torch.Tensor,
        v_chan_scale: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        m_partial: Optional[torch.Tensor],
        l_partial: Optional[torch.Tensor],
        o_partial: Optional[torch.Tensor],
        sync_counter: Optional[torch.Tensor],
        num_splits: int,
        target_counter: int,
        softmax_scale: float,
        *,
        B: Optional[int] = None,
        H_q: Optional[int] = None,
        H_kv: Optional[int] = None,
        D: Optional[int] = None,
        max_blocks: Optional[int] = None,
        page_size: Optional[int] = None,
        gqa_group: Optional[int] = None,
        dev: Optional[torch.device] = None,
        pre_contig: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Low-latency execution path (skips redundant shape/dtype checks for pre-validated callers)."""
        if not self._supported:
            raise RuntimeError(f"{self._op_name} launch failed: operation not supported")

        if dev is None:
            dev = q_fp8.device
        if B is None:
            B = int(q_fp8.size(0))
        if H_q is None:
            H_q = int(q_fp8.size(1))
        if D is None:
            D = int(q_fp8.size(2))
        if page_size is None:
            page_size = int(k_pool.size(1))
            if page_size <= 0 or page_size % _MIN_PAGE_SIZE != 0:
                raise NotImplementedError(
                    f"page_size={page_size} must be a positive multiple of {_MIN_PAGE_SIZE} (MXFP8 sf_vec_size)."
                )
        if H_kv is None:
            H_kv = int(k_pool.size(2))
        if max_blocks is None:
            max_blocks = int(block_table.size(1))
        if gqa_group is None:
            gqa_group = H_q // H_kv

        if D not in _SUPPORTED_D:
            raise NotImplementedError(f"mxfp8_decode_paged launch failed: unsupported head_dim={D}")

        o, needs_copy = _alloc_out((B, H_q, D), dev, out)
        if B == 0:
            return _finalize_out(o, out, needs_copy)

        q_c = _align_clone(q_fp8, 16, pre_contig=pre_contig)
        qs_c = _align_clone(q_scales, 4, pre_contig=pre_contig)
        k_c = _require_aligned16(k_pool, self._op_name, "k_pool", pre_contig=pre_contig)
        ks_c = _align_clone(k_chan_scale, 4, pre_contig=pre_contig)
        v_c = _require_aligned16(v_pool, self._op_name, "v_pool", pre_contig=pre_contig)
        vs_c = _align_clone(v_chan_scale, 16, pre_contig=pre_contig)
        sl_c = seq_lens if pre_contig else _contig(seq_lens)
        bt_c = (block_table if pre_contig else _contig(block_table)) if block_table.numel() > 0 else sl_c

        k_u8 = k_c.view(torch.uint8).view(-1) if k_c.numel() > 0 else q_c.view(torch.uint8).view(-1)
        v_u8 = v_c.view(torch.uint8).view(-1) if v_c.numel() > 0 else q_c.view(torch.uint8).view(-1)

        ns = int(num_splits)
        tc = int(target_counter)
        op_copy_back = False
        if ns > 1:
            assert m_partial is not None and l_partial is not None and o_partial is not None
            mp_f32 = (m_partial if pre_contig else _contig(m_partial)).view(-1)
            lp_f32 = (l_partial if pre_contig else _contig(l_partial)).view(-1)
            op_f32 = (o_partial if pre_contig else _contig(o_partial)).view(-1)
            if (op_f32.data_ptr() & 15) != 0:
                op_f32 = op_f32.clone()
                op_copy_back = True
            has_sync = 1 if (sync_counter is not None and sync_counter.numel() > 0) else 0
            if has_sync and tc < 0:
                # DecodePagedPlan self-resetting sync_counter sentinel: winning CTA resets sync_counter[bhq] = 0
                has_sync = 2
                tc = -tc
            sc_i32 = (sync_counter if pre_contig else _contig(sync_counter)).view(-1) if has_sync else sl_c.view(-1)
        else:
            # Never dereferenced when num_splits == 1; pass valid non-null CUDA placeholders (zero allocation)
            mp_f32 = vs_c.view(-1)
            lp_f32 = vs_c.view(-1)
            op_f32 = vs_c.view(-1)
            sc_i32 = sl_c.view(-1)
            has_sync = 0

        q_groups_per_kv = (gqa_group + 15) // 16
        grid_x = B * H_kv * q_groups_per_kv

        self._launch(
            q_c,
            qs_c,
            k_u8,
            ks_c,
            v_u8,
            vs_c,
            bt_c,
            sl_c,
            o,
            mp_f32,
            lp_f32,
            op_f32,
            sc_i32,
            B,
            H_q,
            H_kv,
            max_blocks,
            ns,
            tc,
            has_sync,
            page_size,
            float(softmax_scale) * _LOG2E,
            grid_x,
            D,
            dev,
        )
        if ns > 1 and has_sync == 0:
            if op_copy_back or op_f32.data_ptr() != o_partial.data_ptr():
                o_partial.copy_(op_f32.view_as(o_partial))
            if mp_f32.data_ptr() != m_partial.data_ptr():
                m_partial.copy_(mp_f32.view_as(m_partial))
            if lp_f32.data_ptr() != l_partial.data_ptr():
                l_partial.copy_(lp_f32.view_as(l_partial))
        return _finalize_out(o, out, needs_copy)

    def _launch(
        self,
        q_c: torch.Tensor,
        qs_c: torch.Tensor,
        k_u8: torch.Tensor,
        ks_c: torch.Tensor,
        v_u8: torch.Tensor,
        vs_c: torch.Tensor,
        bt_c: torch.Tensor,
        sl_c: torch.Tensor,
        o: torch.Tensor,
        mp_f32: torch.Tensor,
        lp_f32: torch.Tensor,
        op_f32: torch.Tensor,
        sc_i32: torch.Tensor,
        B: int,
        H_q: int,
        H_kv: int,
        max_blocks: int,
        ns: int,
        tc: int,
        has_sync: int,
        page_size: int,
        scale_log2: float,
        grid_x: int,
        D: int,
        dev: torch.device,
    ) -> None:
        raise NotImplementedError


# Import per-arch subclasses after base definitions to avoid circular imports while keeping
# ArchDispatcher construction zero-CUDA at module import time.
from .sm90 import DecodeSM90, PagedPrefillSM90, PrefillSM90  # noqa: E402
from .sm100 import DecodeSM100, PagedPrefillSM100, PrefillSM100  # noqa: E402
from .sm120 import DecodeSM120, PagedPrefillSM120, PrefillSM120  # noqa: E402

_PREFILL_DISPATCH = ArchDispatcher(
    "mxfp8_attn_fwd",
    {12: PrefillSM120, 10: PrefillSM100, 9: PrefillSM90},
    err_cls=RuntimeError,
)
_PAGED_PREFILL_DISPATCH = ArchDispatcher(
    "mxfp8_attn_fwd_paged",
    {12: PagedPrefillSM120, 10: PagedPrefillSM100, 9: PagedPrefillSM90},
    err_cls=RuntimeError,
)
_DECODE_DISPATCH = ArchDispatcher(
    "mxfp8_decode_paged",
    {12: DecodeSM120, 10: DecodeSM100, 9: DecodeSM90},
    err_cls=RuntimeError,
)


def get_prefill_op(device) -> PrefillBase:
    return _PREFILL_DISPATCH.get(device, "mxfp8_attn_fwd")


def get_paged_prefill_op(device) -> PagedPrefillBase:
    return _PAGED_PREFILL_DISPATCH.get(device, "mxfp8_attn_fwd_paged")


def get_decode_op(device) -> DecodeBase:
    return _DECODE_DISPATCH.get(device, "mxfp8_decode_paged")


def mxfp8_attn_fwd(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scales: torch.Tensor,
    v_fp8: torch.Tensor,
    v_scales: torch.Tensor,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_fp8.is_cuda and v_fp8.is_cuda):
        raise RuntimeError("q/k/v must be CUDA tensors")
    return _PREFILL_DISPATCH.get(q_fp8.device, "mxfp8_attn_fwd")(
        q_fp8, q_scales, k_fp8, k_scales, v_fp8, v_scales, softmax_scale, causal
    )


def mxfp8_attn_fwd_paged(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool: torch.Tensor,
    v_chan_scale: torch.Tensor,
    qo_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    work_units: torch.Tensor,
    total_work: int,
    causal: bool,
    softmax_scale: float,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
        raise RuntimeError("q / k_pool / v_pool must be CUDA")
    return _PAGED_PREFILL_DISPATCH.get(q_fp8.device, "mxfp8_attn_fwd_paged")(
        q_fp8,
        q_scales,
        k_pool,
        k_chan_scale,
        v_pool,
        v_chan_scale,
        qo_indptr,
        paged_kv_indices,
        paged_kv_indptr,
        paged_kv_last_page_len,
        work_units,
        total_work,
        causal,
        softmax_scale,
    )


def mxfp8_decode_paged(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool: torch.Tensor,
    v_chan_scale: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    m_partial: torch.Tensor,
    l_partial: torch.Tensor,
    o_partial: torch.Tensor,
    sync_counter: torch.Tensor,
    num_splits: int,
    target_counter: int,
    softmax_scale: float,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
        raise RuntimeError("q / k_pool / v_pool must be CUDA")
    return _DECODE_DISPATCH.get(q_fp8.device, "mxfp8_decode_paged")(
        q_fp8,
        q_scales,
        k_pool,
        k_chan_scale,
        v_pool,
        v_chan_scale,
        block_table,
        seq_lens,
        m_partial,
        l_partial,
        o_partial,
        sync_counter,
        num_splits,
        target_counter,
        softmax_scale,
    )
