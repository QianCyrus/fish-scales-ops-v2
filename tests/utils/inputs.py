"""Deterministic random and OOD/extreme-value test input generators."""
from __future__ import annotations

import dataclasses
from typing import Sequence

import torch


def _cpu_gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(int(seed))


def _to_dev(t: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    dev = torch.device(device)
    if dev.type == "cpu":
        return t
    return t.to(device=dev)


@dataclasses.dataclass
class QuantInputs:
    x: torch.Tensor
    gu: torch.Tensor | None = None
    w: torch.Tensor | None = None
    sx_f32: torch.Tensor | None = None
    sw_f32: torch.Tensor | None = None
    slot_of_flat: torch.Tensor | None = None


@dataclasses.dataclass
class DenseInputs:
    x: torch.Tensor
    w: torch.Tensor
    bias: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    acc_ref: torch.Tensor | None = None


@dataclasses.dataclass
class MoeInputs:
    hidden: torch.Tensor
    w13: torch.Tensor
    w2: torch.Tensor
    topk_ids: torch.Tensor
    topk_w: torch.Tensor
    bias: torch.Tensor | None = None
    bias_scale: torch.Tensor | None = None


@dataclasses.dataclass
class PrefillInputs:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor


@dataclasses.dataclass
class PagedPrefillInputs:
    q_list: list[torch.Tensor]
    k_list: list[torch.Tensor]
    v_list: list[torch.Tensor]
    q_full: torch.Tensor
    q_fp8: torch.Tensor
    q_scales: torch.Tensor
    k_pool: torch.Tensor
    k_chan_scale: torch.Tensor
    v_pool: torch.Tensor
    v_chan_scale: torch.Tensor
    qo_indptr: torch.Tensor
    paged_kv_indices: torch.Tensor
    paged_kv_indptr: torch.Tensor
    paged_kv_last_page_len: torch.Tensor


@dataclasses.dataclass
class DecodePagedInputs:
    q_bf16: torch.Tensor
    k_bf16: torch.Tensor
    v_bf16: torch.Tensor
    q_fp8: torch.Tensor
    q_scales: torch.Tensor
    k_pool: torch.Tensor
    k_chan_scale: torch.Tensor
    v_pool: torch.Tensor
    v_chan_scale: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor


@dataclasses.dataclass
class CommInputs:
    x_local: torch.Tensor
    x_all: list[torch.Tensor]
    residual: torch.Tensor | None = None
    norm_weight: torch.Tensor | None = None


def make_quant_inputs(
    m: int,
    k: int,
    *,
    device: str | torch.device = "cuda",
    seed: int = 2026,
    ood: bool = False,
    with_grouped: bool = False,
    topk: int = 8,
    num_groups: int = 16,
    m_cap: int = 64,
) -> QuantInputs:
    """Generate deterministic bf16 inputs (plus optional OOD spikes & grouped slots) for quant tests."""
    g = _cpu_gen(seed)
    x = (torch.randn((m, k), generator=g, dtype=torch.float32) * 2.5).to(torch.bfloat16)
    gu = (torch.randn((m, 2 * k), generator=g, dtype=torch.float32) * 1.5).to(torch.bfloat16)
    w = (torch.randn((m, k), generator=g, dtype=torch.float32) * 1.2).to(torch.bfloat16)

    if ood and m > 0 and k >= 128:
        x[0, :32] = 0.0
        x[0, 32:64] = -0.0
        x[0, 64:96] = 1e-12  # below 1e-10 floor
        x[0, 96:128] = 1e4
        if m > 1:
            x[-1, :] = torch.pow(
                2.0, torch.linspace(-10.0, 10.0, k, dtype=torch.float32)
            ).to(torch.bfloat16)
        gu[0, :64] = 0.0
        gu[0, 64:128] = 50.0
        w[0, :32] = -448.0

    m_pad = max(4, ((m + 3) // 4) * 4)
    kb = max(1, k // 128)
    exp_a = torch.randint(-8, 8, (m_pad, kb), generator=g, dtype=torch.int32)
    sx_f32 = torch.pow(2.0, exp_a.float())
    n_blk = max(1, (m + 127) // 128)
    exp_w = torch.randint(-8, 8, (n_blk, kb), generator=g, dtype=torch.int32)
    sw_f32 = torch.pow(2.0, exp_w.float())

    slot = None
    if with_grouped:
        slot_cpu = torch.full((m * topk,), -1, dtype=torch.int32)
        counts = [0] * num_groups
        for f in range(m * topk):
            if f % 11 == 0:
                continue
            e = (f * 7 + 3) % num_groups
            if counts[e] < m_cap:
                slot_cpu[f] = e * m_cap + counts[e]
                counts[e] += 1
        slot = _to_dev(slot_cpu, device)

    return QuantInputs(
        x=_to_dev(x, device),
        gu=_to_dev(gu, device),
        w=_to_dev(w, device),
        sx_f32=_to_dev(sx_f32, device),
        sw_f32=_to_dev(sw_f32, device),
        slot_of_flat=slot,
    )


def make_dense_inputs(
    m: int,
    n: int,
    k: int,
    *,
    device: str | torch.device = "cuda",
    seed: int = 1009,
    mode: str = "normal",
    with_epilogue: bool = False,
) -> DenseInputs:
    """Generate deterministic dense GEMM inputs (`mode`: 'normal', 'exact', or 'ood')."""
    g = _cpu_gen(seed)
    acc_ref = None
    if mode == "exact":
        x_i = torch.randint(-4, 5, (m, k), generator=g, dtype=torch.int32)
        if m > 0:
            x_i.view(m, k // 32, 32)[:, :, 0] = 4
        x = x_i.to(torch.bfloat16)

        w_i = torch.randint(-2, 3, (n, k), generator=g, dtype=torch.int32)
        w_i.view(n, k // 32, 32)[:, :, 0] = 2
        w = w_i.to(torch.bfloat16)
        acc_ref = _to_dev((x.double() @ w.double().t()).float(), device)
        bias = (
            torch.randint(-8, 9, (n,), generator=g, dtype=torch.int32).float() * 0.125
        ).to(torch.bfloat16)
        residual = (
            torch.randint(-8, 9, (m, n), generator=g, dtype=torch.int32).float() * 0.125
        ).to(torch.bfloat16)
    elif mode == "ood":
        ch = torch.pow(2.0, torch.linspace(-6.0, 6.0, k, dtype=torch.float32))
        x = (torch.randn((m, k), generator=g, dtype=torch.float32) * 0.25 * ch).to(torch.bfloat16)
        w = (torch.randn((n, k), generator=g, dtype=torch.float32) / (k ** 0.5)).to(torch.bfloat16)
        if m > 0:
            x[0, :32] = 0.0
            if m > 1 and k >= 64:
                # Cancellation + saturated output probe
                x[1, :32] = 200.0
                x[1, 32:64] = -200.0
                w[0, :64] = 1.0
        bias = (torch.randn((n,), generator=g, dtype=torch.float32) * 8.0).to(torch.bfloat16)
        residual = (torch.randn((m, n), generator=g, dtype=torch.float32) * 4.0).to(torch.bfloat16)
    elif mode == "normal":
        x = (torch.randn((m, k), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        w = (torch.randn((n, k), generator=g, dtype=torch.float32) / (k ** 0.5)).to(torch.bfloat16)
        bias = (torch.randn((n,), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        residual = (torch.randn((m, n), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    else:
        raise ValueError(f"Unknown dense input mode {mode!r}")

    return DenseInputs(
        x=_to_dev(x, device),
        w=_to_dev(w, device),
        bias=_to_dev(bias, device) if (with_epilogue or mode == "exact") else None,
        residual=_to_dev(residual, device) if (with_epilogue or mode == "exact") else None,
        acc_ref=acc_ref,
    )


def make_moe_routing(
    m: int,
    e: int,
    topk: int,
    *,
    device: str | torch.device = "cuda",
    seed: int = 42,
    routing: str = "uniform",
    pad_fraction: float = 0.0,
    id_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic topk_ids & topk_w under uniform/zipf/hot/padded/all_skip."""
    g = _cpu_gen(seed)
    if m == 0:
        return (
            _to_dev(torch.empty((0, topk), dtype=id_dtype), device),
            _to_dev(torch.empty((0, topk), dtype=torch.float32), device),
        )

    if routing == "uniform":
        ids = torch.stack([torch.randperm(e, generator=g)[:topk] for _ in range(m)])
    elif routing == "zipf":
        probs = 1.0 / torch.pow(torch.arange(1, e + 1, dtype=torch.float64), 1.2)
        probs = probs / probs.sum()
        ids = torch.multinomial(probs.expand(m, -1), topk, replacement=False, generator=g)
    elif routing == "hot":
        ids = torch.stack([torch.randperm(e, generator=g)[:topk] for _ in range(m)])
        ids[:, 0] = e // 3
    elif routing == "duplicate":
        ids = torch.zeros((m, topk), dtype=torch.int64)
    elif routing == "padded":
        ids = torch.stack([torch.randperm(e, generator=g)[:topk] for _ in range(m)])
        ids[::2, 0] = -1
        if topk > 1:
            ids[::3, 1] = e
        if m >= 4:
            ids[3 * m // 4 :, :] = -1
    elif routing == "all_skip":
        ids = torch.full((m, topk), -1, dtype=torch.int64)
        if m >= 2:
            ids[1::2, :] = e
    else:
        raise ValueError(f"Unknown MoE routing mode {routing!r}")

    if pad_fraction > 0.0 and routing not in ("padded", "all_skip"):
        mask = torch.rand((m, topk), generator=g) < float(pad_fraction)
        sentinel = torch.where(
            (torch.arange(m, dtype=torch.int64)[:, None] % 2) == 0,
            torch.full((m, topk), -1, dtype=torch.int64),
            torch.full((m, topk), e, dtype=torch.int64),
        )
        ids = torch.where(mask, sentinel, ids)

    wts = torch.softmax(torch.randn((m, topk), generator=g, dtype=torch.float32), dim=-1)
    if routing == "all_skip":
        wts.fill_(1.0 / max(1, topk))
    return _to_dev(ids.to(id_dtype).contiguous(), device), _to_dev(wts.contiguous(), device)


def make_moe_inputs(
    m: int,
    e: int,
    topk: int,
    h: int,
    inter: int,
    *,
    device: str | torch.device = "cuda",
    seed: int = 5000,
    routing: str = "uniform",
    ood: bool = False,
    pad_fraction: float = 0.0,
    with_bias: bool = False,
    id_dtype: torch.dtype = torch.int32,
) -> MoeInputs:
    """Generate deterministic MoE layer weights, activations, and routing."""
    g = _cpu_gen(seed)
    h_scale = 2.5 if ood else 0.25
    hidden = (torch.randn((m, h), generator=g, dtype=torch.float32) * h_scale).to(torch.bfloat16)
    if ood and m > 0 and h >= 64:
        hidden[0, :32] = 0.0
        hidden[0, 32:64] = 24.0
        if m > 1:
            hidden[1, :32] = -24.0
    w13 = (torch.randn((e, 2 * inter, h), generator=g, dtype=torch.float32) * (0.5 / (h ** 0.5))).to(torch.bfloat16)
    w2 = (torch.randn((e, h, inter), generator=g, dtype=torch.float32) * (0.5 / (inter ** 0.5))).to(torch.bfloat16)
    ids, wts = make_moe_routing(
        m, e, topk, device=device, seed=seed + 17, routing=routing, pad_fraction=pad_fraction, id_dtype=id_dtype
    )
    bias = None
    bias_scale = None
    if with_bias:
        bias = _to_dev((torch.randn((m, h), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16), device)
        bias_scale = _to_dev(torch.sigmoid(torch.randn((m,), generator=g, dtype=torch.float32)), device)

    return MoeInputs(
        hidden=_to_dev(hidden, device),
        w13=_to_dev(w13, device),
        w2=_to_dev(w2, device),
        topk_ids=ids,
        topk_w=wts,
        bias=bias,
        bias_scale=bias_scale,
    )


def make_prefill_inputs(
    b: int,
    sq: int,
    sk: int,
    hq: int,
    hkv: int,
    d: int,
    *,
    device: str | torch.device = "cuda",
    seed: int = 1000,
    ood: bool = False,
) -> PrefillInputs:
    """Generate deterministic bf16 Q/K/V for contiguous attention prefill."""
    g = _cpu_gen(seed)
    q = (torch.randn((b, sq, hq, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    k = (torch.randn((b, sk, hkv, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    v = (torch.randn((b, sk, hkv, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    if ood and b > 0 and sq > 0 and sk > 0:
        ch = torch.pow(2.0, torch.linspace(-6.0, 6.0, d, dtype=torch.float32)).to(torch.bfloat16)
        q = q * ch
        k = k * ch.flip(0)
        v = v * ch
        q[:, 0, 0, :] *= 4.0
        k[:, -1, 0, :] *= 4.0
    return PrefillInputs(q=_to_dev(q, device), k=_to_dev(k, device), v=_to_dev(v, device))


def make_paged_prefill_inputs(
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    hq: int,
    hkv: int,
    d: int,
    page_size: int,
    *,
    device: str | torch.device = "cuda",
    seed: int = 2000,
    shuffle_pages: bool = True,
    poison_tail_nan: bool = False,
    ood: bool = False,
) -> PagedPrefillInputs:
    """Generate deterministic ragged Q and paged KV pool for paged prefill tests."""
    from fish_scales_ops.attention.backends import (
        sm120_mxfp8_decode as dec_bk,
        sm120_mxfp8_paged_prefill as pp_bk,
    )

    assert len(q_lens) == len(kv_lens)
    dev = torch.device(device)
    g = _cpu_gen(seed)

    q_list = [
        _to_dev((torch.randn((ql, hq, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16), dev)
        for ql in q_lens
    ]
    k_list = [
        _to_dev((torch.randn((kvl, hkv, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16), dev)
        for kvl in kv_lens
    ]
    v_list = [
        _to_dev((torch.randn((kvl, hkv, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16), dev)
        for kvl in kv_lens
    ]
    if ood:
        ch = _to_dev(torch.pow(2.0, torch.linspace(-6.0, 6.0, d, dtype=torch.float32)).to(torch.bfloat16), dev)
        q_list = [q * ch for q in q_list]
        k_list = [k * ch.flip(0) for k in k_list]
        v_list = [v * ch for v in v_list]

    q_full = torch.cat(q_list, dim=0).contiguous() if q_list else torch.empty((0, hq, d), dtype=torch.bfloat16, device=dev)
    qo_indptr = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device=dev)
    if q_lens:
        qo_indptr[1:] = torch.tensor(list(q_lens), dtype=torch.int32, device=dev).cumsum(0)
    q_fp8, q_scales = pp_bk.quantize_q_ragged(q_full, hq)

    last_lens, padded_k, padded_v, pages_per_b = [], [], [], []
    for k_bf16, v_bf16 in zip(k_list, v_list):
        s = int(k_bf16.size(0))
        if s == 0:
            last_lens.append(0)
            pages_per_b.append(0)
            continue
        n_pages = (s + page_size - 1) // page_size
        s_pad = n_pages * page_size
        if s_pad > s:
            kf = torch.cat([k_bf16, torch.zeros(s_pad - s, hkv, d, dtype=k_bf16.dtype, device=dev)], dim=0)
            vf = torch.cat([v_bf16, torch.zeros(s_pad - s, hkv, d, dtype=v_bf16.dtype, device=dev)], dim=0)
        else:
            kf, vf = k_bf16, v_bf16
        last_lens.append(s - (n_pages - 1) * page_size)
        padded_k.append(kf.reshape(1, s_pad, hkv, d))
        padded_v.append(vf.reshape(1, s_pad, hkv, d))
        pages_per_b.append(n_pages)

    if padded_k:
        all_k = torch.cat([kf.reshape(-1, hkv, d) for kf in padded_k], dim=0)
        all_v = torch.cat([vf.reshape(-1, hkv, d) for vf in padded_v], dim=0)
    else:
        all_k = torch.ones((1, hkv, d), dtype=torch.bfloat16, device=dev)
        all_v = torch.ones((1, hkv, d), dtype=torch.bfloat16, device=dev)

    k_cs = dec_bk.compute_k_chan_scale(all_k)
    v_cs = dec_bk.compute_v_chan_scale(all_v)

    if padded_k:
        k_caches, v_caches = [], []
        for kf, vf in zip(padded_k, padded_v):
            kq, _, vq, _ = dec_bk.quantize_kv_to_paged(
                kf, vf, page_size, k_chan_scale=k_cs, v_chan_scale=v_cs
            )
            k_caches.append(kq.squeeze(0))
            v_caches.append(vq.squeeze(0))
        k_lin = torch.cat(k_caches, dim=0).contiguous()
        v_lin = torch.cat(v_caches, dim=0).contiguous()
    else:
        k_lin = torch.zeros((1, page_size, hkv, d), dtype=torch.float8_e4m3fn, device=dev)
        v_lin = torch.zeros((1, d, hkv, page_size), dtype=torch.float8_e4m3fn, device=dev)

    total_p = int(k_lin.size(0))
    if shuffle_pages and total_p > 1:
        perm = _to_dev(torch.randperm(total_p, generator=g, dtype=torch.int64), dev)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(total_p, device=dev, dtype=torch.int64)
        k_pool = k_lin[inv].contiguous()
        v_pool = v_lin[inv].contiguous()
        paged_kv_indices = perm.to(torch.int32).contiguous()
    else:
        k_pool, v_pool = k_lin, v_lin
        paged_kv_indices = torch.arange(total_p, dtype=torch.int32, device=dev)

    paged_kv_indptr = torch.zeros(len(pages_per_b) + 1, dtype=torch.int32, device=dev)
    if pages_per_b:
        paged_kv_indptr[1:] = torch.tensor(pages_per_b, dtype=torch.int32, device=dev).cumsum(0)
    last_page_len = torch.tensor(last_lens, dtype=torch.int32, device=dev)

    if poison_tail_nan and sum(pages_per_b) > 0:
        for b_idx, (np_b, ll) in enumerate(zip(pages_per_b, last_lens)):
            if np_b > 0 and 0 < ll < page_size:
                p_end = int(paged_kv_indptr[b_idx + 1].item()) - 1
                last_page = int(paged_kv_indices[p_end].item())
                v_pool.view(torch.uint8)[last_page, :, :, ll:] = 0x7F

    return PagedPrefillInputs(
        q_list=q_list,
        k_list=k_list,
        v_list=v_list,
        q_full=q_full,
        q_fp8=q_fp8,
        q_scales=q_scales,
        k_pool=k_pool,
        k_chan_scale=k_cs,
        v_pool=v_pool,
        v_chan_scale=v_cs,
        qo_indptr=qo_indptr,
        paged_kv_indices=paged_kv_indices,
        paged_kv_indptr=paged_kv_indptr,
        paged_kv_last_page_len=last_page_len,
    )


def make_decode_paged_inputs(
    b: int,
    hq: int,
    hkv: int,
    d: int,
    page_size: int,
    seq_lens_list: Sequence[int],
    *,
    device: str | torch.device = "cuda",
    seed: int = 3000,
    shuffle_pages: bool = True,
    poison_tail_nan: bool = False,
    ood: bool = False,
) -> DecodePagedInputs:
    """Generate deterministic quantized paged-KV decode inputs (with optional 0x7F tail NaN poisoning)."""
    from fish_scales_ops.attention.backends import sm120_mxfp8_decode as dec_bk

    assert len(seq_lens_list) == b
    dev = torch.device(device)
    g = _cpu_gen(seed)
    max_seq = max(seq_lens_list) if seq_lens_list else 0
    num_pages_per_seq = max(1, (max_seq + page_size - 1) // page_size)
    s_alloc = num_pages_per_seq * page_size

    q_bf16 = _to_dev((torch.randn((b, hq, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16), dev)
    k_bf16 = _to_dev((torch.randn((b, s_alloc, hkv, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16), dev)
    v_bf16 = _to_dev((torch.randn((b, s_alloc, hkv, d), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16), dev)

    if ood and b > 0:
        ch = _to_dev(torch.pow(2.0, torch.linspace(-6.0, 6.0, d, dtype=torch.float32)).to(torch.bfloat16), dev)
        q_bf16 = q_bf16 * ch
        k_bf16 = k_bf16 * ch.flip(0)
        v_bf16 = v_bf16 * ch
        for bi, sl in enumerate(seq_lens_list):
            if sl > 0:
                k_bf16[bi, sl - 1, 0, :] *= 6.0

    q_fp8, q_scales = dec_bk.quantize_q_grouped(q_bf16, hkv)
    k_cache, k_cs, v_cache, v_cs = dec_bk.quantize_kv_to_paged(k_bf16, v_bf16, page_size)
    k_lin = k_cache.reshape(b * num_pages_per_seq, page_size, hkv, d).contiguous()
    v_lin = v_cache.reshape(b * num_pages_per_seq, d, hkv, page_size).contiguous()

    total_p = b * num_pages_per_seq
    if shuffle_pages and total_p > 1:
        perm = _to_dev(torch.randperm(total_p, generator=g, dtype=torch.int64), dev)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(total_p, device=dev, dtype=torch.int64)
        k_pool = k_lin[inv].contiguous()
        v_pool = v_lin[inv].contiguous()
        block_table = perm.to(torch.int32).reshape(b, num_pages_per_seq).contiguous()
    else:
        k_pool, v_pool = k_lin, v_lin
        block_table = torch.arange(total_p, dtype=torch.int32, device=dev).reshape(b, num_pages_per_seq)

    seq_lens = torch.tensor(list(seq_lens_list), dtype=torch.int32, device=dev)

    if poison_tail_nan:
        for bi, sl in enumerate(seq_lens_list):
            if sl > 0 and (sl % page_size) != 0:
                last_blk = (sl - 1) // page_size
                tail_start = sl % page_size
                last_pg = int(block_table[bi, last_blk].item())
                v_pool.view(torch.uint8)[last_pg, :, :, tail_start:] = 0x7F
            elif sl == 0 and num_pages_per_seq > 0:
                pg0 = int(block_table[bi, 0].item())
                v_pool.view(torch.uint8)[pg0] = 0x7F

    return DecodePagedInputs(
        q_bf16=q_bf16,
        k_bf16=k_bf16,
        v_bf16=v_bf16,
        q_fp8=q_fp8,
        q_scales=q_scales,
        k_pool=k_pool,
        k_chan_scale=k_cs,
        v_pool=v_pool,
        v_chan_scale=v_cs,
        block_table=block_table,
        seq_lens=seq_lens,
    )


def make_comm_inputs(
    m: int,
    h: int,
    *,
    rank: int = 0,
    world_size: int = 2,
    device: str | torch.device = "cuda",
    seed: int = 1000,
    with_rmsnorm: bool = False,
    ood: bool = False,
) -> CommInputs:
    """Generate deterministic cross-rank inputs for P2P collective tests."""
    scale = 8.0 if ood else 1.0
    x_all = []
    for r in range(world_size):
        g = _cpu_gen(seed + r * 100003)
        xr = (torch.randn((m, h), generator=g, dtype=torch.float32) * scale).to(torch.bfloat16)
        if ood and m > 0 and h >= 64:
            xr[0, :32] = 0.0
            xr[0, 32:64] = (32.0 if r == 0 else -32.0)
        x_all.append(xr)

    x_local = _to_dev(x_all[rank], device)
    residual = None
    norm_weight = None
    if with_rmsnorm:
        gr = _cpu_gen(seed + 777777)
        residual = _to_dev((torch.randn((m, h), generator=gr, dtype=torch.float32) * scale).to(torch.bfloat16), device)
        norm_weight = _to_dev((torch.randn((h,), generator=gr, dtype=torch.float32) * 0.1).to(torch.bfloat16), device)

    return CommInputs(
        x_local=x_local,
        x_all=x_all,
        residual=residual,
        norm_weight=norm_weight,
    )


__all__ = [
    "QuantInputs",
    "DenseInputs",
    "MoeInputs",
    "PrefillInputs",
    "PagedPrefillInputs",
    "DecodePagedInputs",
    "CommInputs",
    "make_quant_inputs",
    "make_dense_inputs",
    "make_moe_routing",
    "make_moe_inputs",
    "make_prefill_inputs",
    "make_paged_prefill_inputs",
    "make_decode_paged_inputs",
    "make_comm_inputs",
]
