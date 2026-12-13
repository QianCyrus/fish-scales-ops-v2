#!/usr/bin/env python3
"""Two-source MoE inference benchmark. See bench/README.md for method definitions."""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.distributed as dist


H, I, E, K = 2048, 512, 256, 8
EP, LOCAL_E = 2, E // 2


class Batch(NamedTuple):
    x: torch.Tensor
    ids: torch.Tensor
    probs: torch.Tensor


def make_batch(m, rank, route, seed, device):
    """Recreate either source independently, including when running the single GPU control."""
    g = torch.Generator(device=device).manual_seed(seed + 2 * m + rank)
    x = torch.randn((m, H), dtype=torch.bfloat16, device=device, generator=g)
    scores = torch.randn((m, E), dtype=torch.float32, device=device, generator=g)
    if route == "uniform":
        ids = scores.topk(K, dim=1).indices
    elif route == "local":
        # Exactly round(20% of M) tokens cross GPUs, splitting their eight experts 4+4.
        lo = rank * LOCAL_E
        ids = scores[:, lo:lo + LOCAL_E].topk(K, dim=1).indices + lo
        other = LOCAL_E - lo
        mixed = torch.randperm(m, generator=g, device=device)[:round(m / 5)]
        ids[mixed, K // 2:] = scores[mixed, other:other + LOCAL_E].topk(K // 2, dim=1).indices + other
        order = torch.rand((m, K), device=device, generator=g).argsort(1)
        ids = ids.gather(1, order)
    else:
        raise ValueError(route)
    probs = torch.randn((m, K), dtype=torch.float32, device=device, generator=g).softmax(dim=1)
    return Batch(x, ids.int(), probs)


def join(inputs):
    return Batch(*(torch.cat(parts, dim=0) for parts in zip(*inputs)))


def traffic(ids, rank):
    remote = ids // LOCAL_E != rank
    return dict(
        tokens_touching_local=int((~remote).any(1).sum()),
        tokens_touching_remote=int(remote.any(1).sum()),
        tokens_touching_both=int((remote.any(1) & (~remote).any(1)).sum()),
        remote_token_fraction=float(remote.any(1).float().mean()),
        remote_assignment_fraction=float(remote.float().mean()),
    )


def make_experts(fso, rank, seed, device, need_shard):
    """Use identical checkpoint bytes in the independent full layer and each shard."""
    g = torch.Generator(device=device).manual_seed(seed)
    def rand(n, k, low, high):
        return torch.randint(low, high, (E, n, k), dtype=torch.uint8, device=device, generator=g)

    w13, w2 = rand(2 * I, H // 2, 0, 256), rand(H, I // 2, 0, 256)
    s13, s2 = rand(2 * I, H // 32, 119, 122), rand(H, I // 32, 120, 123)

    def prepare(s):
        return fso.moe.prepare_experts(w13[s], w2[s], format="mxfp4", sw13=s13[s], sw2=s2[s])

    return prepare(slice(None)), prepare(slice(rank * LOCAL_E, (rank + 1) * LOCAL_E)) if need_shard else None


def localize(ids, rank):
    local = ids - rank * LOCAL_E
    return local.masked_fill((local < 0) | (local >= LOCAL_E), -1)


def all_gather(tensor):
    out = tensor.new_empty((EP * tensor.size(0), *tensor.shape[1:]))
    dist.all_gather_into_tensor(out, tensor)
    return out


class Nccl:
    """AllGather activations and both router outputs. Scatter the sum of rank partials."""

    def __init__(self, rank):
        self.rank = rank

    def dispatch(self, batch):
        x, ids, probs = map(all_gather, batch)
        return Batch(x, localize(ids, self.rank), probs), None

    def combine(self, partial, handle):
        result = partial.new_empty((partial.size(0) // EP, H))
        dist.reduce_scatter_tensor(result, partial, op=dist.ReduceOp.SUM)
        return result


def mask_capacity(received, valid_rows, rows):
    # GPU-only receive counts. The non-expanded DeepEP tail is uninitialized.
    valid = rows < valid_rows
    return Batch(received.x, torch.where(valid, received.ids, -1), torch.where(valid, received.probs, 0.0))


class DeepEP:
    """DeepEP v2 EPBuffer, one received row per (source token, destination rank)."""

    def __init__(self, buffer, m, device, cpu_sync, num_sms):
        import deep_ep
        self.idx_dtype = deep_ep.topk_idx_t
        self.buffer = buffer
        self.cpu_sync = cpu_sync
        self.m = m
        self.rows = torch.arange(EP * m, device=device, dtype=torch.int32)[:, None]
        self.num_sms = num_sms

    def dispatch(self, batch):
        # A fresh dispatch (including layout) belongs to each forward. The default
        # current-stream wait orders both EP calls with FSO, also during capture.
        x, ids, probs, handle, _ = self.buffer.dispatch(
            batch.x, topk_idx=batch.ids.to(self.idx_dtype), topk_weights=batch.probs,
            num_experts=E, num_max_tokens_per_rank=self.m, num_sms=self.num_sms,
            do_expand=False, do_cpu_sync=self.cpu_sync,
        )
        received = Batch(x, ids.int(), probs)
        if not self.cpu_sync:
            received = mask_capacity(received, handle.psum_num_recv_tokens_per_scaleup_rank[-1], self.rows)
        return received, handle

    def combine(self, partial, handle):
        # FSO already multiplied each FC2 result by its original router probability.
        return self.buffer.combine(partial, handle)[0]


def identity_partial(received):
    """Return one copy per participating rank, selecting zero for inactive NCCL rows."""
    return torch.where((received.ids >= 0).any(1, keepdim=True), received.x, 0)


def identity_reference(batch):
    destinations = batch.ids // LOCAL_E
    copies = 1 + (destinations != destinations[:, :1]).any(1, keepdim=True).int()
    return batch.x * copies


def check_dispatch(received, handle, sources, rank):
    """Match source tokens, local IDs and probabilities exactly outside timed regions."""
    ids = localize(sources.ids, rank)
    if handle is None:
        rows = torch.arange(len(ids), device=ids.device)
    else:
        n = int(handle.psum_num_recv_tokens_per_scaleup_rank[-1])
        rows = handle.recv_src_metadata[:n, 0].long()
        wanted = (ids >= 0).any(1).nonzero().flatten()
        torch.testing.assert_close(rows.sort().values, wanted, rtol=0, atol=0)
        if (received.ids[n:] != -1).any() or (received.probs[n:] != 0).any():
            raise AssertionError("Unmasked DeepEP capacity rows")
    for got, want in zip(received, Batch(sources.x, ids, sources.probs)):
        torch.testing.assert_close(got[:len(rows)], want[rows], rtol=0, atol=0)
    return dict(received_rows=len(rows), capacity_rows=len(received.x),
                local_assignments=int((ids >= 0).sum()))


def check_output(y, reference, exact=False):
    if y.shape != reference.shape or y.dtype != torch.bfloat16:
        raise AssertionError((y.shape, y.dtype, reference.shape))
    if exact:
        torch.testing.assert_close(y, reference, rtol=0, atol=0)
    delta = y.float() - reference.float()
    norm = torch.linalg.vector_norm
    rel = norm(delta) / norm(reference.float()).clamp_min(1e-12)
    by_row = norm(delta, dim=1) / norm(reference.float(), dim=1).clamp_min(1e-12)
    result = dict(rel_l2=float(rel), max_row_rel_l2=float(by_row.max()), max_abs=float(delta.abs().max()))
    if not (result["rel_l2"] <= 0.01 and result["max_row_rel_l2"] <= 0.02):
        raise AssertionError(f"Mismatch vs unsharded FSO layer {result}")
    return result
