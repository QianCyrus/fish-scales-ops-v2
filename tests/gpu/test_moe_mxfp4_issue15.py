"""Opt-in Blackwell stress matrix. Set FSO_MXFP4_STRESS=1 to run 1000 replays per stream and shape."""

import os

import pytest
import torch

import fish_scales_ops as fso
from tests.utils.arch import current_sm_major


pytestmark = pytest.mark.skipif(
    os.environ.get("FSO_MXFP4_STRESS") != "1"
    or current_sm_major() not in (10, 12),
    reason="set FSO_MXFP4_STRESS=1 on an SM100 or SM120 family GPU",
)
E, H, I, TOPK = 256, 2048, 512, 8


@pytest.fixture(scope="module")
def checkpoint():
    gen = torch.Generator(device="cuda").manual_seed(201512)

    def weight(n, k):
        w = torch.randint(256, (E, n, k // 2), dtype=torch.uint8, device="cuda", generator=gen)
        sw = torch.randint(120, 126, (E, n, k // 32), dtype=torch.uint8, device="cuda", generator=gen)
        return w, sw

    w13, sw13 = weight(2 * I, H)
    w2, sw2 = weight(H, I)
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    assert ex.w2.data_ptr() == w2.data_ptr() and ex.w13.dtype == torch.uint8
    assert torch.equal(ex.w13[:, ::2], w13[:, :I]) and torch.equal(ex.w13[:, 1::2], w13[:, I:])
    # Only the baseline expands FP4 into the exactly representable E4M3 subset.
    # Decode in chunks to bound temporary storage on the smaller consumer GPU.
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")

    def decode(packed, scale):
        shape = (*packed.shape[:-1], 2 * packed.shape[-1])
        fp8 = torch.empty(shape, dtype=torch.float8_e4m3fn, device="cuda")
        ref = torch.empty(shape, dtype=torch.float64, device="cuda")
        for a, q, out, s in zip(packed.split(8), fp8.split(8), ref.split(8), scale.split(8)):
            vals = torch.stack((lut[(a & 15).long()], lut[(a >> 4).long()]), -1).flatten(-2)
            q.copy_(vals)
            out.view(*s.shape, 32).copy_(vals.view(*s.shape, 32) * torch.exp2(s.double() - 127)[..., None])
        return fp8, ref

    fp13, ref13 = decode(w13, sw13)
    fp2, ref2 = decode(w2, sw2)
    baseline = fso.moe.prepare_experts(fp13, fp2, format="mxfp8", sw13=sw13, sw2=sw2)
    return ex, baseline, ref13, ref2


def _rceil(x):
    blocks = x.float().view(-1, 32)
    exponent = torch.ceil(torch.log2(blocks.abs().amax(1, keepdim=True) / 448)).clamp(-127, 127)
    scale = torch.exp2(exponent)
    return ((blocks / scale).to(torch.float8_e4m3fn).double() * scale).view(x.shape)


def _reference(x, ids, weights, w13, w2):
    """FP64 dot products with FC1 held in FP32 through SiLU and the up multiply."""
    qx = _rceil(x)
    fc2 = torch.zeros((ids.numel(), H), dtype=torch.float64, device=x.device)
    valid = ((ids >= 0) & (ids < E)).flatten()
    experts, order = ids.flatten()[valid].sort()
    positions = valid.nonzero().flatten()[order]
    for e, slots in enumerate(positions.split(experts.bincount(minlength=E).tolist())):
        if slots.numel():
            gate, up = (qx[slots // TOPK] @ w13[e].T).float().chunk(2, -1)
            mid = _rceil(torch.nn.functional.silu(gate) * up)
            fc2[slots] = (mid @ w2[e].T).bfloat16().double()
    return (fc2.view(*ids.shape, H) * weights.double().unsqueeze(-1)).sum(1)


def _accuracy(y, ref):
    def ordered(t):
        bits = t.bfloat16().view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    ulp = (ordered(y) - ordered(ref)).abs()
    return ((y.double() - ref).norm() / ref.norm()).item(), (ulp <= 1).double().mean().item()


@pytest.mark.parametrize("m", [1, 8, 32, 64, 128, 256, 1024, 4096])
def test_mxfp4_routed_replay(checkpoint, m):
    ex, baseline, w13, w2 = checkpoint
    gen = torch.Generator(device="cuda").manual_seed(1517 + m)
    runs = []
    for _ in range(2):
        x = torch.randn((m, H), dtype=torch.bfloat16, device="cuda", generator=gen) * .25
        ids = torch.randn((m, E), device="cuda", generator=gen).topk(TOPK).indices.int()
        weights = torch.randn((m, TOPK), device="cuda", generator=gen).softmax(-1)
        if m > 1:
            ids[-1] = -1
            ids[m // 2, :2] = E
        expected = fso.moe.layer(x, ex, ids, weights)
        assert torch.isfinite(expected).all() and torch.equal(expected, fso.moe.layer(x, ex, ids, weights))
        if m > 1:
            assert not expected[-1].count_nonzero().item()
        target = _reference(x, ids, weights, w13, w2)
        fp8 = fso.moe.layer(x, baseline, ids, weights)
        active = ((ids >= 0) & (ids < E)).any(1)
        err4, ulp4 = _accuracy(expected[active], target[active])
        err8, ulp8 = _accuracy(fp8[active], target[active])
        print(f"M={m} rel4={err4:.6f} rel8={err8:.6f} ulp4={ulp4:.6f} ulp8={ulp8:.6f}")
        assert err4 <= min(.0025, err8 + 1e-4) and ulp4 >= max(.88, ulp8 - .005)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = fso.moe.layer(x, ex, ids, weights)
        with torch.cuda.stream(stream):
            failures = torch.zeros((), dtype=torch.int32, device="cuda")
        runs.append((stream, graph, y, expected, failures, x, ids, weights))

    assert not torch.equal(runs[0][6], runs[1][6])
    for _ in range(1000):
        for stream, graph, y, expected, failures, *_inputs in runs:
            with torch.cuda.stream(stream):
                y.fill_(float("nan"))
                graph.replay()
                failures.add_((y != expected).any())
    for stream, graph, y, expected, failures, *_inputs in runs:
        torch.cuda.current_stream().wait_stream(stream)
        assert failures.item() == 0
