"""Bounded regression for fused FC1/FC2 progress on a small CUDA green stream."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.mark.sm100
@pytest.mark.parametrize("disable_pdl", ["0", "1"])
def test_cudagraph_fused_moe_green_stream(disable_pdl):
    # The parent must not acquire an exclusive GPU context. A stalled grid in the
    # child is a test failure, not a reason to block the rest of the suite.
    if not getattr(getattr(torch.cuda, "green_contexts", None), "SUPPORTED", False):
        pytest.skip("PyTorch does not expose CUDA green contexts")
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, FSO_DISABLE_PDL=disable_pdl, FSO_MOE_SLOT_FUSED="1",
               FSO_FC1_FUSED="1", FSO_MOE_COMPACT="1", FSO_GROUPED_SLOT="force")
    env["PYTHONPATH"] = os.pathsep.join([str(root / "python"), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, "-u", __file__], env=env, check=True, timeout=60)


def _run_case(stream, fmt, experts, m):
    import fish_scales_ops as fso
    from fish_scales_ops.gemm.mxfp8 import _mxfp8_layer_plan

    h, inter, topk = 2048, 512, 8
    fp4 = fmt == "mxfp4"
    plan = _mxfp8_layer_plan(m, topk, experts, 2 * inter, h, inter, True, False, 10, fp4)
    assert plan.fused_slot and plan.want_tiles == (m > 8)

    def weight(n, k):
        width = k // 2 if fp4 else k
        w = torch.randint(256, (experts, n, width), device="cuda", dtype=torch.uint8)
        if not fp4:
            w = w.bitwise_and_(0xBF).view(torch.float8_e4m3fn)  # Finite signed E4M3 values.
        s = torch.randint(120, 125, (experts, n, k // 32), device="cuda", dtype=torch.uint8)
        return w, s

    w13, sw13 = weight(2 * inter, h)
    w2, sw2 = weight(h, inter)
    ex = fso.moe.prepare_experts(w13, w2, format=fmt, sw13=sw13, sw2=sw2)
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    live = torch.arange(m * topk, device="cuda", dtype=torch.int32).view(m, topk) % experts
    if m == 8:
        live[5:] = -1
    ids = live.clone()
    weights = torch.randn(m, topk, device="cuda").softmax(-1)
    ref = fso.moe.layer(x, ex, ids, weights)
    assert torch.isfinite(ref).all() and ref.count_nonzero()
    if m == 8:
        assert not ref[5:].count_nonzero()

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert torch.equal(fso.moe.layer(x, ex, ids, weights), ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = fso.moe.layer(x, ex, ids, weights)
        for _ in range(4):
            # Empty and live replays exercise both the counter reset and fresh FC1 work.
            ids.fill_(-1)
            out.fill_(float("nan"))
            graph.replay()
            assert not out.count_nonzero()
            ids.copy_(live)
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out, ref)
    stream.synchronize()


if __name__ == "__main__":
    torch.manual_seed(1534)
    ctx = torch.cuda.GreenContext.create(num_sms=32)
    green = ctx.Stream()
    assert green.cuda_stream != torch.cuda.current_stream().cuda_stream
    for precision in ("mxfp4", "mxfp8"):
        # E16/M8 used to stall. E128/M64 has 3072 tiles and uses paired draws.
        for e, rows in ((16, 1), (16, 8), (16, 32), (128, 64)):
            print(f"{precision} E={e} M={rows} on 32 SMs")
            _run_case(green, precision, e, rows)
