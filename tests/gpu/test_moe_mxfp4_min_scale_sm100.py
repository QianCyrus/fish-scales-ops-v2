"""SM100 MXFP4 SwiGLU must preserve nonzero values at the minimum UE8M0 scale."""

import pytest
import torch

import fish_scales_ops as fso
import fish_scales_ops._core.config as cfg


@pytest.mark.sm100
@pytest.mark.parametrize("route", [
    "fused_slot", "slot", "128,128", "128,192", "128,256", "compact_unfused", "masked_unfused",
])
def test_mxfp4_min_scale_swiglu(monkeypatch, route):
    separate = route.endswith("_unfused")
    monkeypatch.setenv("FSO_MOE_COMPACT", "0" if route == "masked_unfused" else "1")
    monkeypatch.setenv("FSO_FC1_FUSED", "0" if separate else "1")
    monkeypatch.setenv("FSO_MOE_SLOT_FUSED", "1" if route == "fused_slot" else "0")
    monkeypatch.setenv("FSO_GROUPED_SLOT", "force" if route.endswith("slot") else "off")
    if route.endswith("slot") or separate:
        monkeypatch.delenv("FSO_FORCE_TILE", raising=False)
    else:
        monkeypatch.setenv("FSO_FORCE_TILE", route)
    monkeypatch.setattr(cfg, "_CFG", None)

    # Give each nonzero intermediate channel a separate 32-element scale group.
    # For tiny gate = up = 2**(b1-127), FP32 SwiGLU rounds to 2**(2*b1-255).
    # Each output reads a single group with FC2 scale 2**(b2-127) and weight 1/2.
    # The ordinary-scale control (127,127) includes E4M3 rounding of SiLU(1).
    cases = [
        (67, 247, 0.25), (68, 247, 1.0), (69, 247, 4.0), (70, 247, 16.0), (71, 247, 64.0),
        (67, 127, 2.0**-122), (68, 127, 2.0**-120), (69, 127, 2.0**-118),
        (80, 221, 0.25), (127, 127, 0.375), (129, 0, 2.0**-124),
    ]
    m, h, inter = 33, 384, 384  # full 32-row chunk and a one-row tail
    w13 = torch.zeros((1, 2 * inter, h // 2), device="cuda", dtype=torch.uint8)
    w2 = torch.zeros((1, h, inter // 2), device="cuda", dtype=torch.uint8)
    sw13 = torch.full((1, 2 * inter, h // 32), 127, device="cuda", dtype=torch.uint8)
    sw2 = torch.full((1, h, inter // 32), 127, device="cuda", dtype=torch.uint8)
    x = torch.zeros((m, h), device="cuda", dtype=torch.bfloat16)
    expected = torch.zeros_like(x)
    x[:, 0] = 1.0
    for j, (b1, b2, value) in enumerate(cases + [(68, 247, 0.0)]):
        col = 32 * j
        w13[0, col, 0] = w13[0, inter + col, 0] = 0x02  # E2M1 (+1, 0)
        sw13[0, col, 0] = sw13[0, inter + col, 0] = b1
        w2[0, j, col // 2] = 0x02
        sw2[0, j, j] = b2
        expected[:, j] = value

    # Last group: up = (1.5 + 0.5*x[1]) * 2**-59. Peaks are 416, 448, 480
    # times 2**-127, on opposite sides of the inclusive byte-zero threshold.
    last = len(cases)
    w13[0, inter + 32 * last, 0] = 0x13
    for i, x1 in enumerate((0.25, 0.5, 0.75)):
        x[i::3, 1] = x1
        expected[i::3, last] = 1.5 + 0.5 * x1

    experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
    ids = torch.zeros((m, 1), dtype=torch.int32, device="cuda")
    weights = torch.full((m, 1), 0.5, dtype=torch.float32, device="cuda")
    result = fso.moe.layer(x, experts, ids, weights)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = fso.moe.layer(x, experts, ids, weights)
    for data, target in ((torch.zeros_like(x), torch.zeros_like(x)), (x.flip(0), expected.flip(0))):
        x.copy_(data)
        graph.replay()
        torch.testing.assert_close(replay, target, atol=0, rtol=0)
