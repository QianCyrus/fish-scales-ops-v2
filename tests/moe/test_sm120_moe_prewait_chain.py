"""SM120 MoE layer, D2' (T5, REVERT_NOTES.md): inside fso's own MoE layer chains the grouped GEMMs read the routing
outputs masked_m / blk0 before griddepcontrol.wait (kernel pdl == 2). That is only correct because

  * the routing kernel that writes masked_m / blk0 is never a grouped GEMM's direct predecessor, and
  * the kernel launched right after the routing kernel is the gather quantizer (or a torch kernel launched without
    the PDL attribute), which waits for the routing kernel before it releases anything (SASS check in REVERT_NOTES),
    and every kernel between the routing kernel and a grouped GEMM is one of the kernels that SASS check covers.

This test checks, on the layer paths the official MoE tables run (compact and masked-slab layouts; uniform, expert
parallel and padded routing; with a shared expert after the layer; the fused-combine scatter variant):
  1. launch order (torch.profiler, GPU kernel start times) obeys the two rules above;
  2. every grouped launch inside the layer gets pdl 2 with PDL on (0 with it off); a raw grouped entry gets pdl 1;
  3. the layer output is bit-exact against the same layer with the D2' scope disabled, eager and CUDA-graph replay.
"""
from __future__ import annotations

import pytest
import torch

import fish_scales_ops as fso
import fish_scales_ops._core.config as fso_cfg
import fish_scales_ops.moe as fso_moe
from fish_scales_ops._ops.moe import base as moe_base
from fish_scales_ops._ops.moe import sm120 as moe_sm120

E, H, INTER, TOPK = 64, 2048, 768, 8
# routing kernels: moe_build_routing_sm120 / _multi (masked slab), moe_routing_compact_{cta,cta256,small,cluster} (compact)
ROUTING = ("moe_build_routing", "moe_routing_compact")
GATHER = "quantize_1x32_grouped_gather"
CHECKED_FSO = ("quantize_1x32_grouped_gather", "silu_chunk_mul_quantize_1x32_grouped", "moe_grouped_")


class _GroupedPdlSpy:
    def __init__(self, real):
        self.real = real
        self.calls: list[tuple[str, int]] = []

    def __call__(self, name, arch):
        k = self.real(name, arch)
        if not name.startswith("moe_grouped_"):
            return k

        def launch(*args):
            self.calls.append((name, int(args[-1])))
            return k(*args)

        return launch


def _kernel_order(fn) -> list[str]:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and e.time_range.elapsed_us() >= 0
          and not e.name.startswith(("Memcpy", "Memset"))]
    ev.sort(key=lambda e: e.time_range.start)
    return [e.name for e in ev]


def _check_order(names: list[str], tag: str) -> int:
    n_grouped = 0
    last_r = None
    for i, nm in enumerate(names):
        if any(r in nm for r in ROUTING):
            last_r = i
            assert i + 1 < len(names), f"{tag}: routing kernel is the last kernel: {names}"
            nxt = names[i + 1]
            assert GATHER in nxt or not nxt.startswith("kernel_cutlass"), \
                f"{tag}: kernel right after the routing kernel is {nxt!r} (must be the gather quantizer or a torch kernel)"
        if "moe_grouped_" in nm:
            n_grouped += 1
            assert last_r is not None, f"{tag}: grouped GEMM before any routing kernel: {names}"
            between = names[last_r + 1:i]
            assert between, f"{tag}: routing kernel is the direct predecessor of {nm!r}"
            for b in between:
                assert (not b.startswith("kernel_cutlass")) or any(c in b for c in CHECKED_FSO), \
                    f"{tag}: unexpected fso kernel {b!r} between routing and {nm!r}"
    return n_grouped


def _routing(kind: str, m: int, g: torch.Generator, dev):
    logits = torch.randn((m, E * 2 if kind == "ep" else E), generator=g).to(dev)
    w, ids = torch.topk(torch.softmax(logits, -1), TOPK, dim=-1)
    ids = ids.to(torch.int32)
    if kind == "ep":  # this rank holds global experts [0, E): the others become -1
        ids = torch.where(ids < E, ids, torch.full_like(ids, -1))
    if kind == "padded":  # bucket of m rows, only the first row live
        ids[1:] = -1
    return ids.contiguous(), w.to(torch.float32).contiguous()


@pytest.fixture(scope="module")
def experts():
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(2026)
    w13 = (torch.randn((E, 2 * INTER, H), generator=g) / H ** 0.5).to(torch.bfloat16).to(dev)
    w2 = (torch.randn((E, H, INTER), generator=g) / INTER ** 0.5).to(torch.bfloat16).to(dev)
    ex = fso.moe.prepare_experts(w13, w2, format="mxfp8")
    gs = torch.Generator(device="cpu").manual_seed(7)
    ws13 = (torch.randn((1024, H), generator=gs) / H ** 0.5).to(torch.bfloat16).to(dev)
    ws2 = (torch.randn((H, 512), generator=gs) / 512 ** 0.5).to(torch.bfloat16).to(dev)
    shared = (fso.compat.quantize_1x32_fp8(ws13), fso.compat.quantize_1x32_fp8(ws2))
    return ex, shared


CASES = [
    # (layout, routing, M, shared expert, fused combine)
    ("compact", "uniform", 1, False, False), ("compact", "uniform", 4, False, False),
    ("compact", "uniform", 16, False, False), ("compact", "uniform", 128, False, False),
    ("compact", "ep", 4, False, False), ("compact", "padded", 32, False, False),
    ("compact", "uniform", 2, True, False), ("compact", "uniform", 128, False, True),
    ("masked", "uniform", 1, False, False), ("masked", "uniform", 16, False, False),
    ("masked", "ep", 4, False, False), ("masked", "uniform", 128, False, True),
]


@pytest.mark.sm120
@pytest.mark.parametrize("layout,routing,m,with_shared,fused", CASES)
def test_sm120_moe_layer_prewait_chain(monkeypatch, experts, layout, routing, m, with_shared, fused) -> None:
    dev = torch.device("cuda:0")
    ex, ((w13s, s13s), (w2s, s2s)) = experts
    monkeypatch.setenv("FSO_MOE_COMPACT", "1" if layout == "compact" else "0")
    monkeypatch.setattr(fso_cfg, "_CFG", None)
    monkeypatch.setattr(fso_moe, "_fused_combine_env", bool(fused))
    pdl_on = fso_cfg.get_config().pdl_enabled
    g = torch.Generator(device="cpu").manual_seed(m * 31 + len(routing))
    x = (torch.randn((m, H), generator=g) * 0.5).to(torch.bfloat16).to(dev)
    ids, w = _routing(routing, m, g, dev)

    def layer():
        y = fso.moe.layer(x, ex, ids, w)
        if with_shared:
            xq, sx = fso.compat.quantize_1x32_fp8(x)
            gu = fso.compat.linear_mxfp8(xq, w13s, sx, s13s)
            hq, sh = fso.compat.silu_chunk_mul_quantize_1x32_fp8(gu)
            y = y + fso.compat.linear_mxfp8(hq, w2s, sh, s2s)
        return y

    tag = f"{layout}/{routing}/M={m}/shared={with_shared}/fused={fused}"
    spy = _GroupedPdlSpy(moe_base.get_kernel)
    monkeypatch.setattr(moe_base, "get_kernel", spy)

    # 1. launch order
    layer()
    torch.cuda.synchronize()
    names = _kernel_order(layer)
    n_grouped = _check_order(names, tag)
    assert n_grouped >= 1, f"{tag}: no grouped GEMM launched: {names}"

    # 2. pdl of every grouped launch inside the layer, eager and graph capture
    spy.calls.clear()
    y = layer()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        layer()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=s):
        gy = layer()
    want = 2 if pdl_on else 0
    assert spy.calls and {p for _, p in spy.calls} == {want}, f"{tag}: grouped pdl {spy.calls} != {want}"
    replays = []
    for _ in range(3):
        gy.zero_()
        gr.replay()
        torch.cuda.synchronize()
        replays.append(gy.clone())

    # 3. bit-exact against the layer with the D2' scope disabled (pdl 1 everywhere)
    monkeypatch.setattr(moe_sm120, "routing_prewait_active", lambda: False)
    spy.calls.clear()
    y_ref = layer()
    torch.cuda.synchronize()
    assert {p for _, p in spy.calls} == {1 if pdl_on else 0}, f"{tag}: scope-off grouped pdl {spy.calls}"
    assert torch.equal(y.view(torch.uint16), y_ref.view(torch.uint16)), f"{tag}: D2' output != pdl-1 output"
    for i, r in enumerate(replays):
        assert torch.equal(r.view(torch.uint16), y_ref.view(torch.uint16)), f"{tag}: graph replay {i} != pdl-1 output"


@pytest.mark.sm120
def test_sm120_raw_grouped_entry_keeps_pdl1(monkeypatch, experts) -> None:
    """A raw grouped entry (routing and grouped GEMM called directly) never opens the D2' scope."""
    dev = torch.device("cuda:0")
    monkeypatch.setattr(fso_cfg, "_CFG", None)
    pdl_on = fso_cfg.get_config().pdl_enabled
    m = 4
    g = torch.Generator(device="cpu").manual_seed(11)
    x = (torch.randn((m, H), generator=g) * 0.5).to(torch.bfloat16).to(dev)
    ids, w = _routing("uniform", m, g, dev)
    w13 = (torch.randn((E, 2 * INTER, H), generator=g) / H ** 0.5).to(torch.bfloat16).to(dev)
    w13q, s13 = fso.compat.quantize_moe_weights_1x32_fp8(w13)
    m_cap = (m + 3) // 4 * 4
    masked_m, row_map, slot_of_flat, *_ = fso.compat.moe_build_routing(ids, E, m_cap)
    hq, sh = fso.compat.quantize_1x32_grouped_gather_fp8(x, slot_of_flat, TOPK, E, m_cap)
    spy = _GroupedPdlSpy(moe_base.get_kernel)
    monkeypatch.setattr(moe_base, "get_kernel", spy)
    fso.compat.linear_mxfp8_grouped_masked(hq, w13q, sh, s13, masked_m, max(1, (m * TOPK + E - 1) // E))
    torch.cuda.synchronize()
    assert spy.calls and {p for _, p in spy.calls} == {1 if pdl_on else 0}, f"raw grouped pdl {spy.calls}"
