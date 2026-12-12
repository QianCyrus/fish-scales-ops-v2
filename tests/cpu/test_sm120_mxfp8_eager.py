"""SM120 host binding, storage-order and scalar-only launch plan regressions."""
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from build import aot_build, manifest
from fish_scales_ops._core.device_ctx import DeviceContext
from fish_scales_ops._ops.dense import sm120
from fish_scales_ops._ops.dense.base import raw_flat_i32

pytestmark = pytest.mark.cpu


def test_packed_matrix_same_storage_order_and_rejections():
    storage = torch.arange(1024, dtype=torch.int32)
    for rows, cols in ((1, 1), (1, 4), (4, 1), (4, 3)):
        for i in range(8):
            for j in range(8):
                t = storage.as_strided((rows, cols), (i, j), 4)
                if t.is_contiguous() or t.t().is_contiguous():
                    view = sm120._packed_scale_matrix(t, rows, cols, "sx", allow_copy=False)
                    assert view is t and view.storage_offset() == 4
                    assert torch.equal(raw_flat_i32(view), storage[4:4 + rows * cols])
                else:
                    with pytest.raises(ValueError, match="block-scale buffer"):
                        sm120._packed_scale_matrix(t, rows, cols, "sx", allow_copy=False)
    for dims in ((12,), (1, 3, 4)):
        t = storage[4:16].view(dims)
        v = sm120._packed_scale_matrix(t, 4, 3, "sw", allow_copy=False)
        assert v.dim() == 2 and v.data_ptr() == t.data_ptr() and torch.equal(v.flatten(), t.flatten())
    for t in (storage[:11], storage[:8].view(2, 4).t(), storage[:24:2]):
        with pytest.raises(ValueError):
            sm120._packed_scale_matrix(t, 4, 3, "sw", allow_copy=False)


@pytest.mark.parametrize("name", ["sx_int32", "sw_int32"])
@pytest.mark.parametrize("packing", ["canonical", "matrix", "transpose", "flat", "padded", "copy"])
def test_packed_scale_storage_checked_before_launch(monkeypatch, name, packing):
    # Physical storage always stays valid. Only the reported capacity is mocked.
    m, n, k = 48, 128, 2560
    kb = k // 128
    rows = m if name == "sx_int32" else n
    size = rows * kb
    buf = torch.arange(4 + 2 * size, dtype=torch.int32)
    flat = buf[4:4 + size]
    t = {
        "canonical": flat.view(kb, rows).t(),
        "matrix": flat.view(2, -1),
        "transpose": flat.view(-1, 2).t(),
        "flat": flat,
        "padded": buf[4:4 + size + 4].view(1, -1),
        "copy": buf[4::2].view(kb, rows).t(),
    }[packing]
    allow_copy = packing == "copy"
    actual = sm120._packed_scale_matrix(t, rows, kb, name, allow_copy=allow_copy)
    expected = t.t().contiguous().view(-1) if allow_copy else raw_flat_i32(t)
    assert torch.equal(raw_flat_i32(actual), expected)
    if not allow_copy:
        assert actual.data_ptr() == t.data_ptr() and actual.storage_offset() == 4

    span = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    needed = (t.storage_offset() + span) * t.element_size()
    monkeypatch.setattr(t, "untyped_storage", lambda: SimpleNamespace(nbytes=lambda: needed - 1))
    backend = sm120.DenseSM120(DeviceContext(0, 12, 0, 170, 101376, "RTX 5090"))
    monkeypatch.setattr(backend, "plan", lambda *a, **kw: pytest.fail("invalid scale reached launch planning"))
    x = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    w = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    sx = t if name == "sx_int32" else torch.empty((kb, m), dtype=torch.int32).t()
    sw = t if name == "sw_int32" else torch.empty((kb, n), dtype=torch.int32).t()
    with pytest.raises(ValueError, match=f"{name} view exceeds its backing storage"):
        backend.linear_mxfp8_raw(x, w, sx, sw, None, None, 0, 0, 0, m, n, k, _strict_scales=not allow_copy)


def test_tvm_adapter_scope_and_fingerprint():
    adapted = [s for s in manifest.SM120_KERNELS if s.tvm_ffi_adapter is not None]
    assert len(adapted) == 17
    for s in adapted:
        assert s.name.startswith(("dense_mxfp8_bf16_", "dense_smallm_prequant_"))
        native = dataclasses.replace(s, tvm_ffi_adapter=None)
        assert native.make_fake_args is s.make_fake_args
        assert aot_build._spec_manifest_fingerprint(s) != aot_build._spec_manifest_fingerprint(native)


@pytest.mark.parametrize("m,n,k", [(1, 2048, 4096), (16, 2048, 2048), (48, 12416, 2560),
                                   (64, 2560, 4096), (1024, 18432, 2560), (1024, 2560, 9216)])
def test_single_plan_feeds_launch(monkeypatch, m, n, k):
    backend = sm120.DenseSM120(DeviceContext(0, 12, 0, 170, 101376, "RTX 5090"))
    launches = []
    plans = []
    orig = backend.plan

    def plan(*args, **kwargs):
        result = orig(*args, **kwargs)
        plans.append(result)
        return result

    monkeypatch.setattr(backend, "plan", plan)
    monkeypatch.setattr(sm120, "get_kernel", lambda name, arch: lambda *a: launches.append((name, a)))
    for attr, dtype in (("dummy_u16", torch.uint16), ("dummy_i32", torch.int32), ("dummy_f32", torch.float32)):
        monkeypatch.setattr(sm120, attr, lambda dev, dt=dtype: torch.empty(1, dtype=dt))
    monkeypatch.setattr(sm120, "streamk_flags_i32", lambda dev, size: torch.empty(size, dtype=torch.int32))
    monkeypatch.setattr(sm120, "alloc_workspace", lambda size, dev: torch.empty(size, dtype=torch.uint8))
    x = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    w = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    sx = torch.empty((k // 128, (m + 3) & ~3), dtype=torch.int32).t()
    sw = torch.empty((k // 128, n), dtype=torch.int32).t()
    for disabled in ("0", "1"):
        monkeypatch.setenv("FSO_DISABLE_PDL", disabled)
        launches.clear()
        plans.clear()
        y = backend.linear_mxfp8_raw(x, w, sx, sw, None, None, 0, 0, 0, m, n, k, _strict_scales=True)
        assert len(plans) == 1
        lp = plans[0]
        assert lp == sm120.plan_sm120_dense(m, n, k, ctx=backend.ctx)
        name, args = launches[0]
        assert name == lp.kernel_id and args[-1] == int(lp.pdl)
        if lp.split_k > 1:
            assert launches[1][0] == lp.get_extra("reduce_kernel")
            assert args[-4:-1] == (lp.split_k, lp.get_extra("swizzle_log2"), lp.grid[0])
        else:
            expected = (x, sx, w, sw) if lp.op_family == "sm120.smallm" else (x, w, sx, sw)
            assert all(a is b for a, b in zip(args, expected)) and args[6] is y
            assert args[-2] == lp.grid[0] or args[-3:-1] == lp.grid[:2]
            if lp.get_extra("sk_tiles") is not None:
                assert args[-8:-2] == tuple(lp.get_extra(v) for v in
                                            ("dp_tiles", "sk_tiles", "sk_p0", "sk_p1", "sk_p2", "sk_p3"))
