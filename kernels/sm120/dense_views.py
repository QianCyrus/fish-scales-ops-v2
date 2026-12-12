"""CuTe host views for SM120 MXFP8 launches with BF16 output.

The Python entry passes physical matrices. Keep the existing device argument
types (including dynamic i64 lengths for the flat buffers) for native callers.
"""
import cutlass
import cutlass.cute as cute


@cute.jit
def _flat_layout(t: cute.Tensor):
    count = cutlass.Int64(t.shape[0]) * cutlass.Int64(t.shape[1])
    return cute.make_layout((count,), stride=(1,))


@cute.jit
def mxfp8_bf16_views(x: cute.Tensor, w: cute.Tensor, sx: cute.Tensor, sw: cute.Tensor, out: cute.Tensor):
    if cutlass.const_expr(cute.rank(out) == 1):
        return x, w, sx, sw, out  # native flat export
    # Reinterpret bytes without a dtype conversion. Scale storage is packed in
    # physical order, validated before the call (including transpose views).
    a = cute.make_tensor(cute.recast_ptr(x.iterator, dtype=cutlass.Uint8), x.layout)
    b = cute.make_tensor(cute.recast_ptr(w.iterator, dtype=cutlass.Uint8), w.layout)
    sa = cute.make_tensor(sx.iterator, _flat_layout(sx))
    sb = cute.make_tensor(sw.iterator, _flat_layout(sw))
    d = cute.make_tensor(cute.recast_ptr(out.iterator, dtype=cutlass.Uint16), _flat_layout(out))
    return a, b, sa, sb, d


@cute.jit
def smallm_prequant_views(x: cute.Tensor, w: cute.Tensor, sx: cute.Tensor, sw: cute.Tensor, out: cute.Tensor):
    if cutlass.const_expr(cute.rank(out) == 1):
        return x, w, sx, sw, out
    a, b, sa, sb, d = mxfp8_bf16_views(x, w, sx, sw, out)
    return cute.make_tensor(a.iterator, _flat_layout(a)), cute.make_tensor(b.iterator, _flat_layout(b)), sa, sb, d
