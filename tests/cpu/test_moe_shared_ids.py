"""SM100 shared MoE route ID conversion without a device or AOT library."""

import pytest
import torch

from fish_scales_ops._ops.moe.shared import _contiguous_routed_ids

pytestmark = pytest.mark.cpu


def test_narrow_routed_ids_before_int32_conversion():
    e = 1023
    limits = torch.iinfo(torch.int64)
    ids = torch.tensor([[limits.min, -(2**32) + 2, -1, 0, 1, 1, e - 1, e, e + 1, 2**32 + 2, limits.max]])
    expected = torch.tensor([[-1, -1, -1, 0, 1, 1, e - 1, e, e, e, e]], dtype=torch.int32)
    for source in (ids, ids.repeat_interleave(2, dim=1)[:, ::2], expected[:, ::2]):
        actual = _contiguous_routed_ids(source, e)
        assert actual.is_contiguous() and actual.dtype == torch.int32
        assert torch.equal(actual, expected if source.dtype == torch.int64 else source)
    assert _contiguous_routed_ids(expected, e) is expected
