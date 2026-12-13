"""MXFP4 storage and public dispatch contracts, without CUDA or AOT libraries."""

from unittest.mock import patch

import pytest
import torch

import fish_scales_ops as fso
from fish_scales_ops.gemm import mxfp8

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("arch", [100, 103, 120, 121])
@pytest.mark.parametrize("n", [17, 128, 12352, 12416])
def test_mxfp4_checkpoint_layout_and_roundtrip(arch, n):
    k = 256
    packed = torch.arange(n * (k // 2), dtype=torch.int32).to(torch.uint8).view(n, k // 2)
    sf = torch.arange(n * (k // 32), dtype=torch.int32).remainder(255).to(torch.uint8).view(n, k // 32)
    with patch.object(mxfp8, "_require_grouped_arch", return_value=arch // 10):
        w = fso.dense._prepare_mxfp4_weight(packed, sf, arch, "test")
    assert fso.dense.supported("mxfp4", f"sm_{arch}")
    assert not fso.dense.supported("mxfp4", "sm_90")
    assert (w.kind, w.in_features, w.out_features) == ("mxfp4", k, n)
    assert torch.equal(w.weight[:n], packed)
    if n % 16 == 0:
        assert w.weight.data_ptr() == packed.data_ptr()
    else:
        assert not w.weight[n:].count_nonzero()
    if arch // 10 == 10:
        # [atom, K/128, inner row, outer row] -> [atom, outer row, inner row, K/128].
        words = w.scale.view(-1, k // 128, 32, 4).permute(0, 3, 2, 1).reshape(-1, k // 128)
    else:
        words = w.scale
    actual = words.contiguous().view(torch.uint8)
    assert torch.equal(actual[:n], sf)
    assert not actual[n:].count_nonzero()


def test_mxfp4_rejects_reserved_byte_before_packing():
    packed = torch.zeros((16, 64), dtype=torch.uint8)
    scale = torch.zeros((16, 8), dtype=torch.uint8)[:, ::2]
    scale[15, 3] = 255
    with pytest.raises(ValueError, match="255"):
        fso.dense._prepare_mxfp4_weight(packed, scale, 103, "test")


def test_mxfp4_rtn_nibbles_and_ties_to_even():
    # Use amax=6, so the UE8M0 byte is 127 and each threshold can be tested directly.
    row = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -6] * 4
    packed, scale = mxfp8._quantize_mxfp4_1x32(torch.tensor([row], dtype=torch.bfloat16))
    assert packed.tolist() == [[0x20, 0x42, 0x64, 0xF6] * 4]
    assert scale.tolist() == [[127]]
