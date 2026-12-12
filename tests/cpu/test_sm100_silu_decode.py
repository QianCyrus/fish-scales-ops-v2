"""Compact SM100 SiLU and packed act scales. Exercise live and fallback geometries."""
import json
from pathlib import Path

import pytest

from fish_scales_ops._ops.quant.sm100 import _silu_1x32_wide_plan
from spec.tuning_schema import validate_tuning

pytestmark = pytest.mark.cpu


def test_sm100_silu_1x32_grid():
    for m in range(1, 258):
        for blocks in (1, 17, 72, 76):
            for ue in (True, False):
                for cap in (0, 16, 24, 32, 33, 256):
                    name, grid = _silu_1x32_wide_plan(m, blocks, ue, cap)
                    if ue and m <= cap <= 32:
                        assert name == "silu_chunk_mul_quantize_1x32_decode_sm100"
                        assert grid is None
                    else:
                        assert name == "silu_chunk_mul_quantize_1x32_wide_sm100"
                        assert grid == ((m + 127) // 128) * 4 * blocks


@pytest.mark.parametrize("rows", [-1, 0, 16, 24, 32, 33, 64, True, 1.5])
def test_sm100_silu_1x32_limit(rows):
    table = json.loads((Path(__file__).resolve().parents[2] / "tuned/sm100.json").read_text())
    table["host_family_select"]["silu_1x32_decode_max_m"] = rows
    errors = validate_tuning(table)
    assert bool(errors) == (type(rows) is not int or not 0 <= rows <= 32)


@pytest.mark.parametrize("limit", [None, 0, True, -1, 33, 1 << 40, "24", 24.0])
def test_invalid_or_legacy_silu_tuning_falls_back(monkeypatch, limit):
    from fish_scales_ops._core.device_ctx import DeviceContext
    from fish_scales_ops._ops.quant import sm100

    host = {} if limit is None else {"silu_1x32_decode_max_m": limit}
    monkeypatch.setattr(sm100, "get_tuning_table", lambda major: {"host_family_select": host})
    backend = sm100.QuantSM100(DeviceContext(0, 10, 3, 148, 232448, "Blackwell"))
    for rows in (1, 24, 32, 33):
        for blocks in (1, 72):
            assert _silu_1x32_wide_plan(rows, blocks, True, backend._silu_decode_max_m) == (
                "silu_chunk_mul_quantize_1x32_wide_sm100", 4 * blocks
            )
