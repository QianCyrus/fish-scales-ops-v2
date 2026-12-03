"""Host-side unsigned 32-bit fast-divmod precomputation (Granlund-Montgomery).

Produces (mul_i32, shift_lo, shift_hi) exact for every unsigned 32-bit dividend
n in [0, 2**32 - 1] and every positive divisor d >= 1, eliminating 64-bit software
division subroutine calls inside CuTe-DSL device kernels.
"""
from __future__ import annotations


def fast_divmod_u32_params(d: int) -> tuple[int, int, int]:
    """Return (mul_i32, shift_lo, shift_hi) for exact u32 division by d >= 1."""
    if d <= 1:
        return 0, 0, 0
    s = (d - 1).bit_length()
    m = ((1 << (32 + s)) + d - 1) // d - (1 << 32)
    mul_i32 = m - (1 << 32) if m >= (1 << 31) else m
    return mul_i32, 1, s - 1
