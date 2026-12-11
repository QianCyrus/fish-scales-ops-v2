"""Scope marker for fso's own MoE layer chains (sm_120 / sm_121 grouped MXFP8 GEMMs).

Inside ``routing_prewait_ok()`` the sm_120 grouped-GEMM launchers pass ``pdl = 2`` instead of ``1``: the kernel then
reads the routing outputs ``masked_m`` / ``blk0`` (tile prefix scan) and prefetches the first tile of its expert
weights before ``griddepcontrol.wait``. That is only correct when the routing kernel that wrote ``masked_m`` /
``blk0`` has finished before the grouped GEMM can start, which fso's MoE layer chains guarantee by construction:

  moe_build_routing(_compact)  ->  quantize_1x32_grouped_gather(_out)  ->  grouped FC1  ->  [silu quant]  ->  grouped FC2

* the routing kernel is never the grouped GEMM's direct predecessor (FC1 follows the gather kernel, FC2 follows FC1 /
  the SiLU quantizer / a torch fill);
* the kernel right after the routing kernel (``quantize_1x32_grouped_gather``) waits for it on every path before it
  can let anything start (it never triggers early; its grid ends only after the wait), so every later launch in the
  chain starts after the routing kernel has completed; the other kernels in between trigger only after their own wait.

Raw grouped entry points (``linear_mxfp8_grouped_*`` called directly) never open this scope and keep ``pdl = 1``.
The invariant is checked by ``tests/moe/test_sm120_moe_prewait_chain.py`` (launch order + pdl + bit-exactness) and by
the SASS check in REVERT_NOTES.md; see REVERT_NOTES.md (D2').
"""
from __future__ import annotations

import contextlib
import contextvars

_ROUTING_PREWAIT = contextvars.ContextVar("fso_moe_routing_prewait", default=False)


@contextlib.contextmanager
def routing_prewait_ok():
    token = _ROUTING_PREWAIT.set(True)
    try:
        yield
    finally:
        _ROUTING_PREWAIT.reset(token)


def routing_prewait_active() -> bool:
    return _ROUTING_PREWAIT.get()
