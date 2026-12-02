"""Hardware synchronization and PDL primitives for CuTe-DSL kernels.

Centralizes:
- Programmatic Dependent Launch (PDL) wait/trigger with memory-barrier safety
  (guards against compiler hoisting loads across griddepcontrol.wait).
- Async proxy fence (Issue #11 / PR #14 lesson: never omit fence.proxy.async).
"""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm


@dsl_user_op
def pdl_wait_fence(*, loc=None, ip=None):
    """Issue griddepcontrol.wait with side-effects so global loads cannot hoist above it."""
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pdl_launch_dependents_fence(*, loc=None, ip=None):
    """Issue griddepcontrol.launch_dependents with side-effects."""
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_proxy_async_cta(*, loc=None, ip=None):
    """fence.proxy.async.shared::cta; — required before TMA reads/writes shared memory."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def pdl_prologue(pdl: cutlass.Int32, tidx: cutlass.Int32, release_at_start: cutlass.Int32):
    """Standard PDL prologue: wait for parent, optionally release dependent from thread 0."""
    if pdl != cutlass.Int32(0):
        pdl_wait_fence()
        if release_at_start != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                pdl_launch_dependents_fence()
