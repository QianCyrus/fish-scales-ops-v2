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
    """Issue griddepcontrol.wait with memory clobber so global loads cannot hoist above it."""
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pdl_launch_dependents_fence(*, loc=None, ip=None):
    """Issue griddepcontrol.launch_dependents with memory clobber."""
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sync_warp(*, loc=None, ip=None):
    """bar.warp.sync 0xffffffff; — force full 32-lane warp reconvergence."""
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "~{memory}",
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
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def pdl_prologue(pdl: cutlass.Int32, tidx: cutlass.Int32, release_at_start: cutlass.Int32):
    """Standard PDL prologue: ALWAYS wait for parent when launched with use_pdl=True,
    and optionally release dependent grid from thread 0 when pdl != 0.

    Unconditional griddepcontrol.wait guarantees memory safety even when pdl=0
    in mixed per-family PDL configs or after external PDL-enabled kernels.
    """
    pdl_wait_fence()
    if pdl != cutlass.Int32(0):
        if release_at_start != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                pdl_launch_dependents_fence()


@cute.jit
def pdl_prologue_gated(pdl: cutlass.Int32, tidx: cutlass.Int32, release_at_start: cutlass.Int32):
    """Runtime-gated PDL prologue for kernels whose host .launch branches use_pdl on pdl != 0.

    When pdl == 0, the host launches with use_pdl=False (full CUDA stream boundary),
    so neither griddepcontrol.wait nor griddepcontrol.launch_dependents is issued.
    """
    if pdl != cutlass.Int32(0):
        pdl_wait_fence()
        if release_at_start != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                pdl_launch_dependents_fence()
