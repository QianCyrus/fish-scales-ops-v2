"""Binary-distribution setuptools hook for fish-scales-ops.

fish-scales-ops ships architecture-specific AOT shared libraries (`_lib/libfso_kernels_*.so`,
`_lib/libcute_dsl_runtime.so`) using a pure-C / TVM-FFI ABI with zero CPython C-API
dependency. Marking the distribution non-pure ensures wheels emit a proper OS/architecture
platform tag (e.g. `py3-none-linux_x86_64`) rather than `py3-none-any`.
"""
from __future__ import annotations

from setuptools import Distribution, setup

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - setuptools < 70.1 fallback
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class _BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class _FsoBdistWheel(_bdist_wheel):
    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        _, _, plat = super().get_tag()
        return ("py3", "none", plat)


setup(
    distclass=_BinaryDistribution,
    cmdclass={"bdist_wheel": _FsoBdistWheel},
)
