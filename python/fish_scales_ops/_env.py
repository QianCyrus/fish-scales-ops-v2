"""Boolean ``FSO_*`` environment switches, parsed with the 0.3.0 rule.

Unset, empty, or starting with ``0`` -> ``False`` (or ``default`` when unset/empty);
any other value -> ``True``.
"""
from __future__ import annotations

import os


def env_flag(name: str, default: bool = False) -> bool:
    """Read the boolean switch ``name``."""
    value = os.environ.get(name)
    if not value:
        return default
    return value[0] != "0"
