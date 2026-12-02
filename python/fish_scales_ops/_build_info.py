"""Build metadata and import-time torch compatibility check."""
from __future__ import annotations

import json
import os
from typing import Optional

import torch

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "BUILD_INFO.json")


def read() -> Optional[dict]:
    try:
        with open(FILE, encoding="utf-8") as f:
            info = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise ImportError(f"fish_scales_ops: cannot read its build information {FILE}: {e}") from e
    if not isinstance(info, dict):
        raise ImportError(f"fish_scales_ops: {FILE} does not hold a JSON object")
    return info


def check_torch(info: Optional[dict]) -> None:
    built = info.get("torch") if info else None
    running = str(torch.__version__)
    if not built or running == built:
        return
    local = built.partition("+")[2]
    install = f"pip install 'torch=={built}'"
    if local.startswith("cu"):
        install += f" --index-url https://download.pytorch.org/whl/{local}"
    raise ImportError(
        f"fish_scales_ops {info.get('version', '?')} was built against torch {built}, but this process runs "
        f"torch {running}. Install the torch it was built against ({install}), or build a wheel against torch {running}."
    )
