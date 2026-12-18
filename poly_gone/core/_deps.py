"""Optional native wheel discovery for both Blender Extensions and local dev runs."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEV_SITE_DIR = _REPO_ROOT / f".dev_site_py{sys.version_info.major}{sys.version_info.minor}"


def import_optional(module_name: str) -> Any | None:
    """Import ``module_name``, checking the local dev wheel cache if not already on sys.path."""
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        if _DEV_SITE_DIR.is_dir():
            dev_str = str(_DEV_SITE_DIR)
            if dev_str not in sys.path:
                sys.path.insert(0, dev_str)
            try:
                return importlib.import_module(module_name)
            except (ImportError, OSError):
                return None
        return None
