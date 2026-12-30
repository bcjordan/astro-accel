"""Private build directories outside the package, removed on process exit."""

import os
import tempfile
from functools import cache
from pathlib import Path


@cache
def _directory():
    base = os.getenv("ASTRO_ACCEL_CACHE_DIR")
    if not base and (xdg := os.getenv("XDG_CACHE_HOME")):
        base = Path(xdg) / "astro_accel"
    if base:
        try:
            Path(base).mkdir(mode=0o700, parents=True, exist_ok=True)
            return tempfile.TemporaryDirectory(prefix="jit-", dir=base)
        except OSError:
            pass
    return tempfile.TemporaryDirectory(prefix="astro-accel-")


def workspace():
    return Path(_directory().name)
