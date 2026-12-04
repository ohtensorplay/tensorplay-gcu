"""Autocast policy for device operations."""

from __future__ import annotations

import contextlib

import tensorplay as tp

__all__ = ["autocast", "is_autocast_available", "set_autocast_dtype"]


def is_autocast_available() -> bool:
    return True


def set_autocast_dtype(dtype) -> None:
    """Select the low-precision dtype used by autocast on this device."""
    from ... import _library

    code = {tp.float16: 0, tp.bfloat16: 1}.get(dtype, 0)
    _library().tp_gcu_set_autocast_dtype(code)


@contextlib.contextmanager
def autocast(enabled: bool = True, dtype=None, cache_enabled: bool = True):
    """Run a block with the device's low-precision policy enabled."""
    from ... import _library

    if dtype is not None:
        set_autocast_dtype(dtype)
    previous = _library().tp_gcu_autocast_enabled()
    _library().tp_gcu_set_autocast_enabled(int(bool(enabled)))
    try:
        with tp.autocast("gcu", enabled=enabled, dtype=dtype):
            yield
    finally:
        _library().tp_gcu_set_autocast_enabled(previous)
