"""Python-side conveniences installed once the device is named."""

from __future__ import annotations

import tensorplay as tp

__all__ = ["gcu", "is_gcu", "apply_overrides"]

_APPLIED = False


def gcu(value, *, non_blocking: bool = False):
    """Move ``value`` to the GCU device, leaving other devices untouched."""
    if isinstance(value, tp.Tensor):
        return value.to(tp.device("gcu"), non_blocking=non_blocking)
    if isinstance(value, tp.nn.Module):
        return value.to("gcu")
    return value


def is_gcu(value) -> bool:
    return isinstance(value, tp.Tensor) and value.device.type == "gcu"


def apply_overrides() -> None:
    """Generate ``Tensor.gcu()`` and ``Module.gcu()`` methods."""
    global _APPLIED
    if _APPLIED:
        return
    tp.utils.generate_methods_for_privateuse1_backend()
    _APPLIED = True
