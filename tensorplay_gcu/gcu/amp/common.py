"""Mixed-precision availability of the GCU device."""

from __future__ import annotations

from ... import runtime

__all__ = ["amp_definitely_not_available"]


def amp_definitely_not_available() -> bool:
    """Whether automatic mixed precision cannot run on this device."""
    return not runtime.is_available()
