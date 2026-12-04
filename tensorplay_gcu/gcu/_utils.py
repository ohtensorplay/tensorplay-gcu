"""Small helpers shared by the Python side of the backend."""

from __future__ import annotations

import os

import tensorplay as tp

__all__ = ["get_device_index", "is_gcu_tensor", "gcu_device", "force_available"]


def get_device_index(device=None, allow_none: bool = False) -> int | None:
    """Normalize an int, device string or device object to an index."""
    if device is None:
        return None if allow_none else current_device()
    if isinstance(device, int):
        return device
    parsed = tp.device(device)
    if parsed.index is None or parsed.index < 0:
        return None if allow_none else current_device()
    return parsed.index


def current_device() -> int:
    return tp._C._privateuse1_current_device()


def is_gcu_tensor(value) -> bool:
    return isinstance(value, tp.Tensor) and value.device.type == "gcu"


def gcu_device(index: int = 0) -> tp.device:
    return tp.device(f"gcu:{index}")


def force_available() -> bool:
    """Whether device availability is overridden for host-side testing."""
    return os.environ.get("TP_GCU_FORCE_AVAILABLE") == "1"
