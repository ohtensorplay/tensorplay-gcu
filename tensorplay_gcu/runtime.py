"""``tensorplay.gcu``: device management exposed by the backend module."""

from __future__ import annotations

import contextlib
import ctypes
from typing import NamedTuple

import tensorplay as tp

from . import _library, available

__all__ = [
    "can_device_access_peer", "current_device", "device", "device_count",
    "DeviceProperties", "empty_cache", "enable_peer_access",
    "get_device_capability", "get_device_name", "get_device_properties",
    "get_sip_count", "init", "is_available", "is_bf16_supported",
    "is_initialized", "max_memory_allocated", "max_memory_reserved",
    "mem_get_info", "memory_allocated", "memory_reserved", "memory_stats",
    "reset_peak_memory_stats", "set_device", "synchronize",
]

_initialized = False


def is_available() -> bool:
    return bool(_library().tp_gcu_is_available())


def is_initialized() -> bool:
    return _initialized


def init() -> None:
    """Initialize the device eagerly; normal use initializes it on demand."""
    global _initialized
    if not _initialized:
        current_device()
        _initialized = True


def is_bf16_supported() -> bool:
    return True


def device_count() -> int:
    return _library().tp_gcu_device_count()


def current_device() -> int:
    return _library().tp_gcu_current_device()


def _index(device=None) -> int:
    if device is None:
        return current_device()
    if isinstance(device, int):
        return device
    index = tp.device(device).index
    return current_device() if index is None or index < 0 else index


def set_device(device) -> None:
    _library().tp_gcu_set_device(_index(device))
    _initialized = True


@contextlib.contextmanager
def device(index):
    """Make ``index`` the current device for the duration of the block.

    Both the backend's current device and the framework's default device are
    switched, so factories called without an explicit device land on
    ``index`` as well.
    """
    previous = current_device()
    target = _index(index)
    set_device(target)
    try:
        with tp.device(f"gcu:{target}"):
            yield
    finally:
        set_device(previous)


def synchronize(device=None) -> None:
    """Wait until all work queued on the device has finished."""
    _library().tp_gcu_synchronize(_index(device))


def memory_stats(device=None) -> dict[str, int]:
    out = (ctypes.c_int64 * 4)()
    _library().tp_gcu_memory_stats(_index(device), out)
    return {
        "allocated_bytes": out[0],
        "reserved_bytes": out[1],
        "peak_allocated_bytes": out[2],
        "peak_reserved_bytes": out[3],
    }


def memory_allocated(device=None) -> int:
    return memory_stats(device)["allocated_bytes"]


def memory_reserved(device=None) -> int:
    return memory_stats(device)["reserved_bytes"]


def max_memory_allocated(device=None) -> int:
    return memory_stats(device)["peak_allocated_bytes"]


def max_memory_reserved(device=None) -> int:
    return memory_stats(device)["peak_reserved_bytes"]


def reset_peak_memory_stats(device=None) -> None:
    _library().tp_gcu_reset_peak_memory_stats(_index(device))


def empty_cache() -> None:
    """Return cached, unused device memory to the runtime."""
    _library().tp_gcu_empty_cache()


def can_device_access_peer(first, second) -> bool:
    """Whether two devices can address each other's memory directly."""
    return bool(_library().tp_gcu_can_access_peer(_index(first), _index(second)))


def enable_peer_access(first, second) -> None:
    """Enable direct memory access from ``second`` to ``first``."""
    _library().tp_gcu_enable_peer_access(_index(first), _index(second))


def mem_get_info(device=None) -> tuple[int, int]:
    """(free, total) bytes reported by the runtime."""
    return tuple(tp._C._accelerator_getMemoryInfo(_index(device)))


class DeviceProperties(NamedTuple):
    """Static description of one device."""

    name: str
    major: int
    minor: int
    total_memory: int
    multi_processor_count: int
    max_threads_per_multi_processor: int
    sip_count: int


def get_device_properties(device=None) -> DeviceProperties:
    """Description of ``device`` (the current device by default)."""
    index = _index(device)
    name = ctypes.create_string_buffer(256)
    out = (ctypes.c_int64 * 6)()
    if not _library().tp_gcu_device_properties(index, name, 256, out):
        raise RuntimeError(f"gcu: cannot read properties of device {index}")
    return DeviceProperties(
        name.value.decode(),
        int(out[1]),
        int(out[2]),
        int(out[0]),
        int(out[3]),
        int(out[4]),
        int(out[5]),
    )


def get_device_name(device=None) -> str:
    """Name reported for ``device``."""
    return get_device_properties(device).name


def get_device_capability(device=None) -> tuple[int, int]:
    """(major, minor) capability of ``device``."""
    properties = get_device_properties(device)
    return properties.major, properties.minor


def get_sip_count(device=None) -> int:
    """Streaming-processor count of ``device``."""
    return get_device_properties(device).sip_count


def last_error() -> str:
    message = _library().tp_gcu_last_error()
    return message.decode() if message else ""


def op_count() -> int:
    """Number of operations dispatched to the device since load."""
    return int(_library().tp_gcu_op_count())


def op_dump() -> str:
    text = _library().tp_gcu_op_dump()
    return text.decode() if text else ""
