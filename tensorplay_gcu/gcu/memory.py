"""Memory accounting and caching-allocator control for the GCU device."""

from __future__ import annotations

import ctypes
import os

from .. import runtime

__all__ = [
    "empty_cache", "memory_stats", "memory_allocated", "max_memory_allocated",
    "memory_reserved", "max_memory_reserved", "reset_peak_memory_stats",
    "mem_get_info", "snapshot", "allocator_config",
]

empty_cache = runtime.empty_cache
memory_stats = runtime.memory_stats
memory_allocated = runtime.memory_allocated
max_memory_allocated = runtime.max_memory_allocated
memory_reserved = runtime.memory_reserved
max_memory_reserved = runtime.max_memory_reserved
reset_peak_memory_stats = runtime.reset_peak_memory_stats
mem_get_info = runtime.mem_get_info


def snapshot(device=None) -> dict:
    """A structured view of the allocator state for one device."""
    stats = memory_stats(device)
    free, total = mem_get_info(device)
    return {
        "device": runtime._index(device),
        "allocated": stats["allocated_bytes"],
        "reserved": stats["reserved_bytes"],
        "peak_allocated": stats["peak_allocated_bytes"],
        "peak_reserved": stats["peak_reserved_bytes"],
        "free": free,
        "total": total,
    }


def allocator_config() -> dict[str, str | int]:
    """Environment-controlled parameters of the caching allocator."""
    return {
        "arena_growth": int(os.environ.get("TP_GCU_ALLOC_CONF_ARENA", "2147483648")),
        "small_pool": int(os.environ.get("TP_GCU_ALLOC_CONF_SMALL", "1048576")),
        "large_threshold": int(os.environ.get("TP_GCU_ALLOC_CONF_LARGE", "2097152")),
        "max_split_size": int(os.environ.get("TP_GCU_ALLOC_CONF_SPLIT", "2147483648")),
        "garbage_collection_threshold": float(
            os.environ.get("TP_GCU_ALLOC_CONF_GC", "0.75")
        ),
    }


def _raw_stats(device=None) -> tuple[int, int, int, int]:
    out = (ctypes.c_int64 * 4)()
    from .. import _library

    _library().tp_gcu_memory_stats(runtime._index(device), out)
    return tuple(out)
