"""Host trace ranges backed by the framework profiler.

The vendor tracer exposes a push/pop stack, an explicit start/end handle and
instantaneous marks. These helpers provide the same surface on top of
``record_function`` so trace ranges appear in the same session as device work.
"""

from __future__ import annotations

from contextlib import contextmanager

import tensorplay as tp

__all__ = ["range_push", "range_pop", "range_start", "range_end", "mark", "range"]

_STACK: list = []
_OPEN: dict[int, object] = {}
_NEXT_ID = 0


def range_push(msg: str) -> int:
    """Open a nested range and return its depth."""
    recorder = tp.profiler.record_function(msg)
    recorder.__enter__()
    _STACK.append(recorder)
    return len(_STACK) - 1


def range_pop() -> int:
    """Close the innermost range and return its depth."""
    if not _STACK:
        return -1
    depth = len(_STACK) - 1
    _STACK.pop().__exit__(None, None, None)
    return depth


def range_start(msg: str) -> int:
    """Open a range that can be closed from another thread or scope."""
    global _NEXT_ID
    handle = _NEXT_ID
    _NEXT_ID += 1
    recorder = tp.profiler.record_function(msg)
    recorder.__enter__()
    _OPEN[handle] = recorder
    return handle


def range_end(range_id: int) -> None:
    """Close the range opened by ``range_start``."""
    recorder = _OPEN.pop(range_id, None)
    if recorder is not None:
        recorder.__exit__(None, None, None)


def mark(msg: str) -> None:
    """Record an instantaneous event."""
    with tp.profiler.record_function(msg):
        pass


@contextmanager
def range(msg: str, *args, **kwargs):
    """Context manager that opens a named range for its block."""
    range_push(msg.format(*args, **kwargs))
    try:
        yield
    finally:
        range_pop()
