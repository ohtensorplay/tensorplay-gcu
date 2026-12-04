"""Profiling helpers for GCU operations.

The core profiler collects device time and kernel activity through hooks the
native backend registers at load time. This module adds convenience wrappers
so a device session can be written without spelling activity groups by hand.
"""

from __future__ import annotations

from contextlib import contextmanager

import tensorplay as tp
from tensorplay.profiler.profiler import ProfilerActivity, profile

from ... import runtime

__all__ = ["profile_gcu", "device_time", "kernel_table", "export_chrome_trace",
           "mark", "ProfilerActivity"]


@contextmanager
def profile_gcu(*, with_stack: bool = False, record_shapes: bool = True, **kwargs):
    """Profile host and GCU work in one session."""
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
        record_shapes=record_shapes,
        with_stack=with_stack,
        use_device="gcu",
        **kwargs,
    ) as session:
        yield session


def device_time(session) -> float:
    """Total device time in milliseconds reported by ``session``."""
    key = "device_time_total" if any(
        "device" in getattr(row, "key", "") or hasattr(row, "device_time_total")
        for row in session.key_averages()
    ) else "self_device_time_total"
    return float(session.key_averages().total_time() if hasattr(
        session.key_averages(), "total_time") else sum(
        getattr(row, key, 0.0) or 0.0 for row in session.key_averages()
    ))


def kernel_table(session, sort_by: str = "device_time_total") -> str:
    """Render the collected operator and kernel rows as a table."""
    return session.key_averages().table(sort_by=sort_by, row_limit=40)


def export_chrome_trace(session, path: str) -> None:
    """Write the collected trace in chrome JSON format."""
    session.export_chrome_trace(path)


def mark(name: str):
    """Annotate a Python range with a name visible in the trace."""
    return tp.profiler.record_function(name)
