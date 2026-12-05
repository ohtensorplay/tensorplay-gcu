"""Profiling helpers for GCU operations.

The core profiler collects device time and kernel activity through hooks the
native backend registers at load time. This module adds convenience wrappers
so a device session can be written without spelling activity groups by hand.
"""

from __future__ import annotations

from contextlib import contextmanager

import tensorplay as tp
from tensorplay.profiler.profiler import ProfilerActivity, profile

__all__ = ["profile_gcu", "device_time", "kernel_table", "export_chrome_trace",
           "mark", "ExecutionTraceObserver", "ProfilerActivity"]


def _new_session(**kwargs):
    """Open a session that records host work and device activity together."""
    return profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
        use_device="gcu",
        **kwargs,
    )


@contextmanager
def profile_gcu(*, with_stack: bool = False, record_shapes: bool = True, **kwargs):
    """Profile host and GCU work in one session."""
    with _new_session(
        record_shapes=record_shapes,
        with_stack=with_stack,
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


class ExecutionTraceObserver:
    """Collects activity between ``start`` and ``stop`` and writes a trace.

    A registered observer owns one output path. Starting it opens a profiling
    session; stopping it closes the session and writes the collected records to
    that path. Only one session is open at a time, so repeated ``start`` calls
    before ``stop`` are ignored.
    """

    def __init__(self) -> None:
        self._registered = False
        self._running = False
        self._output_file_path = ""
        self._session = None

    def __del__(self):
        try:
            self.unregister_callback()
        except Exception:
            pass

    def register_callback(self, output_file_path: str):
        """Attach the observer to ``output_file_path`` and return it."""
        self._output_file_path = str(output_file_path)
        self._registered = True
        return self

    def unregister_callback(self):
        """Stop collection and detach from the output path."""
        if not self._registered:
            return
        self.stop()
        self._registered = False
        self._output_file_path = ""

    @property
    def is_registered(self) -> bool:
        return self._registered

    def is_running(self) -> bool:
        return self._running

    def start(self):
        """Begin collecting records."""
        if self._registered and not self._running:
            self._session = _new_session(record_shapes=True)
            self._session.__enter__()
            self._running = True

    def stop(self):
        """Stop collecting and finalize the trace file."""
        if not self._running:
            return
        session = self._session
        self._session = None
        self._running = False
        session.__exit__(None, None, None)
        if self._output_file_path:
            session.export_chrome_trace(self._output_file_path)
