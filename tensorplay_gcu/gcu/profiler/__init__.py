"""Profiling helpers for GCU operations.

The session API comes from the core profiler. This package re-exports it so a
device script can reach the whole profiling surface through one import, and
adds device-aware defaults plus a few small helpers.
"""

from __future__ import annotations

from tensorplay.profiler import (
    DeviceType,
    FunctionEvent,
    FunctionEventAvg,
    ProfilerAction,
    ProfilerActivity,
    profile,
    record_function,
    schedule,
    supported_activities,
    tensorboard_trace_handler,
)
from tensorplay.profiler.profiler import _device_trace_available

from .profiler import (
    ExecutionTraceObserver,
    device_time,
    export_chrome_trace,
    kernel_table,
    mark,
    profile_gcu,
)


def kineto_available() -> bool:
    """Whether this build can collect activity records."""
    return bool(_device_trace_available())


__all__ = [
    "DeviceType",
    "ExecutionTraceObserver",
    "FunctionEvent",
    "FunctionEventAvg",
    "ProfilerAction",
    "ProfilerActivity",
    "device_time",
    "export_chrome_trace",
    "kernel_table",
    "kineto_available",
    "mark",
    "profile",
    "profile_gcu",
    "record_function",
    "schedule",
    "supported_activities",
    "tensorboard_trace_handler",
]
