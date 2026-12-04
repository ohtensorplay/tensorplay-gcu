"""Diagnostics: operator scopes, statistics, trace points and logging.

The operator scopes are counters owned by the native half. Entering a scope
makes dispatched operations print their name, route through the host fallback
or run the consistency check, depending on which scope is active.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from functools import partial
from typing import Callable, Optional

from .. import _library
from . import topstx

__all__ = [
    "OpDebugCtx",
    "get_pre_func",
    "get_post_func",
    "get_op_statistics_info",
    "compile_trace_start",
    "compile_trace_end",
    "user_trace_point",
    "set_logging_level",
    "tops_host_trace_start",
    "tops_host_trace_end",
    "tops_host_trace_range",
    "tops_host_trace_point",
    "AllowINT64AndUINT64Ctx",
]


def _enter(which: str) -> None:
    lib = _library()
    {
        "dump": lib.tp_gcu_enter_dump_op_name_scope,
        "fallback": lib.tp_gcu_enter_fallback_cpu_scope,
        "check": lib.tp_gcu_enter_op_check_scope,
    }[which]()


def _exit(which: str) -> None:
    lib = _library()
    {
        "dump": lib.tp_gcu_exit_dump_op_name_scope,
        "fallback": lib.tp_gcu_exit_fallback_cpu_scope,
        "check": lib.tp_gcu_exit_op_check_scope,
    }[which]()


def user_trace_point(trace_info: str = "") -> None:
    """Mark a user-visible point in the device trace."""
    topstx.mark(trace_info or "user_trace_point")


def compile_trace_start(name: str = "", payload: str = "") -> int:
    """Open a compiler range in the trace."""
    return topstx.range_start(f"{name}:{payload}" if payload else name)


def compile_trace_end(name: str = "") -> None:
    """Close a compiler range opened by :func:`compile_trace_start`."""
    topstx.range_end(int(name) if str(name).isdigit() else 0)


def tops_host_trace_start(name: str = "", payload: str = "") -> int:
    """Open a host range that can be closed later."""
    return topstx.range_start(f"{name}:{payload}" if payload else name)


def tops_host_trace_end(name: str = "") -> None:
    """Close a host range opened by :func:`tops_host_trace_start`."""
    topstx.range_end(int(name) if str(name).isdigit() else 0)


@contextmanager
def tops_host_trace_range(name: str, payload: str = ""):
    topstx.range_push(f"{name}:{payload}" if payload else name)
    try:
        yield
    finally:
        topstx.range_pop()


def tops_host_trace_point(name: str = "", payload: str = "") -> None:
    topstx.mark(f"{name}:{payload}" if payload else name)


class OpDebugCtx:
    """Enter a combination of the operator debug scopes for a block."""

    def __init__(self, enable_dump_op_name: bool = True,
                 enable_fallback_cpu: bool = False,
                 enable_op_check: bool = False) -> None:
        self.enable_dump_op_name = enable_dump_op_name
        self.enable_fallback_cpu = enable_fallback_cpu
        self.enable_op_check = enable_op_check

    def __enter__(self):
        self.enable_scope()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disable_scope()
        return False

    def enable_scope(self, _=None):
        if self.enable_dump_op_name:
            _enter("dump")
        if self.enable_fallback_cpu:
            _enter("fallback")
        if self.enable_op_check:
            _enter("check")

    def disable_scope(self, _=None, __=None):
        if self.enable_op_check:
            _exit("check")
        if self.enable_fallback_cpu:
            _exit("fallback")
        if self.enable_dump_op_name:
            _exit("dump")

    @staticmethod
    def print_current_state() -> str:
        lib = _library()
        state = (
            f"dump_op_name={bool(lib.tp_gcu_dump_op_name_state())} "
            f"fallback_cpu={bool(lib.tp_gcu_fallback_cpu_state())} "
            f"op_check={bool(lib.tp_gcu_op_check_state())}"
        )
        print(f"[OpDebugCtx] {state}")
        return state


def get_pre_func(h: Optional[OpDebugCtx] = None) -> Callable:
    h = h or OpDebugCtx()
    return partial(h.enable_scope, h)


def get_post_func(h: Optional[OpDebugCtx] = None) -> Callable:
    h = h or OpDebugCtx()
    return partial(h.disable_scope, h)


def get_op_statistics_info() -> str:
    """Return the per-operator launch summary."""
    from .. import runtime

    return runtime.op_dump()


def set_logging_level(level, file_name: str = None) -> None:
    """Configure the root logger used by backend diagnostics."""
    allowed = (logging.NOTSET, logging.DEBUG, logging.INFO, logging.WARN,
               logging.ERROR, logging.FATAL)
    if level not in allowed:
        raise ValueError(f"invalid logging level: {level}")
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    if file_name is not None:
        local_rank = os.environ.get("LOCAL_RANK")
        if local_rank is not None:
            file_name = f"{file_name}-rank_{local_rank}.log"
        logging.basicConfig(filename=file_name, level=level,
                            format="%(asctime)s %(levelname)s: %(message)s")
    else:
        logging.basicConfig(level=level,
                            format="%(asctime)s %(levelname)s: %(message)s")


class AllowINT64AndUINT64Ctx:
    """Temporarily allow 64-bit integer tensors in device kernels."""

    _VARIABLE = "TP_GCU_ENABLE_INT64_AND_UINT64"

    def __enter__(self):
        self._previous = os.environ.get(self._VARIABLE)
        os.environ[self._VARIABLE] = "true"
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._previous is None:
            os.environ.pop(self._VARIABLE, None)
        else:
            os.environ[self._VARIABLE] = self._previous
        return False
