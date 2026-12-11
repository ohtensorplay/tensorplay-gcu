"""Profiler activity collection and trace export."""

from __future__ import annotations

import json
import os

import tensorplay as tp
from tensorplay.profiler.profiler import ProfilerActivity, profile

from tensorplay_gcu.gcu.profiler import (
    ExecutionTraceObserver,
    export_chrome_trace,
    kernel_table,
    kineto_available,
    mark,
    profile_gcu,
    schedule,
    supported_activities,
)


def test_device_activity_available():
    assert tp.profiler.profiler._device_trace_available()


def test_profile_collects_device_rows():
    x = tp.randn(8, 8, device="gcu", requires_grad=True)
    with profile_gcu() as session:
        (x @ x.T).relu().sum().backward()
    rows = session.key_averages()
    assert len(rows) > 0
    assert any(row.device_type is not None for row in rows)
    assert "Name" in kernel_table(session)


def test_profile_activities_include_privateuse1():
    x = tp.ones(4, 4, device="gcu")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
                 use_device="gcu") as session:
        (x + x).sum()
    assert session.key_averages()


def test_record_function_mark():
    x = tp.ones(4, device="gcu")
    with mark("custom-range"):
        (x * 2).sum()
    with tp.profiler.record_function("backward-range"):
        (x * 3).sum()


def test_export_chrome_trace(tmp_path):
    x = tp.randn(4, 4, device="gcu")
    with profile_gcu() as session:
        (x + x).relu().sum()
    target = tmp_path / "trace.json"
    export_chrome_trace(session, str(target))
    assert target.exists()
    payload = json.loads(target.read_text())
    assert "traceEvents" in payload
    assert os.path.getsize(target) > 0


def test_profiler_surface_matches_core():
    from tensorplay.profiler._schedule import schedule as core_schedule

    from tensorplay_gcu.gcu.profiler import ProfilerAction

    assert kineto_available()
    assert ProfilerActivity.CPU in supported_activities()
    step_fn = schedule(wait=0, warmup=1, active=1, repeat=1)
    expected = core_schedule(wait=0, warmup=1, active=1, repeat=1)
    # The re-export has to answer exactly like the core for every step,
    # including the last active step (RECORD vs RECORD_AND_SAVE depends on
    # the core version the backend is installed against).
    for step in range(4):
        assert step_fn(step) == expected(step), step
    assert step_fn(0) == ProfilerAction.WARMUP
    assert step_fn(2) == ProfilerAction.NONE


def test_execution_trace_observer(tmp_path):
    warmup = tp.randn(4, 4, device="gcu")
    with profile_gcu():
        (warmup + warmup).sum()

    target = tmp_path / "observer.json"
    observer = ExecutionTraceObserver().register_callback(str(target))
    assert observer.is_registered
    assert not observer.is_running()

    observer.start()
    assert observer.is_running()
    (tp.ones(4, 4, device="gcu") + 1).sum()
    observer.stop()

    assert not observer.is_running()
    assert target.exists()
    assert "traceEvents" in json.loads(target.read_text())

    observer.unregister_callback()
    assert not observer.is_registered
