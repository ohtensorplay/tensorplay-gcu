"""Profiler activity collection and trace export."""

from __future__ import annotations

import json
import os

import tensorplay as tp
from tensorplay.profiler.profiler import ProfilerActivity, profile

from tensorplay_gcu.gcu.profiler import export_chrome_trace, kernel_table, mark, profile_gcu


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
