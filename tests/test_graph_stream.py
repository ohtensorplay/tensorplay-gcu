"""Streams, events and graph capture."""

from __future__ import annotations

import pytest

import tensorplay as tp

from tensorplay_gcu.gcu.graphs import (
    GCUGraph,
    graph,
    graph_pool_handle,
    is_current_stream_capturing,
    make_graphed_callables,
)
from tensorplay_gcu.gcu.streams import Event, Stream, current_stream, stream


def test_stream_lifecycle():
    created = Stream("gcu:0")
    assert created.device.index == 0
    with created:
        assert current_stream("gcu:0") == created.handle
    created.synchronize()


def test_stream_context():
    with stream("gcu:0") as selected:
        assert isinstance(selected, Stream)
        tp.ones(4, device="gcu")


def test_event_record_and_elapsed():
    first = Event("gcu:0")
    second = Event("gcu:0")
    first.record()
    second.record()
    assert first.elapsed_time(second) >= 0.0
    assert first.query()


def test_wait_stream():
    left = Stream("gcu:0")
    right = Stream("gcu:0")
    left.wait_stream(right)


def test_graph_replay():
    x = tp.ones(4, device="gcu")
    captured = GCUGraph("gcu")
    with captured.capture():
        y = x * 2
    captured.replay()
    assert y is not None


def test_graph_context_manager():
    x = tp.ones(4, device="gcu")
    with graph("gcu") as captured:
        z = x + 1
    captured.replay()
    assert isinstance(captured, GCUGraph)


def test_capture_flag():
    assert is_current_stream_capturing() in (True, False)


def test_graph_pool_handle():
    assert graph_pool_handle() is not None


def test_make_graphed_callables():
    x = tp.ones(4, device="gcu")

    def body():
        return (x * 3).sum()

    wrapped = make_graphed_callables([body], device="gcu")
    assert callable(wrapped)
    assert wrapped() is not None
