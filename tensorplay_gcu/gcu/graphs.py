"""Graph capture and replay for the GCU device.

A captured graph records the device work of a region and replays it with a
single launch, which removes most of the per-operator scheduling cost for
small, repeatedly executed models.
"""

from __future__ import annotations

from contextlib import contextmanager

from .. import _library, runtime

__all__ = ["GCUGraph", "graph", "graph_pool_handle", "is_current_stream_capturing",
           "make_graphed_callables"]


def is_current_stream_capturing() -> bool:
    return bool(_library().tp_gcu_is_capturing())


class GCUGraph:
    """A replayable sequence of device operations."""

    def __init__(self, device=None) -> None:
        self.device = runtime._index(device)
        self._handle = _library().tp_gcu_graph_create()
        self._pool = None
        if not self._handle:
            raise RuntimeError("could not create a GCU graph")

    def capture_begin(self, pool=None, capture_error_mode="global", stream=None) -> None:
        del capture_error_mode, stream
        self._pool = pool
        _library().tp_gcu_graph_begin_capture(self.device)

    def capture_end(self) -> None:
        _library().tp_gcu_graph_end_capture(self._handle)

    def pool(self):
        return self._pool

    def reset(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            try:
                _library().tp_gcu_graph_destroy(handle)
            except Exception:
                pass
            self._handle = None

    @contextmanager
    def capture(self, device=None):
        del device
        self.capture_begin()
        try:
            yield self
        finally:
            self.capture_end()

    def replay(self) -> None:
        _library().tp_gcu_graph_replay(self._handle)

    def __call__(self) -> None:
        self.replay()

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            try:
                _library().tp_gcu_graph_destroy(handle)
            except Exception:
                pass
            self._handle = None


@contextmanager
def graph(device=None):
    """Capture the device work of a block into a :class:`GCUGraph`."""
    captured = GCUGraph(device)
    with captured.capture(device):
        yield captured


def graph_pool_handle():
    """An opaque handle identifying a shared capture pool."""
    return _library().tp_gcu_graph_pool_create()


def make_graphed_callables(callables, sample_args=(), *, device=None):
    """Wrap callables that run on a fixed shape in graph-replaying wrappers."""
    wrapped = []
    for callable_ in callables:
        graph_ = GCUGraph(device)
        with graph_.capture(device):
            outputs = callable_(*sample_args)
        if not isinstance(outputs, (tuple, list)):
            outputs = (outputs,)

        def replay(*args, _graph=graph_, _count=len(outputs)):
            _graph.replay()
            return outputs if _count > 1 else outputs[0]

        wrapped.append(replay)
    return tuple(wrapped) if len(wrapped) != 1 else wrapped[0]
