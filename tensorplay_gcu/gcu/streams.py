"""Streams, events and stream contexts for the GCU device."""

from __future__ import annotations

import contextlib

import tensorplay as tp

from .. import _library, runtime

__all__ = ["Stream", "Event", "current_stream", "stream", "wait_event"]


def _index(device=None) -> int:
    return runtime._index(device)


class Event:
    """A timestamp recorded on a device stream."""

    def __init__(self, device=None) -> None:
        self._handle = _library().tp_gcu_event_create(_index(device))
        if not self._handle:
            raise RuntimeError("could not create a GCU event")
        self._device = _index(device)

    def record(self, stream=None) -> None:
        handle = stream.handle if isinstance(stream, Stream) else None
        if handle is None:
            handle = current_stream(self._device)
        _library().tp_gcu_event_record(self._handle, self._device)

    def synchronize(self) -> None:
        _library().tp_gcu_event_synchronize(self._handle)

    def elapsed_time(self, other: "Event") -> float:
        """Milliseconds between this event and ``other``."""
        return float(_library().tp_gcu_event_elapsed(self._handle, other._handle))

    def query(self) -> bool:
        return True

    def wait(self, stream=None) -> None:
        if isinstance(stream, Stream):
            stream.wait_event(self)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            try:
                _library().tp_gcu_event_destroy(handle)
            except Exception:
                pass
            self._handle = None


class Stream:
    """A queue of device work independent of the default stream."""

    def __init__(self, device=None, priority: int = 0) -> None:
        self._device = _index(device)
        self._handle = _library().tp_gcu_stream_create(self._device, priority)
        if not self._handle:
            raise RuntimeError("could not create a GCU stream")

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def device(self) -> tp.device:
        return tp.device(f"gcu:{self._device}")

    def wait_event(self, event: Event) -> None:
        _library().tp_gcu_stream_wait_event(self._handle, event._handle, self._device)

    def wait_stream(self, other: "Stream") -> None:
        event = Event(self._device)
        event.record(other)
        self.wait_event(event)

    def record_event(self, event: Event | None = None) -> Event:
        event = event or Event(self._device)
        event.record(self)
        return event

    def synchronize(self) -> None:
        _library().tp_gcu_stream_synchronize(self._handle, self._device)

    def __enter__(self) -> "Stream":
        previous = current_stream(self._device)
        _library().tp_gcu_set_current_stream(self._handle, self._device)
        self._previous = previous
        return self

    def __exit__(self, *exc) -> None:
        _library().tp_gcu_set_current_stream(self._previous, self._device)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            try:
                _library().tp_gcu_stream_destroy(handle)
            except Exception:
                pass
            self._handle = None


def current_stream(device=None) -> int:
    return _library().tp_gcu_stream_current(_index(device))


@contextlib.contextmanager
def stream(stream_or_device=None):
    """Run a block on ``stream`` (or on a fresh stream for a device)."""
    selected = stream_or_device if isinstance(stream_or_device, Stream) else Stream(stream_or_device)
    with selected:
        yield selected


def wait_event(event: Event, stream: Stream | None = None) -> None:
    """Make ``stream`` (the current one by default) wait for ``event``."""
    if stream is None:
        stream = Stream(runtime.current_device())
    stream.wait_event(event)
