"""Streams, events and stream contexts for the GCU device."""

from __future__ import annotations

import contextlib

import tensorplay as tp

from .. import _library, runtime

__all__ = ["Stream", "Event", "current_stream", "stream", "wait_event", "record_stream"]


def _index(device=None) -> int:
    return runtime._index(device)


def _stream_handle(stream_obj, device_index: int) -> int | None:
    if stream_obj is None:
        return current_stream(device_index)
    if isinstance(stream_obj, Stream):
        return stream_obj.handle
    if isinstance(stream_obj, int):
        return stream_obj
    raise TypeError(f"expected a GCU Stream, stream handle int, or None; got {type(stream_obj).__name__}")


class Event:
    """A synchronization marker and optional timer recorded on a device stream."""

    def __init__(self, device=None, *, enable_timing: bool = True) -> None:
        self._device = _index(device)
        self._enable_timing = bool(enable_timing)
        self._handle = _library().tp_gcu_event_create_with_flags(
            self._device, 1 if self._enable_timing else 0
        )
        if not self._handle:
            raise RuntimeError("could not create a GCU event")

    @property
    def handle(self) -> int:
        return self._handle

    def record(self, stream=None) -> None:
        handle = _stream_handle(stream, self._device)
        _library().tp_gcu_event_record_on_stream(self._handle, handle, self._device)

    def synchronize(self) -> None:
        _library().tp_gcu_event_synchronize(self._handle)

    def elapsed_time(self, other: "Event") -> float:
        """Milliseconds between this event and ``other``."""
        return float(_library().tp_gcu_event_elapsed(self._handle, other._handle))

    def query(self) -> bool:
        return bool(_library().tp_gcu_event_query(self._handle))

    def wait(self, stream=None) -> None:
        target_dev = stream._device if isinstance(stream, Stream) else self._device
        handle = _stream_handle(stream, target_dev)
        _library().tp_gcu_stream_wait_event(handle, self._handle, target_dev)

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
        event = Event(other._device, enable_timing=False)
        event.record(other)
        self.wait_event(event)

    def record_event(self, event: Event | None = None) -> Event:
        event = event or Event(self._device)
        event.record(self)
        return event

    def query(self) -> bool:
        return bool(_library().tp_gcu_stream_query(self._handle, self._device))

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


def current_stream(device=None) -> int | None:
    return _library().tp_gcu_stream_current(_index(device))


@contextlib.contextmanager
def stream(stream_or_device=None):
    """Run a block on ``stream`` (or on a fresh stream for a device)."""
    selected = stream_or_device if isinstance(stream_or_device, Stream) else Stream(stream_or_device)
    with selected:
        yield selected


def wait_event(event: Event, stream: Stream | None = None) -> None:
    """Make ``stream`` (the current one by default) wait for ``event``."""
    event.wait(stream)


def record_stream(tensor: tp.Tensor, stream_obj: Stream | int | None) -> None:
    """Ensure ``tensor``'s device storage is not recycled until ``stream_obj`` finishes."""
    if not isinstance(tensor, tp.Tensor) or tensor.device.type != "gcu":
        raise RuntimeError("record_stream expects a GCU tensor")
    dev = tensor.device.index if tensor.device.index is not None else runtime.current_device()
    handle = _stream_handle(stream_obj, dev)
    _library().tp_gcu_record_stream(tensor.data_ptr(), handle, dev)
