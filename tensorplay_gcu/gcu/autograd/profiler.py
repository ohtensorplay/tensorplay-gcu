"""Wrap autograd regions in device-visible trace annotations."""

from __future__ import annotations

import tensorplay as tp

__all__ = ["record_backward", "profile_backward"]


def record_backward(name: str = "backward"):
    """Return a context manager marking a backward pass in the trace."""
    return tp.profiler.record_function(name)


def profile_backward(loss, *, name: str = "backward", **kwargs):
    """Run ``loss.backward()`` inside a device profiling region."""
    with tp.profiler.record_function(name):
        return loss.backward(**kwargs)
