"""Register a GCU backend for compiled regions.

The hook passes a captured region to the device graph layer and replays it,
which is the lowest-overhead path for models with fixed shapes.
"""

from __future__ import annotations

import tensorplay as tp

__all__ = ["backend", "register_backend"]

_REGISTERED = False


def backend(graph, *args, **kwargs):
    """Lower ``graph`` onto the GCU device by capturing and replaying it."""
    from ..graphs import GCUGraph

    captured = GCUGraph()
    with captured.capture():
        outputs = graph(*args, **kwargs)
    captured.replay()
    return outputs


def register_backend(name: str = "gcu") -> bool:
    """Install ``backend`` with the framework's compiler registry if present."""
    global _REGISTERED
    if _REGISTERED:
        return True
    candidate = getattr(tp, "compiler", None)
    registrar = getattr(candidate, "register_backend", None)
    if registrar is None:
        candidate = getattr(tp, "_stax", None)
        registrar = getattr(candidate, "register_backend", None)
    if registrar is None:
        return False
    try:
        registrar(name, backend)
    except (TypeError, ValueError):
        return False
    _REGISTERED = True
    return True
