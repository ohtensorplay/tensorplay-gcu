"""Python-side conveniences installed once the device is named."""

from __future__ import annotations

import tensorplay as tp

from .. import _library
from .streams import Stream, record_stream

__all__ = ["gcu", "is_gcu", "pin_memory", "is_pinned", "apply_overrides"]

_APPLIED = False
_ORIG_RECORD_STREAM = None
_ORIG_PIN_MEMORY = None
_ORIG_IS_PINNED = None


def gcu(value, *, non_blocking: bool = False):
    """Move ``value`` to the GCU device, leaving other devices untouched."""
    if isinstance(value, tp.Tensor):
        return value.to(tp.device("gcu"), non_blocking=non_blocking)
    if isinstance(value, tp.nn.Module):
        return value.to("gcu")
    return value


def is_gcu(value) -> bool:
    return isinstance(value, tp.Tensor) and value.device.type == "gcu"


def is_pinned(tensor: tp.Tensor) -> bool:
    """Return True if ``tensor`` is a CPU tensor backed by pinned host memory."""
    if not isinstance(tensor, tp.Tensor) or tensor.device.type != "cpu":
        return False
    ptr = tensor.data_ptr()
    if ptr and bool(_library().tp_gcu_is_pinned_ptr(ptr)):
        return True
    if _ORIG_IS_PINNED is not None:
        return bool(_ORIG_IS_PINNED(tensor))
    return False


def pin_memory(tensor: tp.Tensor, device=None) -> tp.Tensor:
    """Copy a CPU tensor into page-locked host memory for async GCU transfers."""
    if not isinstance(tensor, tp.Tensor):
        raise TypeError("pin_memory expects a Tensor")
    if tensor.device.type != "cpu":
        raise RuntimeError(f"cannot pin a tensor on {tensor.device}; only CPU tensors can be pinned")
    if is_pinned(tensor):
        return tensor
    return tp.ops.tp.pin_memory.default(tensor, None)


def _tensor_record_stream(self: tp.Tensor, stream_obj) -> None:
    if self.device.type == "gcu" or isinstance(stream_obj, Stream):
        record_stream(self, stream_obj)
        return
    if _ORIG_RECORD_STREAM is not None:
        _ORIG_RECORD_STREAM(self, stream_obj)
        return
    raise RuntimeError(f"record_stream is not supported for device {self.device}")


def _tensor_pin_memory(self: tp.Tensor, device=None) -> tp.Tensor:
    return pin_memory(self, device=device)


def _tensor_is_pinned(self: tp.Tensor, device=None) -> bool:
    return is_pinned(self)


def apply_overrides() -> None:
    """Install ``Tensor.gcu()``, ``Module.gcu()``, pinned memory and stream methods."""
    global _APPLIED, _ORIG_RECORD_STREAM, _ORIG_PIN_MEMORY, _ORIG_IS_PINNED
    if _APPLIED:
        return
    tp.utils.generate_methods_for_privateuse1_backend()
    _ORIG_RECORD_STREAM = getattr(tp.Tensor, "record_stream", None)
    _ORIG_PIN_MEMORY = getattr(tp.Tensor, "pin_memory", None)
    _ORIG_IS_PINNED = getattr(tp.Tensor, "is_pinned", None)
    tp.Tensor.record_stream = _tensor_record_stream
    tp.Tensor.pin_memory = _tensor_pin_memory
    tp.Tensor.is_pinned = _tensor_is_pinned
    # Enable fused RMSNorm autograd path for GCU in tensorplay.nn.functional.
    fused_devs = getattr(tp.nn.functional, "_FUSED_RMS_NORM_DEVICES", None)
    if isinstance(fused_devs, set):
        fused_devs.add("gcu")
    elif isinstance(fused_devs, (tuple, frozenset)):
        tp.nn.functional._FUSED_RMS_NORM_DEVICES = tuple(set(fused_devs) | {"gcu"})

    # Advertise GCU support for fused / foreach / capturable optimizers.
    from tensorplay.utils import _foreach_utils as _fu
    from tensorplay.optim import optimizer as _opt_mod

    def _extend_devices(orig_fn):
        def _wrapped(*args, **kwargs):
            devs = list(orig_fn(*args, **kwargs))
            if "gcu" not in devs:
                devs.append("gcu")
            return devs
        return _wrapped

    for mod, name in (
        (_fu, "_get_fused_kernels_supported_devices"),
        (_fu, "_get_foreach_kernels_supported_devices"),
        (_opt_mod, "_get_fused_kernels_supported_devices"),
        (_opt_mod, "_get_foreach_kernels_supported_devices"),
        (_opt_mod, "_get_capturable_supported_devices"),
    ):
        orig = getattr(mod, name, None)
        if callable(orig) and not getattr(orig, "_gcu_wrapped", False):
            wrapped = _extend_devices(orig)
            wrapped._gcu_wrapped = True
            setattr(mod, name, wrapped)
    _APPLIED = True
