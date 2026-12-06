"""Custom operators on the Enflame GCU device.

TensorPlay already ships a device-generic custom-operator layer in
:mod:`tensorplay.library`.  A custom operator is declared once, gets a
device-agnostic body, and then takes one kernel per device.  This module
specialises that layer for the GCU slot:

* :func:`custom_op` / :func:`gcu_op` declare operators;
* :func:`register_kernel` registers a kernel for ``PrivateUse1`` by default,
  so callers do not have to know the slot's spelling;
* :func:`register_fake`, :func:`register_autograd`, :func:`register_vmap`
  and :func:`register_autocast` attach the metadata a compiler, autograd and
  autocast need.

The device aliases ``"gcu"``, ``"privateuseone"`` and ``"PrivateUse1"`` all
name the same slot.  They resolve to ``PrivateUse1`` at registration time,
which is the spelling TensorPlay documents for out-of-tree backends and
keeps working before and after :func:`tensorplay.utils.rename_privateuse1_backend`.

Example
-------
A portable operator with a dedicated GCU kernel::

    import tensorplay as tp
    import tensorplay_gcu
    from tensorplay_gcu import library

    tensorplay_gcu.load()

    @library.custom_op("mylib::scaled_relu", mutates_args=())
    def scaled_relu(x: tp.Tensor, scale: float) -> tp.Tensor:
        # Reference body: runs on every device and is used by CPU tests.
        return (x * scale).relu()

    @library.register_kernel("mylib::scaled_relu")
    def _scaled_relu_gcu(x, scale):
        # Device kernel.  This one uses TensorPlay ops; a vendor kernel
        # would call libtopsaten through ``tensorplay_gcu.native`` instead.
        return (x * scale).relu()

    @library.register_fake("mylib::scaled_relu")
    def _scaled_relu_meta(x, scale):
        return x.new_empty(x.shape)

Calling ``scaled_relu(tp.ones(4, device="gcu"), 2.0)`` then runs the GCU
kernel and keeps the operator visible to :mod:`tensorplay.compile`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable

import tensorplay.library as _library

__all__ = [
    "GCU_DEVICE",
    "PRIVATEUSE1",
    "GCU_ALIASES",
    "is_gcu_device",
    "normalize_device_types",
    "custom_op",
    "gcu_op",
    "register_kernel",
    "register_fake",
    "register_autograd",
    "register_vmap",
    "register_autocast",
    "get_kernel",
    "get_op",
    "has_op",
    "opcheck",
    "infer_schema",
]

# Public name of the device (``tp.ones(..., device="gcu")``) and the
# framework slot it occupies (``DispatchKey::PrivateUse1``).
GCU_DEVICE = "gcu"
PRIVATEUSE1 = "PrivateUse1"

# Every spelling that names the GCU slot.  The slot is ``privateuseone``
# until a backend renames it, and the backend renames it to ``gcu``.
GCU_ALIASES = frozenset({"gcu", "privateuseone", "privateuse1"})


def is_gcu_device(device: Any) -> bool:
    """Whether ``device`` (a device, a string, or ``None``) names the GCU slot."""

    if device is None:
        return False
    text = getattr(device, "type", device)
    if not isinstance(text, str):
        text = str(text)
    return text.split(":", 1)[0].strip().lower() in GCU_ALIASES


def _canonical_device_type(device_type: str) -> str:
    """Map every GCU spelling onto the framework's canonical slot name."""

    if not isinstance(device_type, str):
        raise TypeError(
            f"device type must be a str, got {type(device_type)!r}"
        )
    name = device_type.strip()
    if not name:
        raise ValueError("device type must not be empty")
    return PRIVATEUSE1 if name.lower() in GCU_ALIASES else device_type


def normalize_device_types(device_types: Any) -> Any:
    """Canonicalise a ``device_types`` argument for the GCU helpers.

    ``None`` keeps the device-agnostic slot.  A string or iterable is
    canonicalised entry by entry, so ``"gcu"`` and ``"privateuseone"``
    become ``"PrivateUse1"`` while ``"cpu"``/``"cuda"`` pass through.
    """

    if device_types is None:
        return None
    if isinstance(device_types, str):
        return _canonical_device_type(device_types)
    if not isinstance(device_types, Iterable):
        raise TypeError(
            "device_types must be a str, an iterable of str, or None, got "
            f"{type(device_types)!r}"
        )
    return [_canonical_device_type(item) for item in device_types]


def custom_op(
    name: str,
    fn: Callable[..., Any] | None = None,
    /,
    *,
    mutates_args: tuple[str, ...] | list[str] = (),
    schema: str | None = None,
    device_types: Any = None,
) -> Any:
    """Declare a custom operator.

    This is :func:`tensorplay.library.custom_op` with the same contract; use
    it when the operator should also have a non-GCU body.  ``fn`` becomes
    the device-agnostic reference kernel, and a GCU kernel is added with
    :func:`register_kernel`.  Pass ``device_types=GCU_DEVICE`` (or use
    :func:`gcu_op`) to bind the body to the GCU slot only.
    """

    return _library.custom_op(
        name,
        fn,
        mutates_args=mutates_args,
        schema=schema,
        device_types=normalize_device_types(device_types),
    )


def gcu_op(
    name: str,
    fn: Callable[..., Any] | None = None,
    /,
    *,
    mutates_args: tuple[str, ...] | list[str] = (),
    schema: str | None = None,
) -> Any:
    """Declare an operator whose body is the GCU kernel.

    Equivalent to :func:`custom_op` with ``device_types=GCU_DEVICE``.  Use
    it for operators that only make sense on the accelerator; add a CPU
    kernel later with ``register_kernel(op, device_types="cpu")`` if tests
    need one.
    """

    return _library.custom_op(
        name,
        fn,
        mutates_args=mutates_args,
        schema=schema,
        device_types=PRIVATEUSE1,
    )


def register_kernel(
    op: Any,
    fn: Callable[..., Any] | None = None,
    /,
    *,
    device_types: Any = PRIVATEUSE1,
) -> Any:
    """Register a kernel for the GCU slot (or an explicit device).

    With no ``device_types`` the kernel serves ``PrivateUse1``/``gcu``.
    Pass ``"cpu"`` (or an iterable such as ``["cpu", "cuda"]``) to add other
    backends.  Usable directly or as a decorator::

        @library.register_kernel("mylib::op")
        def _op_gcu(x):
            ...
    """

    return _library.register_kernel(
        op, normalize_device_types(device_types), fn
    )


def register_fake(
    op: Any, fn: Callable[..., Any] | None = None, /
) -> Any:
    """Register the meta/fake kernel used for shape propagation."""

    return _library.register_fake(op, fn)


def register_autograd(
    op: Any,
    backward: Callable[..., Any],
    /,
    *,
    setup_context: Callable[..., Any] | None = None,
) -> None:
    """Attach an autograd formula to a previously declared operator."""

    _library.register_autograd(op, backward, setup_context=setup_context)


def register_vmap(
    op: Any, fn: Callable[..., Any] | None = None, /
) -> Any:
    """Attach a ``vmap`` formula to a previously declared operator."""

    return _library.register_vmap(op, fn)


def _autocast_keys(device_type: str | None) -> list[str]:
    if device_type is not None and not is_gcu_device(device_type):
        if not isinstance(device_type, str):
            raise TypeError(
                f"device_type must be a str or None, got {type(device_type)!r}"
            )
        return [device_type.strip().lower()]

    # TensorPlay's custom-op autocast table is keyed by the tensor's device
    # type (``_first_device_key``), which is the *renamed* slot ("gcu"), not
    # the dispatch key.  Register every spelling so the rule applies before
    # and after the backend names the slot, including when the caller passed
    # the slot's canonical ``"PrivateUse1"`` spelling ourselves.
    keys = ["gcu", "privateuseone", "privateuse1"]
    try:
        import tensorplay as tp

        name = tp.utils.get_privateuse1_backend_name()
        if isinstance(name, str) and name.lower() not in keys:
            keys.append(name.lower())
    except Exception:  # noqa: BLE001 - introspection is best effort
        pass
    return keys


def register_autocast(
    op: Any,
    cast_inputs: Any,
    /,
    *,
    device_type: str | None = None,
) -> None:
    """Cast floating-point inputs to ``cast_inputs`` under autocast.

    Defaults to the GCU slot.  The rule is registered under the slot's
    runtime device name as well, because TensorPlay keys custom-op autocast
    rules by the tensor device type rather than by ``DispatchKey``.
    """

    for key in _autocast_keys(device_type):
        _library.register_autocast(op, key, cast_inputs)


def get_kernel(op: Any, device_type: str = PRIVATEUSE1) -> Callable[..., Any]:
    """Return the kernel registered for ``device_type`` (GCU by default)."""

    return _library.get_kernel(op, _canonical_device_type(device_type))


# The introspection and validation surface is device agnostic; re-export it
# so ``tensorplay_gcu.library`` is a single import for custom-op authors.
get_op = _library.get_op
has_op = _library.has_op
opcheck = _library.opcheck
infer_schema = _library.infer_schema
