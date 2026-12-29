"""GCU device backend for TensorPlay.

The backend fills the out-of-tree device slot and names it ``gcu``::

    import tensorplay as tp
    import tensorplay_gcu

    x = tp.randn(64, 64, device="gcu")
    y = (x @ x).relu().sum()

Importing this package loads or builds the native half, registers the
allocator, device hooks, kernels, timer hooks and the collective backend.
The native sources are compiled against the installed software stack the
first time they are needed and cached under ``~/.cache/tensorplay_extensions``.
"""

from __future__ import annotations

import ctypes
import os
import threading

from . import _build, utils
from .utils import BuildExtension, GCUExtension, resolve_symbol

try:
    from importlib.metadata import version as _distribution_version

    __version__ = _distribution_version("tensorplay-gcu")
except Exception:  # noqa: BLE001 - a source checkout without installed metadata
    __version__ = "0.1.0"

__all__ = [
    "BuildExtension",
    "GCUExtension",
    "__version__",
    "available",
    "gcu_home",
    "is_loaded",
    "library",
    "load",
    "load_custom_ops",
    "mega_ops",
    "native",
    "resolve_symbol",
    "simulation",
    "utils",
]

_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


def gcu_home() -> str:
    """Root of the GCU software stack used to build the native half."""
    return _build.gcu_home()


def available() -> bool:
    """Whether a GCU device is usable in this environment."""
    return _build.available() or os.environ.get("TP_GCU_FORCE_AVAILABLE") == "1"


def simulation() -> bool:
    """Whether the native half runs on the host adapters."""
    return _build.simulation()


def is_loaded() -> bool:
    return _LIB is not None


def _library() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError("the GCU backend is not loaded; call tensorplay_gcu.load()")
    return _LIB


def _bind(lib: ctypes.CDLL) -> None:
    """Declare the C interface shared by the native modules."""
    lib.tp_gcu_init.restype = ctypes.c_int
    lib.tp_gcu_is_available.restype = ctypes.c_int
    lib.tp_gcu_device_count.restype = ctypes.c_int
    lib.tp_gcu_current_device.restype = ctypes.c_int
    lib.tp_gcu_set_device.argtypes = [ctypes.c_int]
    lib.tp_gcu_synchronize.argtypes = [ctypes.c_int]
    lib.tp_gcu_can_access_peer.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.tp_gcu_can_access_peer.restype = ctypes.c_int
    lib.tp_gcu_enable_peer_access.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.tp_gcu_last_error.restype = ctypes.c_char_p
    lib.tp_gcu_device_properties.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.tp_gcu_device_properties.restype = ctypes.c_int
    lib.tp_gcu_memory_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    lib.tp_gcu_reset_peak_memory_stats.argtypes = [ctypes.c_int]
    lib.tp_gcu_empty_cache.argtypes = []
    lib.tp_gcu_stream_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.tp_gcu_stream_create.restype = ctypes.c_void_p
    lib.tp_gcu_stream_destroy.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_stream_synchronize.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_stream_query.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_stream_query.restype = ctypes.c_int
    lib.tp_gcu_stream_wait_event.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_set_current_stream.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_set_current_stream.restype = ctypes.c_void_p
    lib.tp_gcu_stream_current.argtypes = [ctypes.c_int]
    lib.tp_gcu_stream_current.restype = ctypes.c_void_p
    lib.tp_gcu_event_create.argtypes = [ctypes.c_int]
    lib.tp_gcu_event_create.restype = ctypes.c_void_p
    lib.tp_gcu_event_create_with_flags.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.tp_gcu_event_create_with_flags.restype = ctypes.c_void_p
    lib.tp_gcu_event_record.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_event_record_on_stream.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.tp_gcu_event_query.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_event_query.restype = ctypes.c_int
    lib.tp_gcu_event_synchronize.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_event_elapsed.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.tp_gcu_event_elapsed.restype = ctypes.c_float
    lib.tp_gcu_event_destroy.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_record_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_is_pinned_ptr.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_is_pinned_ptr.restype = ctypes.c_int
    lib.tp_gcu_is_capturing.restype = ctypes.c_int
    lib.tp_gcu_graph_pool_create.restype = ctypes.c_void_p
    lib.tp_gcu_graph_create.restype = ctypes.c_void_p
    lib.tp_gcu_graph_begin_capture.argtypes = [ctypes.c_int]
    lib.tp_gcu_graph_end_capture.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_graph_replay.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_graph_destroy.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_autocast_enabled.restype = ctypes.c_int
    lib.tp_gcu_set_autocast_enabled.argtypes = [ctypes.c_int]
    lib.tp_gcu_autocast_dtype.restype = ctypes.c_int
    lib.tp_gcu_set_autocast_dtype.argtypes = [ctypes.c_int]
    lib.tp_gcu_dist_available.restype = ctypes.c_int
    lib.tp_gcu_eccl_unique_id.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.tp_gcu_eccl_unique_id.restype = ctypes.c_int
    lib.tp_gcu_group_create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.tp_gcu_group_create.restype = ctypes.c_void_p
    lib.tp_gcu_group_create_eccl.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.tp_gcu_group_create_eccl.restype = ctypes.c_void_p
    lib.tp_gcu_group_set_peers.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    lib.tp_gcu_group_destroy.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_group_comm_stream.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_group_comm_stream.restype = ctypes.c_void_p
    lib.tp_gcu_group_wait.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_group_synchronize.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_group_query.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_group_query.restype = ctypes.c_int
    lib.tp_gcu_group_barrier.argtypes = [ctypes.c_void_p]
    lib.tp_gcu_broadcast.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.tp_gcu_broadcast_async.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_allreduce.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.tp_gcu_allreduce_async.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_allgather.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.tp_gcu_allgather_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_reduce_scatter.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_send.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_recv.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.tp_gcu_group_start.argtypes = []
    lib.tp_gcu_group_end.argtypes = []
    lib.tp_gcu_fused_add_rms_norm.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_float,
    ]
    lib.tp_gcu_fused_add_rms_norm.restype = ctypes.c_int
    lib.tp_gcu_fused_swiglu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
    ]
    lib.tp_gcu_fused_swiglu.restype = ctypes.c_int
    lib.tp_gcu_fused_rope.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.tp_gcu_fused_rope.restype = ctypes.c_int
    lib.tp_gcu_fp8_quantize.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
    ]
    lib.tp_gcu_fp8_quantize.restype = ctypes.c_int
    lib.tp_gcu_fp8_dequantize.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
    ]
    lib.tp_gcu_fp8_dequantize.restype = ctypes.c_int
    lib.tp_gcu_op_count.restype = ctypes.c_int64
    lib.tp_gcu_op_dump.restype = ctypes.c_char_p
    lib.tp_gcu_enter_dump_op_name_scope.argtypes = []
    lib.tp_gcu_exit_dump_op_name_scope.argtypes = []
    lib.tp_gcu_enter_fallback_cpu_scope.argtypes = []
    lib.tp_gcu_exit_fallback_cpu_scope.argtypes = []
    lib.tp_gcu_enter_op_check_scope.argtypes = []
    lib.tp_gcu_exit_op_check_scope.argtypes = []
    lib.tp_gcu_dump_op_name_state.restype = ctypes.c_int
    lib.tp_gcu_fallback_cpu_state.restype = ctypes.c_int
    lib.tp_gcu_op_check_state.restype = ctypes.c_int
    lib.tp_gcu_manual_seed.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.tp_gcu_seed.argtypes = [ctypes.c_int]
    lib.tp_gcu_initial_seed.argtypes = [ctypes.c_int]
    lib.tp_gcu_initial_seed.restype = ctypes.c_uint64
    lib.tp_gcu_get_rng_state.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
    lib.tp_gcu_set_rng_state.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]


def load(verbose: bool = False) -> None:
    """Build (once), load and register the native backend."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return
        import tensorplay as tp

        lib = _build.build(verbose=verbose)
        _bind(lib)
        if lib.tp_gcu_init() != 0:
            raise RuntimeError("registering the GCU backend failed")
        _LIB = lib

        from . import runtime as _runtime

        _runtime.init()
        tp.utils.rename_privateuse1_backend("gcu")
        from .gcu import overrides as _overrides

        _overrides.apply_overrides()
        from . import gcu as gcu_module

        gcu_module._build_generators()
        tp._register_device_module("gcu", gcu_module)
        from . import distributed as _distributed

        _distributed.register()

        # Prebuilt custom-op libraries named by TENSORPLAY_GCU_CUSTOM_OPS are
        # loaded after every built-in registration, so their kernels take
        # precedence without depending on import order.
        from . import native as _native

        _native.load_from_env()

        try:
            from . import mega_ops as _mega_ops

            _mega_ops.register_mega_backend()
        except Exception:
            pass


def load_custom_ops(*paths: str, strict: bool = True) -> None:
    """Load prebuilt native custom-operator libraries.

    Each path is a shared library or a directory of shared libraries.  This is
    the explicit form of ``TENSORPLAY_GCU_CUSTOM_OPS``; it requires the
    backend to be loaded first::

        import tensorplay_gcu
        tensorplay_gcu.load()
        tensorplay_gcu.load_custom_ops("/opt/acme/libacme_gcu_ops.so")

    See :mod:`tensorplay_gcu.native` for the build path that produces these
    libraries, and :mod:`tensorplay_gcu.library` for the Python half of a
    custom operator.
    """

    from . import native

    native.load_custom_op_libraries(*paths, strict=strict)


def __getattr__(name: str):
    # Keep ``import tensorplay_gcu`` cheap: the custom-op helpers are loaded
    # only when the caller reaches for them, after ``load()`` has named the
    # device and registered the backend.
    if name in ("library", "mega_ops", "native"):
        import importlib

        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _register_layer0_hooks_on_import() -> None:
    """Register Layer 0 GCU hooks on import without requiring TopsRider hardware."""
    try:
        from . import mega_ops as _mega_ops

        _mega_ops.register_mega_backend()
    except Exception:
        pass


_register_layer0_hooks_on_import()


def _autoload() -> None:
    """``tensorplay.backends`` entry point: load when a device is present."""
    if available():
        load()
