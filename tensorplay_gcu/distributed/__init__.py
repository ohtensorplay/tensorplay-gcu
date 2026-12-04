"""ECCL collective backend registration for the GCU device."""

from __future__ import annotations

import ctypes

import tensorplay as tp
import tensorplay.distributed as dist

from .. import _library, runtime

__all__ = ["is_available", "register", "ProcessGroupECCL"]

_REGISTERED = False


class ProcessGroupECCL:
    """Collective group backed by the runtime's communication library."""

    def __init__(self, store, rank: int, world_size: int, timeout=None) -> None:
        self.store = store
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.timeout = timeout
        self._handle = _library().tp_gcu_group_create(
            ctypes.c_void_p(), self.rank, self.world_size
        )
        if not self._handle:
            raise RuntimeError("could not create the GCU communication group")

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            try:
                _library().tp_gcu_group_destroy(handle)
            except Exception:
                pass
            self._handle = None

    def size(self) -> int:
        return self.world_size

    def rank(self) -> int:
        return self.rank

    def barrier(self) -> None:
        _library().tp_gcu_group_barrier(self._handle)

    def _register_peers(self, tensors, local=None) -> None:
        """Publish one tensor per rank so the local transport can reduce them."""
        if not isinstance(tensors, (list, tuple)):
            tensors = [tensors]
        pointers = (ctypes.c_void_p * len(tensors))(
            *[ctypes.c_void_p(t.data_ptr()) for t in tensors]
        )
        _library().tp_gcu_group_set_peers(self._handle, pointers, len(tensors))

    def broadcast(self, tensors, root: int = 0) -> None:
        self._register_peers(tensors)
        local = tensors[self.rank] if isinstance(tensors, (list, tuple)) else tensors
        _library().tp_gcu_broadcast(
            ctypes.c_void_p(local.data_ptr()),
            ctypes.c_int(local.numel()),
            ctypes.c_int(_dtype_code(local)),
            ctypes.c_int(root),
            ctypes.c_int(runtime.current_device()),
            self._handle,
        )

    def allreduce(self, tensors, average: bool = False) -> None:
        self._register_peers(tensors)
        local = tensors[self.rank] if isinstance(tensors, (list, tuple)) else tensors
        _library().tp_gcu_allreduce(
            ctypes.c_void_p(local.data_ptr()),
            ctypes.c_int(local.numel()),
            ctypes.c_int(_dtype_code(local)),
            ctypes.c_int(int(average)),
            ctypes.c_int(runtime.current_device()),
            self._handle,
        )

    def allgather(self, output, input, tensors=None) -> None:
        if tensors is not None:
            self._register_peers(tensors)
        _library().tp_gcu_allgather(
            ctypes.c_void_p(output.data_ptr()),
            ctypes.c_void_p(input.data_ptr()),
            ctypes.c_int(input.numel()),
            ctypes.c_int(_dtype_code(input)),
            ctypes.c_int(runtime.current_device()),
            self._handle,
        )


_DTYPE_CODES = {}


def _dtype_code(tensor) -> int:
    if not _DTYPE_CODES:
        for code, dtype in enumerate(
            [tp.float32, tp.float64, tp.float16, tp.bfloat16, tp.int32, tp.int64]
        ):
            _DTYPE_CODES[dtype] = code
    return _DTYPE_CODES.get(tensor.dtype, 0)


def is_available() -> bool:
    """Whether the collective library is part of this build."""
    return bool(_library().tp_gcu_dist_available())


def register() -> None:
    """Install the ``eccl`` process-group backend once."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    dist.Backend.register_backend(
        "eccl",
        ProcessGroupECCL,
        devices=["gcu"],
        extended_api=True,
    )
