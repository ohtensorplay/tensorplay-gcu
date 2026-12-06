"""ECCL collective backend registration for the GCU device."""

from __future__ import annotations

import ctypes

import tensorplay as tp
import tensorplay.distributed as dist

from .. import _library, runtime

__all__ = ["is_available", "register", "ProcessGroupECCL", "ECCLWork"]

_REGISTERED = False

_UNIQUE_ID_BYTES = 128


def _eccl_available() -> bool:
    return bool(_library().tp_gcu_dist_available())


def _eccl_unique_id() -> bytes:
    buffer = ctypes.create_string_buffer(_UNIQUE_ID_BYTES)
    if not _library().tp_gcu_eccl_unique_id(buffer, _UNIQUE_ID_BYTES):
        raise RuntimeError("gcu: could not obtain a communication unique id")
    return buffer.raw


class ECCLWork:
    """Async handle for a collective launched on the group's comm stream."""

    def __init__(self, group_handle: int, device: int) -> None:
        self._group_handle = group_handle
        self._device = device

    def wait(self, timeout=None) -> bool:
        """Order the current compute stream after this collective completes."""
        _library().tp_gcu_group_wait(self._group_handle, self._device)
        return True

    def synchronize(self) -> None:
        """Block the host until this collective completes."""
        _library().tp_gcu_group_synchronize(self._group_handle)

    def is_completed(self) -> bool:
        return bool(_library().tp_gcu_group_query(self._group_handle))


class ProcessGroupECCL:
    """Collective group backed by ECCL on a dedicated communication stream.

    With a ``store`` the group bootstraps a real communicator: rank 0 publishes
    the unique id and every rank joins with its own device index. Without one
    the group keeps the local transport, where each rank registers a tensor
    pointer and the reduction reads those buffers directly.
    """

    def __init__(self, store, rank: int, world_size: int, timeout=None) -> None:
        self.store = store
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.timeout = timeout
        self._uses_eccl = False
        self._handle = None
        if store is not None and _eccl_available():
            key = "eccl/unique_id"
            if self.rank == 0:
                unique_id = _eccl_unique_id()
                store.set(key, unique_id)
            else:
                unique_id = store.get(key)
            handle = _library().tp_gcu_group_create_eccl(
                unique_id, self.rank, self.world_size, runtime.current_device()
            )
            if handle:
                self._handle = handle
                self._uses_eccl = True
        if self._handle is None:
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

    @property
    def comm_stream(self) -> int:
        """Handle of the group's dedicated non-blocking communication stream."""
        return _library().tp_gcu_group_comm_stream(self._handle)

    def size(self) -> int:
        return self.world_size

    def rank(self) -> int:
        return self.rank

    def barrier(self) -> None:
        _library().tp_gcu_group_barrier(self._handle)

    def _register_peers(self, tensors, local=None) -> None:
        """Publish one tensor per rank so the local transport can reduce them."""
        if self._uses_eccl:
            return
        if not isinstance(tensors, (list, tuple)):
            tensors = [tensors]
        pointers = (ctypes.c_void_p * len(tensors))(
            *[ctypes.c_void_p(t.data_ptr()) for t in tensors]
        )
        _library().tp_gcu_group_set_peers(self._handle, pointers, len(tensors))

    def broadcast(self, tensors, root: int = 0, async_op: bool = False):
        self._register_peers(tensors)
        local = tensors[self.rank] if isinstance(tensors, (list, tuple)) else tensors
        dev = runtime.current_device()
        _library().tp_gcu_broadcast_async(
            ctypes.c_void_p(local.data_ptr()),
            ctypes.c_int(local.numel()),
            ctypes.c_int(_dtype_code(local)),
            ctypes.c_int(root),
            ctypes.c_int(dev),
            self._handle,
            ctypes.c_int(int(async_op)),
        )
        return ECCLWork(self._handle, dev) if async_op else None

    def allreduce(self, tensors, average: bool = False, async_op: bool = False):
        self._register_peers(tensors)
        local = tensors[self.rank] if isinstance(tensors, (list, tuple)) else tensors
        dev = runtime.current_device()
        _library().tp_gcu_allreduce_async(
            ctypes.c_void_p(local.data_ptr()),
            ctypes.c_int(local.numel()),
            ctypes.c_int(_dtype_code(local)),
            ctypes.c_int(int(average)),
            ctypes.c_int(dev),
            self._handle,
            ctypes.c_int(int(async_op)),
        )
        return ECCLWork(self._handle, dev) if async_op else None

    def allgather(self, output, input, tensors=None, async_op: bool = False):
        if tensors is not None:
            self._register_peers(tensors)
        dev = runtime.current_device()
        _library().tp_gcu_allgather_async(
            ctypes.c_void_p(output.data_ptr()),
            ctypes.c_void_p(input.data_ptr()),
            ctypes.c_int(input.numel()),
            ctypes.c_int(_dtype_code(input)),
            ctypes.c_int(dev),
            self._handle,
            ctypes.c_int(int(async_op)),
        )
        return ECCLWork(self._handle, dev) if async_op else None

    def reduce_scatter(self, output, input, average: bool = False, tensors=None,
                       async_op: bool = False):
        if tensors is not None:
            self._register_peers(tensors)
        dev = runtime.current_device()
        _library().tp_gcu_reduce_scatter(
            ctypes.c_void_p(output.data_ptr()),
            ctypes.c_void_p(input.data_ptr()),
            ctypes.c_int(output.numel()),
            ctypes.c_int(_dtype_code(output)),
            ctypes.c_int(int(average)),
            ctypes.c_int(dev),
            self._handle,
            ctypes.c_int(int(async_op)),
        )
        return ECCLWork(self._handle, dev) if async_op else None

    def send(self, tensor, dst: int, async_op: bool = False):
        dev = runtime.current_device()
        _library().tp_gcu_send(
            ctypes.c_void_p(tensor.data_ptr()),
            ctypes.c_int(tensor.numel()),
            ctypes.c_int(_dtype_code(tensor)),
            ctypes.c_int(dst),
            ctypes.c_int(dev),
            self._handle,
            ctypes.c_int(int(async_op)),
        )
        return ECCLWork(self._handle, dev) if async_op else None

    def recv(self, tensor, src: int, tensors=None, async_op: bool = False):
        if tensors is not None:
            self._register_peers(tensors)
        dev = runtime.current_device()
        _library().tp_gcu_recv(
            ctypes.c_void_p(tensor.data_ptr()),
            ctypes.c_int(tensor.numel()),
            ctypes.c_int(_dtype_code(tensor)),
            ctypes.c_int(src),
            ctypes.c_int(dev),
            self._handle,
            ctypes.c_int(int(async_op)),
        )
        return ECCLWork(self._handle, dev) if async_op else None

    @staticmethod
    def group_start() -> None:
        _library().tp_gcu_group_start()

    @staticmethod
    def group_end() -> None:
        _library().tp_gcu_group_end()


_DTYPE_CODES = {}


def _dtype_code(tensor) -> int:
    if not _DTYPE_CODES:
        for code, dtype in enumerate(
            [tp.float32, tp.float64, tp.float16, tp.bfloat16, tp.int32, tp.int64]
        ):
            _DTYPE_CODES[dtype] = code
    return _DTYPE_CODES.get(tensor.dtype, 0)


def is_available() -> bool:
    """Whether the communication library is present in this environment."""
    return _eccl_available()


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
