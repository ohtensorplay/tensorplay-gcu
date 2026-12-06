"""``tensorplay.gcu``: the GCU device module.

It re-exports the device runtime together with stream, event and graph
helpers, so the device namespace is complete after the backend is loaded.
"""

from .. import runtime as _runtime
from .graphs import GCUGraph, graph, graph_pool_handle, is_current_stream_capturing
from .random import (  # noqa: F401
    Generator,
    _build_generators,
    get_rng_state,
    get_rng_state_all,
    initial_seed,
    manual_seed,
    manual_seed_all,
    seed,
    seed_all,
    set_rng_state,
    set_rng_state_all,
)
from .efficient import (  # noqa: F401
    fp8_dequantize,
    fp8_quantize,
    fused_add_rms_norm,
    fused_rms_norm,
    fused_rope,
    fused_swiglu,
)
from .overrides import is_pinned, pin_memory  # noqa: F401
from .streams import Event, Stream, current_stream, record_stream, stream, wait_event

from ..runtime import (  # noqa: F401
    can_device_access_peer,
    current_device,
    device,
    DeviceProperties,
    device_count,
    empty_cache,
    enable_peer_access,
    get_device_capability,
    get_device_name,
    get_device_properties,
    get_sip_count,
    init,
    is_available,
    is_bf16_supported,
    is_initialized,
    max_memory_allocated,
    max_memory_reserved,
    mem_get_info,
    memory_allocated,
    memory_reserved,
    memory_stats,
    op_count,
    op_dump,
    reset_peak_memory_stats,
    set_device,
    synchronize,
)

__all__ = [
    "can_device_access_peer", "current_device", "current_stream", "default_generators",
    "device", "DeviceProperties", "device_count", "empty_cache", "enable_peer_access",
    "Event", "fp8_dequantize", "fp8_quantize", "fused_add_rms_norm", "fused_rms_norm",
    "fused_rope", "fused_swiglu", "Generator", "get_device_capability", "get_device_name",
    "get_device_properties", "get_rng_state", "get_rng_state_all", "get_sip_count",
    "GCUGraph", "graph", "graph_pool_handle", "init", "initial_seed", "is_available",
    "is_bf16_supported", "is_current_stream_capturing", "is_initialized", "is_pinned",
    "manual_seed", "manual_seed_all", "max_memory_allocated", "max_memory_reserved",
    "mem_get_info", "memory_allocated", "memory_reserved", "memory_stats", "op_count",
    "op_dump", "pin_memory", "record_stream", "reset_peak_memory_stats", "seed",
    "seed_all", "set_device", "set_rng_state", "set_rng_state_all", "Stream", "stream",
    "synchronize", "wait_event",
]

# One generator per device, mirroring the device count at import time. An
# import before the native half is loaded leaves the tuple empty; ``load``
# rebuilds it once the device count is known.
try:
    default_generators = _build_generators()
except RuntimeError:
    default_generators = ()
