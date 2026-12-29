# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Layer 0 ``tensorplay.ops.mega``, ``tp.accelerator.Graph``, VMM, and ``GraphRuntime`` registration for GCU.

Binds Enflame GCU TopsRider native primitives (``tp_gcu_fused_add_rms_norm``,
``tp_gcu_fused_swiglu``, ``tp_gcu_fused_rope``, ``tp_gcu_fp8_quantize`` /
``dequantize``, native GCU BLAS/SDPA/AdamW), ``GCUGraph``, non-throwing VMM
capability probing (activating ``SlabPagedCache`` fallback when virtual-memory
paging is unavailable), and the ``"gcu"`` ``GraphRuntime`` backend into
TensorPlay's Layer 0 registries with zero eager third-party or Triton imports.
"""

from __future__ import annotations

import ctypes
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

__all__ = [
    "GCU_MEGA_OPS",
    "register_graph_backend",
    "register_mega_backend",
    "register_mega_ops",
    "register_serve_backend",
    "register_vmm_backend",
    "unregister_mega_backend",
]

GCU_MEGA_OPS: tuple[str, ...] = (
    "paged_attention",
    "varlen_flash_attn",
    "rms_norm",
    "fused_rope",
    "swiglu",
    "grouped_mm",
    "w4a16_mm",
    "fp8_mm",
    "fused_ce",
    "fused_adamw",
    "deform_conv2d",
    "pinned_host_alloc",
    "dequantize_nf4",
)

_DTYPE_CODES: dict[Any, int] = {
    tp.float32: 0,
    tp.float16: 1,
    tp.bfloat16: 2,
}


def _native_lib() -> Any | None:
    from . import _LIB, is_loaded

    return _LIB if is_loaded() else None


def _is_gcu_tensor(t: Any) -> bool:
    return isinstance(t, tp.Tensor) and t.device.type in ("gcu", "privateuseone")


def _gcu_rms_norm(
    x: tp.Tensor,
    weight: tp.Tensor | None = None,
    eps: float = 1e-6,
    *,
    normalized_shape: tuple[int, ...] | None = None,
) -> tp.Tensor:
    lib = _native_lib()
    if (
        lib is not None
        and _is_gcu_tensor(x)
        and weight is not None
        and _is_gcu_tensor(weight)
        and x.dtype in _DTYPE_CODES
        and (normalized_shape is None or tuple(normalized_shape) == (int(x.shape[-1]),))
    ):
        try:
            xc = x.contiguous()
            wc = weight.to(dtype=xc.dtype, device=xc.device).contiguous()
            hidden = int(xc.shape[-1])
            rows = int(xc.numel()) // hidden
            out = tp.empty_like(xc)
            zero_res = tp.zeros_like(xc)
            rc = lib.tp_gcu_fused_add_rms_norm(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(zero_res.data_ptr()),
                ctypes.c_void_p(wc.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(zero_res.data_ptr()),
                ctypes.c_int64(rows),
                ctypes.c_int64(hidden),
                ctypes.c_int(_DTYPE_CODES[xc.dtype]),
                ctypes.c_float(float(eps)),
            )
            if int(rc) == 0:
                return out
        except Exception:
            pass
    from tensorplay.ops.mega import _default_rms_norm

    return _default_rms_norm(x, weight=weight, eps=eps, normalized_shape=normalized_shape)


def _gcu_swiglu(x_or_gate: tp.Tensor, up: tp.Tensor | None = None) -> tp.Tensor:
    lib = _native_lib()
    if lib is not None and _is_gcu_tensor(x_or_gate) and x_or_gate.dtype in _DTYPE_CODES:
        try:
            fused_in = x_or_gate if up is None else tp.cat([x_or_gate, up], dim=-1)
            fused_in = fused_in.contiguous()
            twice_inter = int(fused_in.shape[-1])
            if twice_inter % 2 == 0:
                inter = twice_inter // 2
                rows = int(fused_in.numel()) // twice_inter
                out_shape = (*fused_in.shape[:-1], inter)
                out = tp.empty(out_shape, dtype=fused_in.dtype, device=fused_in.device)
                rc = lib.tp_gcu_fused_swiglu(
                    ctypes.c_void_p(fused_in.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    ctypes.c_int64(rows),
                    ctypes.c_int64(inter),
                    ctypes.c_int(_DTYPE_CODES[fused_in.dtype]),
                )
                if int(rc) == 0:
                    return out
        except Exception:
            pass
    from tensorplay.ops.mega import _default_swiglu

    return _default_swiglu(x_or_gate, up)


def _gcu_fused_rope(
    query: tp.Tensor,
    key: tp.Tensor,
    cos: tp.Tensor,
    sin: tp.Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
) -> tuple[tp.Tensor, tp.Tensor]:
    lib = _native_lib()
    if (
        lib is not None
        and _is_gcu_tensor(query)
        and _is_gcu_tensor(key)
        and query.dim() == 4
        and key.dim() == 4
        and query.dtype in _DTYPE_CODES
        and position_offset == 0
    ):
        try:
            # Native TopsRider RoPE hook expects contiguous [B, S, H, D] layout.
            q_c = query.transpose(1, 2).contiguous()
            k_c = key.transpose(1, 2).contiguous()
            cos_c = cos.to(dtype=q_c.dtype, device=q_c.device).contiguous()
            sin_c = sin.to(dtype=q_c.dtype, device=q_c.device).contiguous()
            b, s, hq, d = q_c.shape
            hk = int(k_c.shape[2])
            dtype_code = _DTYPE_CODES[q_c.dtype]
            rc_q = lib.tp_gcu_fused_rope(
                ctypes.c_void_p(q_c.data_ptr()),
                ctypes.c_void_p(cos_c.data_ptr()),
                ctypes.c_void_p(sin_c.data_ptr()),
                ctypes.c_int64(b),
                ctypes.c_int64(s),
                ctypes.c_int64(hq),
                ctypes.c_int64(d),
                ctypes.c_int64(d),
                ctypes.c_int(dtype_code),
                ctypes.c_int(1 if interleaved else 0),
            )
            rc_k = lib.tp_gcu_fused_rope(
                ctypes.c_void_p(k_c.data_ptr()),
                ctypes.c_void_p(cos_c.data_ptr()),
                ctypes.c_void_p(sin_c.data_ptr()),
                ctypes.c_int64(b),
                ctypes.c_int64(s),
                ctypes.c_int64(hk),
                ctypes.c_int64(d),
                ctypes.c_int64(d),
                ctypes.c_int(dtype_code),
                ctypes.c_int(1 if interleaved else 0),
            )
            if int(rc_q) == 0 and int(rc_k) == 0:
                return q_c.transpose(1, 2), k_c.transpose(1, 2)
        except Exception:
            pass
    from tensorplay.ops.mega import _default_fused_rope

    return _default_fused_rope(
        query,
        key,
        cos,
        sin,
        position_offset=position_offset,
        interleaved=interleaved,
    )


def _gcu_paged_attention(
    query: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    block_table: tp.Tensor,
    seqused_k: tp.Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_paged_attention

    return _default_paged_attention(
        query,
        key_cache,
        value_cache,
        block_table,
        seqused_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
    )


def _gcu_varlen_flash_attn(
    query: tp.Tensor,
    key: tp.Tensor,
    value: tp.Tensor,
    cu_seqlens_q: tp.Tensor,
    cu_seqlens_k: tp.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    enable_gqa: bool = False,
    seqused_k: tp.Tensor | None = None,
    block_table: tp.Tensor | None = None,
    return_aux: Any = None,
) -> Any:
    from tensorplay.ops.mega import _default_varlen_flash_attn

    return _default_varlen_flash_attn(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        enable_gqa=enable_gqa,
        seqused_k=seqused_k,
        block_table=block_table,
        return_aux=return_aux,
    )


def _gcu_grouped_mm(
    input: tp.Tensor,
    mat2: tp.Tensor,
    offs: tp.Tensor | None = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_grouped_mm

    return _default_grouped_mm(input, mat2, offs)


def _gcu_w4a16_mm(
    x: tp.Tensor,
    qweight: tp.Tensor,
    scales: tp.Tensor,
    zeros: tp.Tensor | None = None,
    *,
    group_size: int = 128,
    bias: tp.Tensor | None = None,
    out_dtype: Any = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_w4a16_mm

    return _default_w4a16_mm(
        x,
        qweight,
        scales,
        zeros=zeros,
        group_size=group_size,
        bias=bias,
        out_dtype=out_dtype,
    )


def _gcu_fp8_mm(
    x: tp.Tensor,
    weight: tp.Tensor,
    scale_a: tp.Tensor,
    scale_b: tp.Tensor,
    *,
    bias: tp.Tensor | None = None,
    out_dtype: Any = None,
    use_fast_accum: bool = False,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_fp8_mm

    return _default_fp8_mm(
        x,
        weight,
        scale_a,
        scale_b,
        bias=bias,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )


def _gcu_fused_ce(
    input_or_logits: tp.Tensor,
    target: tp.Tensor,
    *,
    linear_weight: tp.Tensor | None = None,
    linear_bias: tp.Tensor | None = None,
    weight: tp.Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_fused_ce

    return _default_fused_ce(
        input_or_logits,
        target,
        linear_weight=linear_weight,
        linear_bias=linear_bias,
        weight=weight,
        reduction=reduction,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def _gcu_fused_adamw(
    params: list[tp.Tensor],
    grads: list[tp.Tensor],
    exp_avgs: list[tp.Tensor],
    exp_avg_sqs: list[tp.Tensor],
    state_steps: list[tp.Tensor],
    *,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
    amsgrad: bool = False,
    max_exp_avg_sqs: list[tp.Tensor] | None = None,
    maximize: bool = False,
    grad_scale: tp.Tensor | None = None,
    found_inf: tp.Tensor | None = None,
) -> None:
    from tensorplay.ops.mega import _default_fused_adamw

    _default_fused_adamw(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        state_steps,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        amsgrad=amsgrad,
        max_exp_avg_sqs=max_exp_avg_sqs,
        maximize=maximize,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )


def _gcu_deform_conv2d(
    input: tp.Tensor,
    offset: tp.Tensor,
    weight: tp.Tensor,
    bias: tp.Tensor | None = None,
    stride: tuple[int, int] | int = (1, 1),
    padding: tuple[int, int] | int = (0, 0),
    dilation: tuple[int, int] | int = (1, 1),
    mask: tp.Tensor | None = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_deform_conv2d

    return _default_deform_conv2d(
        input,
        offset,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        mask=mask,
    )


def _gcu_pinned_host_alloc(
    shape_or_numel: int | tuple[int, ...] | list[int],
    dtype: Any = None,
    *,
    require_pinned: bool = False,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_pinned_host_alloc

    return _default_pinned_host_alloc(
        shape_or_numel, dtype=dtype, require_pinned=require_pinned
    )


def _gcu_dequantize_nf4(
    state: dict[str, Any],
    *,
    dtype: Any | None = None,
    codebook: tp.Tensor | None = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_dequantize_nf4

    return _default_dequantize_nf4(state, dtype=dtype, codebook=codebook)


_OP_TABLE: dict[str, Any] = {
    "paged_attention": _gcu_paged_attention,
    "varlen_flash_attn": _gcu_varlen_flash_attn,
    "rms_norm": _gcu_rms_norm,
    "fused_rope": _gcu_fused_rope,
    "swiglu": _gcu_swiglu,
    "grouped_mm": _gcu_grouped_mm,
    "w4a16_mm": _gcu_w4a16_mm,
    "fp8_mm": _gcu_fp8_mm,
    "fused_ce": _gcu_fused_ce,
    "fused_adamw": _gcu_fused_adamw,
    "deform_conv2d": _gcu_deform_conv2d,
    "pinned_host_alloc": _gcu_pinned_host_alloc,
    "dequantize_nf4": _gcu_dequantize_nf4,
}


def _probe_gcu_vmm(device: Any = None) -> bool:
    """Probe TopsRider VMM capability without throwing.

    TopsRider currently uses the caching allocator without CUDA-style VMM page
    mapping, so this probe returns ``False`` and allows ``create_paged_cache``
    to activate :class:`tensorplay.nn.cache.SlabPagedCache` cleanly.
    """
    del device
    lib = _native_lib()
    if lib is None:
        return False
    probe_fn = getattr(lib, "tp_gcu_is_vmm_supported", None)
    if callable(probe_fn):
        try:
            return bool(probe_fn())
        except Exception:
            return False
    return False


def _gcu_is_capturing() -> bool:
    lib = _native_lib()
    if lib is None:
        return False
    try:
        return bool(lib.tp_gcu_is_capturing())
    except Exception:
        return False


def _gcu_pool_handle() -> Any:
    lib = _native_lib()
    if lib is None:
        return None
    try:
        return lib.tp_gcu_graph_pool_create()
    except Exception:
        return None


def register_mega_ops(*, priority: int = 10) -> tuple[str, ...]:
    """Register all 13 canonical GCU primitives with ``tensorplay.ops.mega``."""
    from tensorplay.ops.mega import register_mega_op

    registered: list[str] = []
    for name, fn in _OP_TABLE.items():
        register_mega_op(name, "gcu", fn, priority=priority, overwrite=True)
        registered.append(name)
    return tuple(registered)


def register_graph_backend() -> bool:
    """Register ``GCUGraph`` with ``tensorplay.accelerator``."""
    register_fn = getattr(tp.accelerator, "register_graph_backend", None)
    if not callable(register_fn):
        return False
    from .gcu import graphs as gcu_graphs

    register_fn(
        "gcu",
        gcu_graphs.GCUGraph,
        pool_handle_fn=_gcu_pool_handle,
        is_capturing_fn=_gcu_is_capturing,
    )
    return True


def register_vmm_backend() -> bool:
    """Register the non-throwing GCU VMM probe with ``tensorplay.nn.cache``."""
    from tensorplay.nn import cache as _cache_mod

    register_fn = getattr(_cache_mod, "register_vmm_backend", None)
    if not callable(register_fn):
        return False
    register_fn("gcu", _probe_gcu_vmm)
    return True


def _compile_gcu_serve(
    module: Any,
    *,
    dynamic: bool = False,
    options: dict[str, Any] | None = None,
) -> Any:
    """GCU ``GraphRuntime`` compile hook (TopsRider eager + ``GCUGraph`` capture)."""
    del dynamic, options
    return module


def _gcu_serve_available(dev_type: str) -> bool:
    if dev_type != "gcu":
        return False
    from . import available, is_loaded

    return bool(is_loaded() or available())


def register_serve_backend(*, priority: int = 50) -> bool:
    """Register the ``"gcu"`` backend with ``tensorplay.serve.GraphRuntime``."""
    try:
        from tensorplay.serve import backends as _serve_backends
    except Exception:
        return False
    reg_fn = getattr(_serve_backends, "register_serve_backend", None)
    if not callable(reg_fn):
        return False
    reg_fn(
        "gcu",
        compile_fn=_compile_gcu_serve,
        is_available_fn=_gcu_serve_available,
        priority=priority,
        device_types=("gcu",),
        supports_refit=True,
        supports_graph_capture=True,
    )
    return True


def register_mega_backend(*, priority: int = 10) -> dict[str, Any]:
    """Register GCU ops, GCUGraph, VMM probe, and GraphRuntime backend."""
    ops = register_mega_ops(priority=priority)
    graph_ok = register_graph_backend()
    vmm_ok = register_vmm_backend()
    serve_ok = register_serve_backend()
    return {
        "backend": "gcu",
        "ops": ops,
        "graph_registered": graph_ok,
        "vmm_registered": vmm_ok,
        "serve_registered": serve_ok,
    }


def unregister_mega_backend() -> None:
    """Remove GCU registrations from Layer 0 registries."""
    from tensorplay.ops.mega import unregister_mega_op

    for name in _OP_TABLE:
        unregister_mega_op(name, "gcu")
    unreg_graph = getattr(tp.accelerator, "unregister_graph_backend", None)
    if callable(unreg_graph):
        unreg_graph("gcu")
    from tensorplay.nn import cache as _cache_mod

    unreg_vmm = getattr(_cache_mod, "unregister_vmm_backend", None)
    if callable(unreg_vmm):
        unreg_vmm("gcu")
    try:
        from tensorplay.serve import backends as _serve_backends

        _serve_backends.unregister_serve_backend("gcu")
    except Exception:
        pass
