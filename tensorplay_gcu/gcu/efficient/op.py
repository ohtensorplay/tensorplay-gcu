"""Fused device operators for LLM training and inference on GCU."""

from __future__ import annotations

import ctypes

import tensorplay as tp
import tensorplay.nn.functional as F

from ... import _library

__all__ = [
    "fused_add_mul",
    "fused_bias_relu",
    "fused_linear_relu",
    "fused_rms_norm",
    "fused_add_rms_norm",
    "fused_rope",
    "fused_swiglu",
    "fp8_quantize",
    "fp8_dequantize",
]


def _llm_dtype_code(dtype) -> int:
    mapping = {
        tp.float32: 0,
        tp.float64: 1,
        tp.float16: 2,
        tp.bfloat16: 3,
    }
    if hasattr(tp, "float8_e4m3fn"):
        mapping[tp.float8_e4m3fn] = 4
    if hasattr(tp, "float8_e5m2"):
        mapping[tp.float8_e5m2] = 5
    code = mapping.get(dtype, -1)
    if code < 0:
        raise TypeError(f"unsupported dtype for fused GCU LLM op: {dtype}")
    return code


def fused_add_mul(a, b, c):
    """``a + b * c`` using a single affine elementwise pass."""
    return a.addcmul(b, c)


def fused_bias_relu(input, bias):
    """Add a broadcast bias and apply rectification."""
    return (input + bias).relu()


def fused_linear_relu(input, weight, bias=None):
    """Linear transformation followed by rectification."""
    result = F.linear(input, weight, bias)
    return result.relu()


def fused_rms_norm(x: tp.Tensor, weight: tp.Tensor | None = None, eps: float = 1e-6) -> tp.Tensor:
    """Fused RMSNorm forwarding directly to the native GCU RMSNorm kernel (with autograd)."""
    if weight is not None and weight.dtype != x.dtype:
        weight = weight.to(dtype=x.dtype)
    return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)


class _FusedAddRMSNormFn(tp.autograd.Function):
    @staticmethod
    def forward(ctx, x: tp.Tensor, residual: tp.Tensor, weight: tp.Tensor, eps: float):
        target_dtype = tp.promote_types(x.dtype, residual.dtype)
        x_c = (x if x.dtype == target_dtype else x.to(target_dtype)).contiguous()
        res_c = (residual if residual.dtype == target_dtype else residual.to(target_dtype)).contiguous()
        w_c = (weight if weight.dtype == target_dtype else weight.to(target_dtype)).contiguous()
        H = x_c.shape[-1]
        N = x_c.numel() // H
        out = tp.empty_like(x_c)
        res_out = tp.empty_like(x_c)
        rc = _library().tp_gcu_fused_add_rms_norm(
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(res_out.data_ptr()),
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(res_c.data_ptr()),
            ctypes.c_void_p(w_c.data_ptr()),
            ctypes.c_int64(N),
            ctypes.c_int64(H),
            ctypes.c_int(_llm_dtype_code(x_c.dtype)),
            ctypes.c_float(eps),
        )
        if rc != 0:
            res_out = x_c + res_c
            out = F.rms_norm(res_out, (H,), weight=w_c, eps=eps)
        ctx.save_for_backward(res_out, w_c)
        ctx.eps = eps
        ctx.x_dtype = x.dtype
        ctx.res_dtype = residual.dtype
        ctx.w_dtype = weight.dtype
        return out, res_out

    @staticmethod
    def backward(ctx, grad_out: tp.Tensor, grad_res_out: tp.Tensor | None):
        res_out, w_c = ctx.saved_tensors
        H = res_out.shape[-1]
        go = (grad_out if grad_out.dtype == res_out.dtype else grad_out.to(res_out.dtype)).contiguous()
        rstd = (res_out.float().pow(2).mean(dim=-1) + ctx.eps).rsqrt()
        gx, gw = tp.ops.tp._fused_rms_norm_backward.default(
            go,
            res_out,
            [H],
            rstd,
            w_c,
            [ctx.needs_input_grad[0] or ctx.needs_input_grad[1], ctx.needs_input_grad[2]],
        )
        if grad_res_out is not None:
            gr = grad_res_out if grad_res_out.dtype == gx.dtype else grad_res_out.to(gx.dtype)
            gx = gx + gr
        gx_x = (gx if gx.dtype == ctx.x_dtype else gx.to(ctx.x_dtype)) if ctx.needs_input_grad[0] else None
        gx_res = (gx if gx.dtype == ctx.res_dtype else gx.to(ctx.res_dtype)) if ctx.needs_input_grad[1] else None
        gw_out = (gw if gw.dtype == ctx.w_dtype else gw.to(ctx.w_dtype)) if (gw is not None and ctx.needs_input_grad[2]) else None
        return gx_x, gx_res, gw_out, None


def fused_add_rms_norm(
    x: tp.Tensor, residual: tp.Tensor, weight: tp.Tensor, eps: float = 1e-6
) -> tuple[tp.Tensor, tp.Tensor]:
    """Fused residual add + RMSNorm returning ``(normed, updated_residual)``."""
    return _FusedAddRMSNormFn.apply(x, residual, weight, float(eps))


def _rope_launch(x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor, interleaved: bool) -> tp.Tensor:
    out = x.contiguous().clone()
    orig_shape = out.shape
    if out.dim() == 3:
        B, S, H, D = 1, orig_shape[0], orig_shape[1], orig_shape[2]
    elif out.dim() == 4:
        B, S, H, D = orig_shape[0], orig_shape[1], orig_shape[2], orig_shape[3]
    else:
        raise ValueError(f"fused_rope expects 3D [S, H, D] or 4D [B, S, H, D] input, got {orig_shape}")
    cos_c = cos.to(dtype=out.dtype).contiguous()
    sin_c = sin.to(dtype=out.dtype).contiguous()
    rot_dim = cos_c.shape[-1] * 2
    rc = _library().tp_gcu_fused_rope(
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(cos_c.data_ptr()),
        ctypes.c_void_p(sin_c.data_ptr()),
        ctypes.c_int64(B),
        ctypes.c_int64(S),
        ctypes.c_int64(H),
        ctypes.c_int64(D),
        ctypes.c_int64(rot_dim),
        ctypes.c_int(_llm_dtype_code(out.dtype)),
        ctypes.c_int(1 if interleaved else 0),
    )
    if rc != 0:
        # Pure device fallback if vendor RoPE rejected an unsupported shape/dtype.
        half = rot_dim // 2
        x4 = out.reshape(B, S, H, D)
        c = cos_c.reshape(1, S, 1, half)
        s = sin_c.reshape(1, S, 1, half)
        if not interleaved:
            x0 = x4[..., :half]
            x1 = x4[..., half:rot_dim]
            r0 = x0 * c - x1 * s
            r1 = x1 * c + x0 * s
            rot = tp.cat([r0, r1], dim=-1)
        else:
            x_pair = x4[..., :rot_dim].reshape(B, S, H, half, 2)
            x0, x1 = x_pair[..., 0], x_pair[..., 1]
            r0 = x0 * c - x1 * s
            r1 = x1 * c + x0 * s
            rot = tp.stack([r0, r1], dim=-1).reshape(B, S, H, rot_dim)
        if rot_dim < D:
            out = tp.cat([rot, x4[..., rot_dim:]], dim=-1).reshape(orig_shape)
        else:
            out = rot.reshape(orig_shape)
    return out


class _FusedRoPEFn(tp.autograd.Function):
    @staticmethod
    def forward(ctx, x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor, interleaved: bool):
        ctx.save_for_backward(cos, sin)
        ctx.interleaved = interleaved
        return _rope_launch(x, cos, sin, interleaved)

    @staticmethod
    def backward(ctx, grad_out: tp.Tensor):
        cos, sin = ctx.saved_tensors
        # Exact inverse rotation: R(theta)^T = R(-theta) = (cos, -sin).
        grad_x = _rope_launch(grad_out, cos, -sin, ctx.interleaved)
        return grad_x, None, None, None


def fused_rope(
    x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor, *, interleaved: bool = False
) -> tp.Tensor:
    """Fused rotary positional embedding on ``[S, H, D]`` or ``[B, S, H, D]`` with autograd."""
    return _FusedRoPEFn.apply(x, cos, sin, bool(interleaved))


class _FusedSwiGLUFn(tp.autograd.Function):
    @staticmethod
    def forward(ctx, x: tp.Tensor):
        x_c = x.contiguous()
        if x_c.shape[-1] % 2 != 0:
            raise ValueError(f"fused_swiglu requires even last dimension, got {x_c.shape[-1]}")
        H = x_c.shape[-1] // 2
        N = x_c.numel() // (2 * H)
        out_shape = (*x_c.shape[:-1], H)
        out = tp.empty(out_shape, dtype=x_c.dtype, device=x_c.device)
        rc = _library().tp_gcu_fused_swiglu(
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_int64(N),
            ctypes.c_int64(H),
            ctypes.c_int(_llm_dtype_code(x_c.dtype)),
        )
        if rc != 0:
            gate, up = x_c.chunk(2, dim=-1)
            out = F.silu(gate) * up
        ctx.save_for_backward(x_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: tp.Tensor):
        (x_c,) = ctx.saved_tensors
        gate, up = x_c.chunk(2, dim=-1)
        sig = tp.sigmoid(gate)
        silu_gate = gate * sig
        # d/d(gate) silu(gate) = sig * (1 + gate * (1 - sig))
        d_silu = sig * (1.0 + gate * (1.0 - sig))
        grad_gate = grad_out * up * d_silu
        grad_up = grad_out * silu_gate
        return tp.cat([grad_gate, grad_up], dim=-1)


def fused_swiglu(x: tp.Tensor) -> tp.Tensor:
    """Fused SwiGLU ``silu(x[..., :H]) * x[..., H:]`` on a ``[..., 2*H]`` tensor."""
    return _FusedSwiGLUFn.apply(x)


def fp8_quantize(
    x: tp.Tensor, scale: tp.Tensor | None = None, *, dtype=None
) -> tuple[tp.Tensor, tp.Tensor]:
    """Quantize a floating-point GCU tensor to FP8 (E4M3FN or E5M2)."""
    if dtype is None:
        dtype = tp.float8_e4m3fn
    x_c = x.contiguous()
    if scale is None:
        scale_t = tp.ones((1,), dtype=tp.float32, device=x_c.device)
    else:
        scale_t = scale.to(device=x_c.device, dtype=tp.float32).reshape(1).contiguous()
    out = tp.empty(x_c.shape, dtype=dtype, device=x_c.device)
    scale_out = tp.empty((1,), dtype=tp.float32, device=x_c.device)
    rc = _library().tp_gcu_fp8_quantize(
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(scale_out.data_ptr()),
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(scale_t.data_ptr()),
        ctypes.c_int64(x_c.numel()),
        ctypes.c_int(_llm_dtype_code(x_c.dtype)),
        ctypes.c_int(_llm_dtype_code(dtype)),
    )
    if rc != 0:
        out = (x_c.float() * scale_t).to(dtype)
        scale_out = x_c.float().abs().max().reshape(1)
    return out, scale_out


def fp8_dequantize(x: tp.Tensor, scale: tp.Tensor, *, dtype=None) -> tp.Tensor:
    """Dequantize an FP8 GCU tensor back to BF16/FP16/FP32."""
    if dtype is None:
        dtype = tp.bfloat16
    x_c = x.contiguous()
    scale_t = scale.to(device=x_c.device, dtype=tp.float32).reshape(1).contiguous()
    out = tp.empty(x_c.shape, dtype=dtype, device=x_c.device)
    rc = _library().tp_gcu_fp8_dequantize(
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(scale_t.data_ptr()),
        ctypes.c_int64(x_c.numel()),
        ctypes.c_int(_llm_dtype_code(x_c.dtype)),
        ctypes.c_int(_llm_dtype_code(dtype)),
    )
    if rc != 0:
        out = (x_c.to(tp.float32) * scale_t).to(dtype)
    return out
