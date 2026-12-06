"""Fused operator helpers implemented on the device kernels."""

from . import op
from .op import (
    fp8_dequantize,
    fp8_quantize,
    fused_add_mul,
    fused_add_rms_norm,
    fused_bias_relu,
    fused_linear_relu,
    fused_rms_norm,
    fused_rope,
    fused_swiglu,
)

__all__ = [
    "op",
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
