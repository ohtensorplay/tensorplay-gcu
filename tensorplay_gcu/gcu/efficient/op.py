"""Compositions that map onto a single device launch where possible."""

from __future__ import annotations

import tensorplay as tp

__all__ = ["fused_add_mul", "fused_bias_relu", "fused_linear_relu"]


def fused_add_mul(a, b, c):
    """``a + b * c`` using a single affine elementwise pass."""
    return a.addcmul(b, c)


def fused_bias_relu(input, bias):
    """Add a broadcast bias and apply rectification."""
    return (input + bias).relu()


def fused_linear_relu(input, weight, bias=None):
    """Linear transformation followed by rectification."""
    result = tp.nn.functional.linear(input, weight, bias)
    return result.relu()
