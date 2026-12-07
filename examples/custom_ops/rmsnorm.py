"""Fused RMSNorm as a GCU custom operator.

This example shows the complete path:

* a portable reference body, so the operator also runs where the GCU kernel
  is not available;
* a GCU kernel that calls a compiled C entry point;
* a fake kernel for shape propagation;
* an autograd formula checked against finite differences.

Run it as a script after ``tensorplay_gcu.load()``::

    python examples/custom_ops/rmsnorm.py
"""

from __future__ import annotations

import ctypes
import pathlib

import tensorplay as tp
from tensorplay_gcu import library, native

__all__ = ["rmsnorm"]

EPS = 1e-6
_SOURCE = pathlib.Path(__file__).with_name("rmsnorm_gcu.cpp")
_LIBRARY = None
_KERNEL = None


def _kernel():
    """Compile the C kernel once and bind its exported symbol."""

    global _LIBRARY, _KERNEL
    if _KERNEL is None:
        _LIBRARY = native.load("acme_gcu_rmsnorm", [str(_SOURCE)])
        _KERNEL = native.function(
            _LIBRARY,
            "acme_rmsnorm_f32",
            [
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # rstd
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # weight
                ctypes.c_int64,   # rows
                ctypes.c_int64,   # cols
                ctypes.c_float,   # eps
            ],
            ctypes.c_int,
        )
    return _KERNEL


def _reference(x: tp.Tensor, weight: tp.Tensor, eps: float) -> tp.Tensor:
    """Portable body: the same formula with TensorPlay ops."""

    rms = (x * x).mean(dim=-1, keepdim=True)
    return x * weight / tp.sqrt(rms + eps)


def _validate(x: tp.Tensor, weight: tp.Tensor) -> None:
    if len(x.shape) < 1:
        raise ValueError("rmsnorm expects an input with at least one dimension")
    if len(weight.shape) != 1:
        raise ValueError(
            f"rmsnorm expects a 1-D weight, got shape {tuple(weight.shape)}"
        )
    if weight.device != x.device:
        raise ValueError(
            "rmsnorm expects input and weight on the same device: "
            f"{x.device} != {weight.device}"
        )
    if weight.numel() != x.shape[-1]:
        raise ValueError(
            "rmsnorm weight length must match the last input dimension: "
            f"{weight.numel()} != {x.shape[-1]}"
        )


@library.custom_op("acme::rmsnorm", mutates_args=())
def rmsnorm(
    x: tp.Tensor, weight: tp.Tensor, eps: float = EPS, /
) -> tp.Tensor:
    """RMSNorm over the last dimension, with an explicit weight.

    ``eps`` stays positional so the registered backward always receives it;
    the operator's setup hook only sees positional arguments.
    """

    _validate(x, weight)
    return _reference(x, weight, eps)


@library.register_kernel("acme::rmsnorm")
def _rmsnorm_gcu(
    x: tp.Tensor, weight: tp.Tensor, eps: float = EPS, /
) -> tp.Tensor:
    _validate(x, weight)

    # Dtypes and layouts the kernel does not handle keep the portable body.
    if not library.is_gcu_device(x.device) or x.dtype != tp.float32:
        return _reference(x, weight, eps)
    if weight.dtype != tp.float32:
        return _reference(x, weight, eps)

    xc = x.contiguous()
    wc = weight.contiguous()
    cols = xc.shape[-1]
    rows = xc.numel() // cols
    out = tp.empty_like(xc)
    rstd = tp.empty(rows, device=xc.device, dtype=tp.float32)
    rc = _kernel()(
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(rstd.data_ptr()),
        ctypes.c_void_p(xc.data_ptr()),
        ctypes.c_void_p(wc.data_ptr()),
        ctypes.c_int64(rows),
        ctypes.c_int64(cols),
        ctypes.c_float(float(eps)),
    )
    if rc != 0:
        # Never return a partially written buffer; fall back on failure.
        return _reference(x, weight, eps)
    return out


@library.register_fake("acme::rmsnorm")
def _rmsnorm_meta(x: tp.Tensor, weight: tp.Tensor, eps: float = EPS) -> tp.Tensor:
    _validate(x, weight)
    return x.new_empty(x.shape)


def _setup_context(ctx, inputs, output) -> None:
    x, weight = inputs[0], inputs[1]
    ctx.save_for_backward(x, weight)
    ctx.eps = inputs[2] if len(inputs) > 2 else EPS
    ctx.n_inputs = len(inputs)


def _backward(ctx, grad: tp.Tensor):
    x, weight = ctx.saved_tensors
    eps = getattr(ctx, "eps", EPS)
    cols = x.shape[-1]

    rms = (x * x).mean(dim=-1, keepdim=True)
    rstd = 1.0 / tp.sqrt(rms + eps)
    normalized = x * rstd * weight

    # dL/dx = rstd * w * g - (rstd^2 / n) * x * sum(y * g)
    gx = rstd * weight * grad
    gx = gx - (rstd * rstd / cols) * x * (normalized * grad).sum(
        dim=-1, keepdim=True
    )
    # dL/dw = sum over every leading dimension of (x * rstd * g)
    gw = (x * rstd * grad).reshape(-1, cols).sum(dim=0)
    # ``eps`` is a float; a positional call contributes one trailing None.
    extra = max(0, getattr(ctx, "n_inputs", 2) - 2)
    return (gx, gw, *([None] * extra))


library.register_autograd(
    "acme::rmsnorm",
    _backward,
    setup_context=_setup_context,
)


def main() -> None:
    import tensorplay_gcu

    tensorplay_gcu.load()

    x = tp.randn(8, 512, device="gcu", dtype=tp.float32)
    weight = tp.ones(512, device="gcu", dtype=tp.float32)
    x.requires_grad_(True)
    weight.requires_grad_(True)

    y = rmsnorm(x, weight)
    y.sum().backward()

    expected = _reference(x.detach(), weight.detach(), EPS)
    if not tp.allclose(y.detach().cpu(), expected.cpu(), atol=1e-5, rtol=1e-4):
        raise SystemExit("forward output does not match the reference body")

    from tensorplay.autograd import gradcheck

    ok = gradcheck(
        lambda a, w: rmsnorm(a, w),
        (x.detach().to(dtype=tp.float64).clone().requires_grad_(True),
         weight.detach().to(dtype=tp.float64).clone().requires_grad_(True)),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    if not ok:
        raise SystemExit("gradcheck rejected the registered backward")
    print("acme::rmsnorm: forward and backward checks passed")


if __name__ == "__main__":
    main()
