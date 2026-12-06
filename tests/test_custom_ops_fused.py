"""End-to-end checks for a fused custom operator.

The shipped RMSNorm example is loaded by file path.  Its portable body and
registered backward are checked on the host, so the tests do not need to
compile the native half.  A second operator in this file verifies that the
GCU kernel wins dispatch on a device tensor.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

import tensorplay as tp

from tensorplay_gcu import library

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_EXAMPLE = _ROOT / "examples" / "custom_ops" / "rmsnorm.py"

_spec = importlib.util.spec_from_file_location("_acme_rmsnorm", _EXAMPLE)
_example = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_example)

rmsnorm = _example.rmsnorm


def _reference(x, weight, eps):
    rms = (x * x).mean(dim=-1, keepdim=True)
    return x * weight / tp.sqrt(rms + eps)


def test_forward_matches_explicit_formula():
    x = tp.randn(6, 128, dtype=tp.float64)
    weight = tp.randn(128, dtype=tp.float64) + 1.0

    out = rmsnorm(x, weight)
    expected = _reference(x, weight, 1e-6)

    assert tuple(out.shape) == (6, 128)
    assert tp.allclose(out, expected, atol=1e-10, rtol=1e-10)


def test_registered_backward_passes_gradcheck():
    from tensorplay.autograd import gradcheck

    x = tp.randn(2, 16, dtype=tp.float64)
    weight = tp.randn(16, dtype=tp.float64) + 1.0
    x.requires_grad_(True)
    weight.requires_grad_(True)

    assert gradcheck(
        lambda a, w: rmsnorm(a, w),
        (x, weight),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_weight_length_is_validated():
    x = tp.randn(2, 8, dtype=tp.float64)
    weight = tp.ones(4, dtype=tp.float64)

    with pytest.raises(ValueError, match="weight length"):
        rmsnorm(x, weight)


def test_device_mismatch_is_validated():
    x = tp.randn(2, 8)
    weight = tp.ones(8, device="gcu")

    with pytest.raises(ValueError, match="same device"):
        rmsnorm(x, weight)


def test_device_kernel_wins_dispatch():
    @library.custom_op("tpgcu_test::dispatch_body", mutates_args=())
    def op(x: tp.Tensor, weight: tp.Tensor) -> tp.Tensor:
        return _reference(x, weight, 1e-6)

    seen = []

    @library.register_kernel(op)
    def _gcu(x, weight):
        seen.append(x.device.type)
        return _reference(x, weight, 1e-6)

    x = tp.randn(4, 32, device="gcu")
    weight = tp.ones(32, device="gcu")
    out = op(x, weight)

    assert seen == ["gcu"]
    assert out.device.type == "gcu"
    assert tp.allclose(out.cpu(), _reference(x, weight, 1e-6).cpu())


def test_gcu_only_operator_rejects_the_host():
    @library.gcu_op("tpgcu_test::fused_only", mutates_args=())
    def fused_only(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    with pytest.raises(NotImplementedError):
        fused_only(tp.ones(2))
