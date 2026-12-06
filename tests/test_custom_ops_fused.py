"""End-to-end checks for a fused custom operator.

The operator under test is the shipped RMSNorm example, loaded by file path.  The checks run the registered kernel selection, the portable fallback,
shape validation and the registered backward on the simulated device.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

import tensorplay as tp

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
    x = tp.randn(6, 128, device="gcu", dtype=tp.float64)
    weight = tp.randn(128, device="gcu", dtype=tp.float64) + 1.0

    out = rmsnorm(x, weight)
    expected = _reference(x, weight, 1e-6)

    assert out.device.type == "gcu"
    assert tuple(out.shape) == (6, 128)
    assert tp.allclose(out.cpu(), expected.cpu(), atol=1e-10, rtol=1e-10)


def test_portable_body_serves_the_host():
    x = tp.randn(3, 32, dtype=tp.float64)
    weight = tp.randn(32, dtype=tp.float64) + 1.0

    out = rmsnorm(x, weight)
    expected = _reference(x, weight, 1e-6)

    assert tp.allclose(out, expected, atol=1e-10, rtol=1e-10)


def test_registered_backward_passes_gradcheck():
    from tensorplay.autograd import gradcheck

    x = tp.randn(2, 16, device="gcu", dtype=tp.float64)
    weight = tp.randn(16, device="gcu", dtype=tp.float64) + 1.0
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
    x = tp.randn(2, 8, device="gcu", dtype=tp.float64)
    weight = tp.ones(4, device="gcu", dtype=tp.float64)

    with pytest.raises(ValueError, match="weight length"):
        rmsnorm(x, weight)


def test_non_gcu_without_a_body_raises():
    @_example.library.gcu_op("tpgcu_test::fused_only", mutates_args=())
    def fused_only(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    with pytest.raises(NotImplementedError):
        fused_only(tp.ones(2))
