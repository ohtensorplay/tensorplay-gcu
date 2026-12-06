"""Custom operators on the GCU device.

The Python half is exercised end to end on the simulated device: declaration,
per-device kernel selection, fake kernels, autograd and autocast.
"""

from __future__ import annotations

import pytest

import tensorplay as tp

from tensorplay_gcu import library as gcu_library


def test_portable_body_runs_on_gcu():
    @gcu_library.custom_op("tpgcu_test::portable_scale", mutates_args=())
    def scale(x: tp.Tensor, factor: float) -> tp.Tensor:
        return x * factor

    x = tp.ones((2, 3), device="gcu")
    out = scale(x, 2.5)

    assert out.device.type == "gcu"
    assert tuple(out.shape) == (2, 3)
    assert tp.allclose(out.cpu(), tp.full((2, 3), 2.5))


def test_gcu_kernel_overrides_portable_body():
    @gcu_library.custom_op("tpgcu_test::overridden", mutates_args=())
    def overridden(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    seen = []

    @gcu_library.register_kernel("tpgcu_test::overridden")
    def _gcu(x):
        seen.append(x.device.type)
        return x + 10

    out = overridden(tp.ones(3, device="gcu"))
    assert seen == ["gcu"]
    assert float(out.sum().item()) == 33.0

    # The device-agnostic body still serves the host.
    assert tp.allclose(overridden(tp.ones(3)), tp.full((3,), 2.0))


def test_gcu_op_is_device_only():
    @gcu_library.gcu_op("tpgcu_test::gcu_only", mutates_args=())
    def gcu_only(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    out = gcu_only(tp.ones(2, device="gcu"))
    assert float(out.sum().item()) == 4.0

    with pytest.raises(NotImplementedError):
        gcu_only(tp.ones(2))


def test_register_kernel_defaults_to_gcu():
    @gcu_library.custom_op("tpgcu_test::default_device", mutates_args=())
    def op(x: tp.Tensor) -> tp.Tensor:
        return x + 100

    seen = []

    @gcu_library.register_kernel(op)
    def _gcu(x):
        seen.append(x.device.type)
        return x + 1

    assert float(op(tp.ones(1, device="gcu")).sum().item()) == 2.0
    assert seen == ["gcu"]


def test_register_kernel_accepts_every_slot_spelling():
    @gcu_library.custom_op("tpgcu_test::aliases", mutates_args=())
    def op(x: tp.Tensor) -> tp.Tensor:
        return x

    for alias in ("gcu", "privateuseone", "PrivateUse1"):
        @gcu_library.register_kernel(op, device_types=alias)
        def _kernel(x):
            return x * 2

    out = op(tp.ones(2, device="gcu"))
    assert float(out.sum().item()) == 4.0


def test_normalize_device_types():
    assert gcu_library.normalize_device_types("gcu") == "PrivateUse1"
    assert gcu_library.normalize_device_types("GCU") == "PrivateUse1"
    assert gcu_library.normalize_device_types("privateuseone") == "PrivateUse1"
    assert gcu_library.normalize_device_types("cpu") == "cpu"
    assert gcu_library.normalize_device_types(["gcu", "cpu"]) == [
        "PrivateUse1",
        "cpu",
    ]
    assert gcu_library.normalize_device_types(None) is None


def test_is_gcu_device():
    assert gcu_library.is_gcu_device("gcu")
    assert gcu_library.is_gcu_device("gcu:1")
    assert gcu_library.is_gcu_device("PrivateUse1")
    assert gcu_library.is_gcu_device(tp.device("gcu:0"))
    assert not gcu_library.is_gcu_device("cpu")
    assert not gcu_library.is_gcu_device(None)


def test_register_fake():
    @gcu_library.custom_op("tpgcu_test::fake", mutates_args=())
    def op(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    fake = lambda x: x.new_empty(x.shape)  # noqa: E731
    gcu_library.register_fake(op, fake)

    assert op._fake_fn is fake


def test_register_autograd():
    @gcu_library.custom_op("tpgcu_test::square", mutates_args=())
    def square(x: tp.Tensor) -> tp.Tensor:
        return x * x

    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return 2 * x * grad

    gcu_library.register_autograd(
        "tpgcu_test::square",
        backward,
        setup_context=lambda ctx, inputs, output: ctx.save_for_backward(*inputs),
    )

    x = tp.ones(4, device="gcu")
    x.requires_grad_(True)
    square(x).sum().backward()

    assert x.grad is not None
    assert tp.allclose(x.grad.cpu(), tp.full((4,), 2.0))


def test_register_autocast_keys_by_runtime_device_name():
    @gcu_library.gcu_op("tpgcu_test::amp", mutates_args=())
    def op(x: tp.Tensor) -> tp.Tensor:
        return x * 2

    gcu_library.register_autocast(op, tp.float16)

    # Both the runtime device type and the slot spelling must match, because
    # TensorPlay resolves custom-op autocast rules from the tensor's device.
    assert op._autocast_rules["gcu"] == tp.float16
    assert op._autocast_rules["privateuseone"] == tp.float16


def test_get_kernel_returns_the_registered_callable():
    @gcu_library.custom_op("tpgcu_test::lookup", mutates_args=())
    def op(x: tp.Tensor) -> tp.Tensor:
        return x

    @gcu_library.register_kernel(op)
    def _gcu(x):
        return x * 3

    assert gcu_library.get_kernel(op) is _gcu
    assert gcu_library.get_kernel(op, "PrivateUse1") is _gcu


def test_invalid_declarations_are_rejected():
    with pytest.raises(ValueError):
        gcu_library.custom_op("missing_namespace")(lambda x: x)

    with pytest.raises(TypeError):
        gcu_library.custom_op(
            "tpgcu_test::bad_mutation", mutates_args="x"
        )(lambda x: x)


def test_register_kernel_rejects_non_callable():
    @gcu_library.custom_op("tpgcu_test::non_callable", mutates_args=())
    def op(x: tp.Tensor) -> tp.Tensor:
        return x

    with pytest.raises(TypeError):
        gcu_library.register_kernel(op, 42)
