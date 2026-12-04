"""Ecosystem layers: AMP, fused helpers, overrides and source rewriting."""

from __future__ import annotations

import pytest

import tensorplay as tp

from tensorplay_gcu.gcu import efficient
from tensorplay_gcu.gcu.amp import GradScaler, autocast, is_autocast_available
from tensorplay_gcu.gcu.overrides import __all__ as overrides_exports
from tensorplay_gcu.transfer_to_gcu import transfer_to_gcu


def test_autocast_available():
    assert is_autocast_available()


def test_autocast_block():
    x = tp.randn(4, 4, device="gcu")
    with autocast(dtype=tp.float16):
        y = x @ x.T
    with autocast(enabled=False):
        z = x @ x.T
    assert y.shape == z.shape


def test_grad_scaler_state():
    scaler = GradScaler(init_scale=128.0)
    assert scaler.get_scale() == 128.0
    state = scaler.state_dict()
    scaler.load_state_dict(state)
    assert scaler.state_dict()["scale"] == 128.0


def test_grad_scaler_scale_unscale():
    scaler = GradScaler(init_scale=4.0)
    loss = tp.ones(2, device="gcu").sum()
    scaled = scaler.scale(loss)
    assert float(scaled.item()) == pytest.approx(8.0)


def test_fused_helpers():
    a = tp.ones(4, device="gcu")
    b = tp.ones(4, device="gcu") * 2
    c = tp.ones(4, device="gcu") * 3
    assert float(efficient.fused_add_mul(a, b, c).sum().item()) == pytest.approx(28.0)
    assert float(efficient.fused_bias_relu(a, b).sum().item()) == pytest.approx(12.0)
    weight = tp.ones((3, 4), device="gcu")
    input_ = tp.ones((2, 4), device="gcu")
    assert efficient.fused_linear_relu(input_, weight).shape == (2, 3)


def test_overrides_exports():
    assert overrides_exports


def test_transfer_to_gcu():
    source = (
        "import tensorplay as tp\n"
        "x = tp.ones(3, device='cuda')\n"
        "y = tp.ones(3).cuda()\n"
        "z = tp.ones(3, device='cuda:1')\n"
        "w = tp.load('model.pt', map_location='cuda')\n"
    )
    rewritten = transfer_to_gcu(source)
    assert "device='gcu'" in rewritten
    assert ".gcu()" in rewritten
    assert "device='gcu:1'" in rewritten
    assert "map_location='gcu'" in rewritten
    assert "import tensorplay_gcu" in rewritten


def test_inductor_backend_registration():
    from tensorplay_gcu.gcu.inductor import register_backend

    assert register_backend() in (True, False)


def test_autocast_utils_state():
    from tensorplay_gcu.gcu import autocast_utils

    assert tp.float16 in autocast_utils.get_amp_supported_dtype()
    autocast_utils.set_autocast_enabled(True)
    try:
        assert autocast_utils.is_autocast_enabled()
        autocast_utils.set_autocast_dtype(tp.bfloat16)
        assert autocast_utils.get_autocast_dtype() == tp.bfloat16
    finally:
        autocast_utils.set_autocast_enabled(False)
        autocast_utils.set_autocast_dtype(tp.float16)


def test_amp_availability_helper():
    from tensorplay_gcu.gcu.amp import common

    assert common.amp_definitely_not_available() is False


def test_debug_scopes():
    from tensorplay_gcu.gcu import debug

    state = debug.OpDebugCtx.print_current_state()
    assert "dump_op_name=" in state
    with debug.OpDebugCtx():
        (tp.ones(2, device="gcu") + 1).sum()
    context = debug.OpDebugCtx(enable_dump_op_name=False, enable_op_check=True)
    with context:
        (tp.ones(2, device="gcu") * 2).sum()
    assert debug.get_pre_func() is not None
    assert debug.get_post_func() is not None


def test_trace_ranges():
    from tensorplay_gcu.gcu import topstx

    handle = topstx.range_push("outer")
    assert handle == 0
    mark_handle = topstx.range_start("async")
    topstx.range_end(mark_handle)
    topstx.range_pop()
    topstx.mark("instant")
    with topstx.range("block"):
        pass


def test_tunable_reports_no_tuning():
    from tensorplay_gcu.gcu import tunable

    assert tunable.is_enabled() is False
    assert tunable.tuning_is_enabled() is False
    with pytest.warns(UserWarning):
        tunable.enable()
    assert tunable.get_max_tuning_duration() == 0
    assert tunable.write_file() is False
