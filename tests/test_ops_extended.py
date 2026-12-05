"""Extended operator families: conv, norm, losses, attention, math, stats, vision, foreach."""

from __future__ import annotations

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


def _close(gcu_out: tp.Tensor, cpu_out: tp.Tensor, atol: float = 2e-3, rtol: float = 1e-3):
    assert gcu_out.device.type == "gcu"
    assert gcu_out.shape == cpu_out.shape
    diff = (gcu_out.cpu().float() - cpu_out.float()).abs().max().item()
    scale = max(1.0, cpu_out.float().abs().max().item())
    assert diff <= atol + rtol * scale, f"max diff {diff} > tol {atol + rtol * scale}"


def test_conv2d_and_linear():
    tp.manual_seed(0)
    x_c = tp.randn(2, 8, 12, 12)
    w_c = tp.randn(16, 8, 3, 3)
    b_c = tp.randn(16)
    _close(
        F.conv2d(x_c.to("gcu"), w_c.to("gcu"), b_c.to("gcu"), padding=1),
        F.conv2d(x_c, w_c, b_c, padding=1),
        atol=5e-3,
    )
    lx_c = tp.randn(16, 32)
    lw_c = tp.randn(24, 32)
    lb_c = tp.randn(24)
    _close(
        F.linear(lx_c.to("gcu"), lw_c.to("gcu"), lb_c.to("gcu")),
        F.linear(lx_c, lw_c, lb_c),
        atol=5e-3,
    )


def test_conv2d_backward():
    tp.manual_seed(1)
    x_c = tp.randn(2, 4, 8, 8, requires_grad=True)
    w_c = tp.randn(6, 4, 3, 3, requires_grad=True)
    loss_c = F.conv2d(x_c, w_c, padding=1).pow(2).mean()
    loss_c.backward()

    x_g = x_c.detach().to("gcu").requires_grad_(True)
    w_g = w_c.detach().to("gcu").requires_grad_(True)
    loss_g = F.conv2d(x_g, w_g, padding=1).pow(2).mean()
    loss_g.backward()
    _close(x_g.grad, x_c.grad, atol=5e-3)
    _close(w_g.grad, w_c.grad, atol=5e-3)


def test_norm_attention_and_losses():
    tp.manual_seed(2)
    img_c = tp.randn(2, 8, 6, 6)
    gw_c = tp.randn(8)
    gb_c = tp.randn(8)
    _close(
        F.group_norm(img_c.to("gcu"), 4, gw_c.to("gcu"), gb_c.to("gcu")),
        F.group_norm(img_c, 4, gw_c, gb_c),
        atol=5e-3,
    )
    q_c = tp.randn(2, 4, 16, 16)
    k_c = tp.randn(2, 4, 16, 16)
    v_c = tp.randn(2, 4, 16, 16)
    _close(
        F.scaled_dot_product_attention(q_c.to("gcu"), k_c.to("gcu"), v_c.to("gcu")),
        F.scaled_dot_product_attention(q_c, k_c, v_c),
        atol=5e-3,
    )
    a_c = tp.randn(16, 16)
    t_c = tp.randn(16, 16)
    _close(F.mse_loss(a_c.to("gcu"), t_c.to("gcu")), F.mse_loss(a_c, t_c))
    _close(F.smooth_l1_loss(a_c.to("gcu"), t_c.to("gcu")), F.smooth_l1_loss(a_c, t_c))
    _close(F.huber_loss(a_c.to("gcu"), t_c.to("gcu")), F.huber_loss(a_c, t_c))


def test_activations_and_math_families():
    tp.manual_seed(3)
    x_c = tp.randn(16, 16)
    y_c = tp.randn(16, 16)
    x_g = x_c.to("gcu")
    y_g = y_c.to("gcu")

    _close(F.hardtanh(x_g), F.hardtanh(x_c))
    _close(F.glu(x_g, -1), F.glu(x_c, -1))
    _close(tp.erfc(x_g), tp.erfc(x_c))
    _close(tp.exp2(x_g), tp.exp2(x_c))
    _close(tp.hypot(x_g, y_g), tp.hypot(x_c, y_c))
    _close(tp.logaddexp(x_g, y_g), tp.logaddexp(x_c, y_c))
    _close(tp.lerp(x_g, y_g, 0.25), tp.lerp(x_c, y_c, 0.25))
    _close(tp.addcmul(x_g, y_g, x_g, value=0.5), tp.addcmul(x_c, y_c, x_c, value=0.5))

    b1_c = x_c > 0
    b2_c = y_c > 0
    assert tp.equal(tp.logical_and(b1_c.to("gcu"), b2_c.to("gcu")).cpu(), tp.logical_and(b1_c, b2_c))
    assert tp.equal(tp.logical_or(b1_c.to("gcu"), b2_c.to("gcu")).cpu(), tp.logical_or(b1_c, b2_c))
    assert tp.equal(tp.logical_not(b1_c.to("gcu")).cpu(), tp.logical_not(b1_c))

    i1_c = tp.tensor([3, 5, 7, 15], dtype=tp.int32)
    i2_c = tp.tensor([6, 3, 2, 9], dtype=tp.int32)
    assert tp.equal(tp.bitwise_and(i1_c.to("gcu"), i2_c.to("gcu")).cpu(), tp.bitwise_and(i1_c, i2_c))
    assert tp.equal(tp.bitwise_or(i1_c.to("gcu"), i2_c.to("gcu")).cpu(), tp.bitwise_or(i1_c, i2_c))
    assert tp.equal(tp.bitwise_xor(i1_c.to("gcu"), i2_c.to("gcu")).cpu(), tp.bitwise_xor(i1_c, i2_c))


def test_stats_vision_indexing_and_foreach():
    tp.manual_seed(4)
    x_c = tp.randn(8, 16)
    x_g = x_c.to("gcu")
    _close(x_g.var(dim=1), x_c.var(dim=1))
    _close(x_g.std(dim=1), x_c.std(dim=1))
    _close(tp.linalg.vector_norm(x_g, ord=2.0, dim=1), tp.linalg.vector_norm(x_c, ord=2.0, dim=1))
    assert bool((x_g > 0).any().item()) == bool((x_c > 0).any().item())
    assert bool((x_g > -100).all().item()) is True

    img_c = tp.randn(2, 4, 8, 8)
    img_g = img_c.to("gcu")
    _close(F.adaptive_avg_pool2d(img_g, (4, 4)), F.adaptive_avg_pool2d(img_c, (4, 4)))
    _close(
        F.interpolate(img_g, size=(16, 16), mode="bilinear", align_corners=False),
        F.interpolate(img_c, size=(16, 16), mode="bilinear", align_corners=False),
    )

    sq_c = tp.randn(8, 8)
    _close(tp.tril(sq_c.to("gcu")), tp.tril(sq_c))
    _close(tp.triu(sq_c.to("gcu")), tp.triu(sq_c))
    _close(tp.eye(6, device="gcu"), tp.eye(6))
    _close(tp.linspace(0.0, 1.0, 16, device="gcu"), tp.linspace(0.0, 1.0, 16))

    a_c = tp.randn(4, 4)
    b_c = tp.randn(4, 4)
    out = tp._foreach_add([a_c.to("gcu")], [b_c.to("gcu")])
    _close(out[0], a_c + b_c)
