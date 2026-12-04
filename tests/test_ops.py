"""Operator families: elementwise, reductions, BLAS, normalization, autograd."""

from __future__ import annotations

import math

import pytest

import tensorplay as tp


def test_elementwise():
    x = tp.tensor([1.0, 2.0, 3.0], device="gcu")
    y = tp.tensor([4.0, 5.0, 6.0], device="gcu")
    assert tp.allclose((x + y).cpu(), tp.tensor([5.0, 7.0, 9.0]))
    assert tp.allclose((x * y).cpu(), tp.tensor([4.0, 10.0, 18.0]))
    assert tp.allclose((y / x).cpu(), tp.tensor([4.0, 2.5, 2.0]))
    assert tp.allclose(x.exp().cpu(), tp.tensor([math.exp(v) for v in (1.0, 2.0, 3.0)]))
    assert tp.allclose(x.relu().cpu(), x.cpu())


def test_unary_family():
    x = tp.tensor([0.25, 0.5, 1.0], device="gcu")
    for name in ("sqrt", "rsqrt", "log", "sigmoid", "tanh", "sin", "cos"):
        result = getattr(x, name)()
        assert result.device.type == "gcu"
        assert result.shape == x.shape


def test_broadcast_binary():
    a = tp.ones((3, 4), device="gcu")
    b = tp.arange(4, dtype=tp.float32, device="gcu")
    out = a + b
    assert out.shape == (3, 4)
    assert tp.allclose(out[0].cpu(), tp.tensor([1.0, 2.0, 3.0, 4.0]))


def test_reductions():
    x = tp.tensor([[1.0, 2.0], [3.0, 4.0]], device="gcu")
    assert float(x.sum().item()) == pytest.approx(10.0)
    assert float(x.mean().item()) == pytest.approx(2.5)
    assert float(x.max().item()) == pytest.approx(4.0)
    assert float(x.min().item()) == pytest.approx(1.0)
    assert tp.allclose(x.sum(dim=0).cpu(), tp.tensor([4.0, 6.0]))
    assert tp.allclose(x.sum(dim=1, keepdim=True).cpu(), tp.tensor([[3.0], [7.0]]))


def test_matmul_and_bmm():
    x = tp.randn(4, 5, device="gcu")
    w = tp.randn(5, 3, device="gcu")
    assert tp.allclose((x @ w).cpu(), x.cpu() @ w.cpu(), atol=1e-4)
    batch = tp.randn(2, 3, 4, device="gcu")
    other = tp.randn(2, 4, 5, device="gcu")
    assert tp.allclose(tp.bmm(batch, other).cpu(), tp.bmm(batch.cpu(), other.cpu()), atol=1e-4)


def test_softmax_and_layer_norm():
    x = tp.randn(4, 6, device="gcu")
    soft = tp.softmax(x, dim=-1)
    assert tp.allclose(soft.sum(dim=-1).cpu(), tp.ones(4), atol=1e-5)
    normalized = tp.nn.functional.layer_norm(x, (6,))
    assert normalized.shape == x.shape
    assert float(normalized.mean().abs().item()) < 1e-4


def test_cast_and_item():
    x = tp.tensor([1, 2, 3], dtype=tp.int64, device="gcu")
    assert x.to(tp.float32).dtype == tp.float32
    assert int(x[1].item()) == 2


def test_backward():
    x = tp.randn(4, 5, device="gcu", requires_grad=True)
    loss = (x @ x.T).relu().sum()
    loss.backward()
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert float(x.grad.abs().sum().item()) > 0.0


def test_op_count_grows():
    before = tp.gcu.op_count()
    a = tp.ones(64, device="gcu")
    b = tp.ones(64, device="gcu")
    (a + b).sum()
    assert tp.gcu.op_count() > before
    assert isinstance(tp.gcu.op_dump(), str)


def test_training_step():
    model = tp.nn.Linear(4, 2).to("gcu")
    optimizer = tp.optim.SGD(model.parameters(), lr=0.1)
    inputs = tp.randn(8, 4, device="gcu")
    target = tp.randn(8, 2, device="gcu")
    loss = (model(inputs) - target).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert all(p.device.type == "gcu" for p in model.parameters())
