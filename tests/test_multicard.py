"""Multi-card placement, peer copies and ECCL collectives."""

from __future__ import annotations

import pytest

import tensorplay as tp

from tensorplay_gcu.distributed import ProcessGroupECCL


def _world_size() -> int:
    world = tp.gcu.device_count()
    if world < 2:
        pytest.skip("multi-card paths need at least two devices")
    return world


def test_per_device_allocation():
    world = _world_size()
    tensors = [tp.ones(5, device=f"gcu:{i}") * (i + 1) for i in range(world)]
    for index, tensor in enumerate(tensors):
        assert tensor.device.index == index
        assert float(tensor.sum().item()) == pytest.approx(5.0 * (index + 1))


def test_cross_device_copy():
    _world_size()
    source = tp.ones(7, device="gcu:0")
    moved = source.to("gcu:1")
    assert moved.device.index == 1
    assert float(moved.sum().item()) == pytest.approx(7.0)
    assert tp.allclose(moved.cpu(), source.cpu())


def test_peer_access():
    _world_size()
    assert tp.gcu.can_device_access_peer(0, 1)
    tp.gcu.enable_peer_access(0, 1)


def _groups(world_size):
    return [ProcessGroupECCL(None, rank, world_size) for rank in range(world_size)]


def test_allreduce():
    world = _world_size()
    originals = [tp.ones(3, device=f"gcu:{i}") * (i + 1) for i in range(world)]
    results = [tensor.clone() for tensor in originals]
    for rank, group in enumerate(_groups(world)):
        view = list(originals)
        view[rank] = results[rank]
        group.allreduce(view)
    expected = sum(range(1, world + 1)) * 3.0
    assert all(float(t.sum().item()) == pytest.approx(expected) for t in results)


def test_allreduce_average():
    world = _world_size()
    originals = [tp.ones(3, device=f"gcu:{i}") * (i + 1) for i in range(world)]
    results = [tensor.clone() for tensor in originals]
    for rank, group in enumerate(_groups(world)):
        view = list(originals)
        view[rank] = results[rank]
        group.allreduce(view, average=True)
    expected = sum(range(1, world + 1)) * 3.0 / world
    assert all(float(t.sum().item()) == pytest.approx(expected) for t in results)


def test_broadcast():
    world = _world_size()
    tensors = [tp.ones(4, device=f"gcu:{i}") * (i + 1) for i in range(world)]
    for group in _groups(world):
        group.broadcast(tensors, root=0)
    assert all(float(t.sum().item()) == pytest.approx(4.0) for t in tensors)


def test_allgather():
    world = _world_size()
    chunk = 2
    inputs = [tp.full((chunk,), float(i), device=f"gcu:{i}") for i in range(world)]
    outputs = [tp.zeros((world * chunk,), device=f"gcu:{i}") for i in range(world)]
    for rank, group in enumerate(_groups(world)):
        group.allgather(outputs[rank], inputs[rank], tensors=inputs)
    expected = [float(i) for i in range(world) for _ in range(chunk)]
    for output in outputs:
        assert output.tolist() == pytest.approx(expected)


def test_eccl_communicator_single_rank():
    """A store-backed group joins a real communicator and runs collectives."""
    from tensorplay.distributed import HashStore

    from tensorplay_gcu.distributed import is_available

    if not is_available():
        pytest.skip("the communication library is not installed")

    group = ProcessGroupECCL(HashStore(), 0, 1)
    try:
        group.barrier()

        reduced = tp.ones(4, device="gcu")
        group.allreduce(reduced)
        assert tp.allclose(reduced.cpu(), tp.ones(4))

        averaged = tp.full((3,), 6.0, device="gcu")
        group.allreduce(averaged, average=True)
        assert tp.allclose(averaged.cpu(), tp.full((3,), 6.0))

        source = tp.tensor([1.0, 2.0, 3.0], device="gcu")
        gathered = tp.empty(3, device="gcu")
        group.allgather(gathered, source)
        assert tp.allclose(gathered.cpu(), source.cpu())

        broadcast = tp.tensor([7.0, 8.0], device="gcu")
        group.broadcast(broadcast, root=0)
        assert tp.allclose(broadcast.cpu(), tp.tensor([7.0, 8.0]))
    finally:
        del group
