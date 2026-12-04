"""Device discovery, placement and memory accounting."""

from __future__ import annotations

import pytest

import tensorplay as tp


def test_device_count(device_count):
    assert device_count >= 1
    assert tp.gcu.is_available()
    assert tp.gcu.is_initialized()


def test_placement_and_current_device():
    with tp.gcu.device(1):
        assert tp.gcu.current_device() == 1
        tensor = tp.ones(4)
        assert tensor.device.type == "gcu"
        assert tensor.device.index == 1
        explicit = tp.ones(4, device="gcu:1")
        assert explicit.device.index == 1
    assert tp.gcu.current_device() == 0


def test_set_device_roundtrip():
    previous = tp.gcu.current_device()
    try:
        tp.gcu.set_device(2)
        assert tp.gcu.current_device() == 2
    finally:
        tp.gcu.set_device(previous)


def test_memory_stats():
    tensor = tp.ones(1024, device="gcu")
    stats = tp.gcu.memory_stats()
    assert stats["allocated_bytes"] >= tensor.numel() * 4
    assert stats["reserved_bytes"] >= stats["allocated_bytes"]
    assert stats["peak_allocated_bytes"] >= stats["allocated_bytes"]
    free, total = tp.gcu.mem_get_info()
    assert total > 0 and free <= total
    del tensor
    tp.gcu.empty_cache()


def test_synchronize():
    tp.gcu.synchronize()
    tp.gcu.synchronize(1)


def test_bf16_flag():
    assert tp.gcu.is_bf16_supported() in (True, False)


def test_peer_access(device_count):
    if device_count < 2:
        pytest.skip("a peer needs at least two devices")
    assert tp.gcu.can_device_access_peer(0, 1)
    tp.gcu.enable_peer_access(0, 1)
