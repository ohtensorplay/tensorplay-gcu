"""Device discovery, placement and memory accounting."""

from __future__ import annotations

import pytest

import tensorplay as tp


def test_device_count(device_count):
    assert device_count >= 1
    assert tp.gcu.is_available()
    assert tp.gcu.is_initialized()


def _other_device() -> int:
    if tp.gcu.device_count() < 2:
        pytest.skip("device switching needs at least two devices")
    return (tp.gcu.current_device() + 1) % tp.gcu.device_count()


def test_placement_and_current_device():
    index = _other_device()
    with tp.gcu.device(index):
        assert tp.gcu.current_device() == index
        tensor = tp.ones(4)
        assert tensor.device.type == "gcu"
        assert tensor.device.index == index
        explicit = tp.ones(4, device=f"gcu:{index}")
        assert explicit.device.index == index
    assert tp.gcu.current_device() == 0


def test_set_device_roundtrip():
    previous = tp.gcu.current_device()
    index = _other_device()
    try:
        tp.gcu.set_device(index)
        assert tp.gcu.current_device() == index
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
    if tp.gcu.device_count() >= 2:
        tp.gcu.synchronize(_other_device())


def test_bf16_flag():
    assert tp.gcu.is_bf16_supported() in (True, False)


def test_device_properties():
    properties = tp.gcu.get_device_properties()
    assert properties.name
    assert properties.total_memory > 0
    assert properties.multi_processor_count >= 1
    assert properties.sip_count >= 1
    assert tp.gcu.get_device_name() == properties.name
    assert tp.gcu.get_device_capability() == (properties.major, properties.minor)
    assert tp.gcu.get_sip_count() == properties.sip_count

    free, total = tp.gcu.mem_get_info()
    assert 0 < total <= properties.total_memory
    assert 0 <= free <= total


def test_peer_access(device_count):
    if device_count < 2:
        pytest.skip("a peer needs at least two devices")
    assert tp.gcu.can_device_access_peer(0, 1)
    tp.gcu.enable_peer_access(0, 1)
