"""Per-device random number generation and state snapshots."""

from __future__ import annotations

import pytest

import tensorplay as tp
from tensorplay_gcu.gcu import random as gcu_random


def test_manual_seed_reproducible(reset_rng):
    tp.gcu.manual_seed(99)
    first = tp.randn(8, device="gcu")
    tp.gcu.manual_seed(99)
    second = tp.randn(8, device="gcu")
    assert tp.allclose(first.cpu(), second.cpu())


def test_initial_seed(reset_rng):
    tp.gcu.manual_seed(4242)
    assert tp.gcu.initial_seed() == 4242


def test_state_roundtrip(reset_rng):
    tp.gcu.manual_seed(7)
    state = tp.gcu.get_rng_state(0)
    assert state.dtype == tp.uint8
    expected = tp.rand(6, device="gcu")
    tp.gcu.set_rng_state(state, 0)
    actual = tp.rand(6, device="gcu")
    assert tp.allclose(expected.cpu(), actual.cpu())


def test_state_all(reset_rng):
    tp.gcu.seed_all()
    states = tp.gcu.get_rng_state_all()
    assert len(states) == tp.gcu.device_count()
    tp.gcu.set_rng_state_all(states)


def test_independent_devices(reset_rng):
    tp.gcu.manual_seed_all(11)
    a = tp.randn(4, device="gcu:0")
    tp.gcu.manual_seed(11)
    b = tp.randn(4, device="gcu:0")
    assert tp.allclose(a.cpu(), b.cpu())


def test_randint_range(reset_rng):
    values = tp.randint(3, 9, (64,), device="gcu")
    data = values.tolist()
    assert all(3 <= int(v) < 9 for v in data)


def test_randperm_is_permutation(reset_rng):
    values = tp.randperm(16, device="gcu").tolist()
    assert sorted(int(v) for v in values) == list(range(16))


def test_in_place_families(reset_rng):
    uniform = tp.empty(32, device="gcu")
    uniform.uniform_(0.0, 1.0)
    assert all(0.0 <= float(v) < 1.0 for v in uniform.tolist())

    normal = tp.empty(16, device="gcu")
    normal.normal_(0.0, 1.0)
    assert normal.tolist()

    probabilities = tp.full((32,), 0.5, device="gcu")
    sample = tp.bernoulli(probabilities)
    assert set(float(v) for v in sample.tolist()) <= {0.0, 1.0}


def test_generator_objects():
    assert len(gcu_random.default_generators) == tp.gcu.device_count()
    generator = gcu_random.default_generators[0]
    generator.manual_seed(3)
    assert generator.initial_seed() == 3
    state = generator.get_state()
    generator.set_state(state)
    assert "Generator" in repr(generator)
