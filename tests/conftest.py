"""Shared fixtures for the GCU backend tests.

The native half runs against its host adapters when no vendor stack is
installed. The environment below makes that explicit and exposes four
simulated devices so the multi-card paths are exercised too.
"""

from __future__ import annotations

import os

os.environ.setdefault("TP_GCU_FORCE_AVAILABLE", "1")
os.environ.setdefault("TP_GCU_DEVICE_COUNT", "4")

import pytest  # noqa: E402

import tensorplay as tp  # noqa: E402
import tensorplay_gcu  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def backend():
    tensorplay_gcu.load()
    assert tensorplay_gcu.is_loaded()
    return tensorplay_gcu


@pytest.fixture(scope="session")
def device_count() -> int:
    return tp.gcu.device_count()


@pytest.fixture()
def reset_rng():
    tp.gcu.manual_seed_all(20240101)
    yield
