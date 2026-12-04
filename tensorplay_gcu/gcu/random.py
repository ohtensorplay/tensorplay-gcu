"""Per-device random number generators.

Each device owns an independent stream. A seed set on one device does not
disturb the others, and a state snapshot is the four-word generator block
serialized as a byte tensor.
"""

from __future__ import annotations

import ctypes
from typing import Iterable, List, Union

import tensorplay as tp

from .. import _library, runtime

__all__ = [
    "get_rng_state",
    "get_rng_state_all",
    "set_rng_state",
    "set_rng_state_all",
    "manual_seed",
    "manual_seed_all",
    "seed",
    "seed_all",
    "initial_seed",
    "Generator",
    "default_generators",
]

_STATE_WORDS = 4


class Generator:
    """A random number stream bound to one GCU device."""

    def __init__(self, device=None) -> None:
        self._index = runtime._index(device)

    @property
    def device(self) -> tp.device:
        return tp.device(f"gcu:{self._index}")

    def manual_seed(self, seed: int) -> "Generator":
        _library().tp_gcu_manual_seed(self._index, int(seed) & 0xFFFFFFFFFFFFFFFF)
        return self

    def seed(self) -> "Generator":
        _library().tp_gcu_seed(self._index)
        return self

    def initial_seed(self) -> int:
        return int(_library().tp_gcu_initial_seed(self._index))

    def get_state(self) -> tp.Tensor:
        words = (ctypes.c_uint64 * _STATE_WORDS)()
        _library().tp_gcu_get_rng_state(self._index, words)
        data = b"".join(int(word).to_bytes(8, "little") for word in words)
        return tp.tensor(list(data), dtype=tp.uint8)

    def set_state(self, state) -> None:
        if hasattr(state, "tolist"):
            data = bytes(int(b) for b in state.tolist())
        elif isinstance(state, (bytes, bytearray)):
            data = bytes(state)
        else:
            data = bytes(int(b) for b in state)
        if len(data) < _STATE_WORDS * 8:
            raise ValueError("generator state is shorter than the state block")
        words = (ctypes.c_uint64 * _STATE_WORDS)()
        for i in range(_STATE_WORDS):
            words[i] = int.from_bytes(data[i * 8:(i + 1) * 8], "little")
        _library().tp_gcu_set_rng_state(self._index, words)

    def __repr__(self) -> str:
        return f"<tensorplay_gcu Generator device={self.device}>"


default_generators: tuple = ()


def _build_generators() -> tuple:
    """Create one generator per usable device."""
    global default_generators
    default_generators = tuple(Generator(i) for i in range(runtime.device_count()))
    return default_generators


def _generator(device: Union[int, str, tp.device]) -> Generator:
    return Generator(device)


def get_rng_state(device: Union[int, str, tp.device] = "gcu") -> tp.Tensor:
    """Return the generator state of ``device`` as a byte tensor."""
    return _generator(device).get_state()


def get_rng_state_all() -> List[tp.Tensor]:
    """Return one state snapshot per device."""
    return [get_rng_state(i) for i in range(runtime.device_count())]


def set_rng_state(new_state, device: Union[int, str, tp.device] = "gcu") -> None:
    """Restore the generator state of ``device``."""
    _generator(device).set_state(new_state)


def set_rng_state_all(new_states: Iterable) -> None:
    """Restore one state snapshot per device."""
    for index, state in enumerate(new_states):
        set_rng_state(state, index)


def manual_seed(seed: int) -> None:
    """Seed the generator of the current device."""
    _generator(runtime.current_device()).manual_seed(seed)


def manual_seed_all(seed: int) -> None:
    """Seed the generators of every device."""
    for index in range(runtime.device_count()):
        _generator(index).manual_seed(seed)


def seed() -> None:
    """Seed the current device from a non-deterministic source."""
    _generator(runtime.current_device()).seed()


def seed_all() -> None:
    """Seed every device from one non-deterministic source."""
    random_seed = 0
    for index in range(runtime.device_count()):
        generator = _generator(index)
        if index == 0:
            generator.seed()
            random_seed = generator.initial_seed()
        else:
            generator.manual_seed(random_seed)


def initial_seed() -> int:
    """Return the seed the current device's generator started from."""
    return _generator(runtime.current_device()).initial_seed()
