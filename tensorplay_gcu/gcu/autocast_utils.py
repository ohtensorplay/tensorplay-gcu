"""Autocast state queries used by framework and user extensions."""

from __future__ import annotations

import tensorplay as tp

from .. import _library, runtime

__all__ = [
    "get_amp_supported_dtype",
    "is_autocast_enabled",
    "set_autocast_enabled",
    "get_autocast_dtype",
    "set_autocast_dtype",
]

_DTYPE_BY_CODE = {0: tp.float16, 1: tp.bfloat16}
_CODE_BY_DTYPE = {tp.float16: 0, tp.bfloat16: 1}


def get_amp_supported_dtype():
    """Dtypes the device can use inside an autocast region."""
    supported = [
        tp.float32, tp.float64, tp.uint8, tp.int8, tp.int16, tp.int32,
        tp.int64, tp.bool,
    ]
    if runtime.is_bf16_supported():
        supported.extend([tp.bfloat16, tp.float16])
    else:
        supported.append(tp.float16)
    return supported


def is_autocast_enabled() -> bool:
    return bool(_library().tp_gcu_autocast_enabled())


def set_autocast_enabled(enable: bool) -> None:
    _library().tp_gcu_set_autocast_enabled(int(bool(enable)))


def get_autocast_dtype():
    return _DTYPE_BY_CODE.get(_library().tp_gcu_autocast_dtype(), tp.float16)


def set_autocast_dtype(dtype) -> None:
    _library().tp_gcu_set_autocast_dtype(_CODE_BY_DTYPE.get(dtype, 0))
