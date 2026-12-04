"""Tunable operator interface.

The backend does not tune kernel variants at run time; the module exists so
callers that probe for the interface get a consistent, documented answer.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

__all__ = [
    "enable", "is_enabled", "tuning_enable", "tuning_is_enabled",
    "set_max_tuning_duration", "get_max_tuning_duration",
    "set_max_tuning_iterations", "get_max_tuning_iterations",
    "set_filename", "get_filename", "get_results", "get_validators",
    "write_file_on_exit", "write_file", "read_file",
]


def not_support_warning() -> None:
    warnings.warn("tensorplay_gcu does not tune operator variants", stacklevel=2)


def enable(val: bool = True) -> None:
    not_support_warning()


def is_enabled() -> bool:
    return False


def tuning_enable(val: bool = True) -> None:
    not_support_warning()


def tuning_is_enabled() -> bool:
    return False


def set_max_tuning_duration(duration: int) -> None:
    not_support_warning()


def get_max_tuning_duration() -> int:
    not_support_warning()
    return 0


def set_max_tuning_iterations(iterations: int) -> None:
    not_support_warning()


def get_max_tuning_iterations() -> int:
    not_support_warning()
    return 0


def set_filename(filename: str, insert_device_ordinal: bool = False) -> None:
    not_support_warning()


def get_filename() -> str:
    not_support_warning()
    return ""


def get_results() -> Tuple[str, str, str, float]:
    not_support_warning()
    return ("", "", "", 0.0)


def get_validators() -> Tuple[str, str]:
    not_support_warning()
    return ("", "")


def write_file_on_exit(val: bool) -> None:
    not_support_warning()


def write_file(filename: Optional[str] = None) -> bool:
    not_support_warning()
    return False


def read_file(filename: Optional[str] = None) -> bool:
    not_support_warning()
    return False
