"""Automatic mixed precision for the GCU device."""

from .autocast_mode import autocast, is_autocast_available, set_autocast_dtype
from .grad_scaler import GradScaler

__all__ = ["autocast", "GradScaler", "is_autocast_available", "set_autocast_dtype"]
