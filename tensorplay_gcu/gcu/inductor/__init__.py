"""Captured-region backend hook for the compiler stack."""

from . import backend_register
from .backend_register import backend, register_backend

__all__ = ["backend", "register_backend", "backend_register"]
