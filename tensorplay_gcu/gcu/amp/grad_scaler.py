"""Device-side dynamic loss scaling for mixed-precision training on GCU."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import tensorplay as tp

__all__ = ["GradScaler"]


class GradScaler:
    """Dynamic loss scaler using fused device unscale/overflow checks and updates."""

    def __init__(self, init_scale: float = 65536.0, growth_factor: float = 2.0,
                 backoff_factor: float = 0.5, growth_interval: int = 2000,
                 enabled: bool = True) -> None:
        if growth_factor <= 1.0:
            raise ValueError("growth_factor must be > 1.0")
        if backoff_factor <= 0.0 or backoff_factor >= 1.0:
            raise ValueError("backoff_factor must be in (0.0, 1.0)")
        if growth_interval <= 0:
            raise ValueError("growth_interval must be > 0")
        self._init_scale = float(init_scale)
        self._scale_tensor: tp.Tensor | None = None
        self._growth_tracker: tp.Tensor | None = None
        self._init_growth_tracker = 0
        self._growth_factor = float(growth_factor)
        self._backoff_factor = float(backoff_factor)
        self._growth_interval = int(growth_interval)
        self.enabled = bool(enabled)
        self._per_optimizer_states: dict[int, dict[str, Any]] = {}

    def _lazy_init_scale_growth_tracker(self, device) -> None:
        if self._scale_tensor is None:
            self._scale_tensor = tp.full((), self._init_scale, dtype=tp.float32, device=device)
            self._growth_tracker = tp.full(
                (), self._init_growth_tracker, dtype=tp.int32, device=device
            )

    def scale(self, outputs):
        if not self.enabled:
            return outputs
        if isinstance(outputs, tp.Tensor):
            self._lazy_init_scale_growth_tracker(outputs.device)
            scale = self._scale_tensor
            if scale.device != outputs.device:
                scale = scale.to(outputs.device)
            return outputs * scale
        if isinstance(outputs, list):
            return [self.scale(o) for o in outputs]
        if isinstance(outputs, tuple):
            return tuple(self.scale(o) for o in outputs)
        if isinstance(outputs, dict):
            return {k: self.scale(v) for k, v in outputs.items()}
        return outputs

    def _unscale_grads_(self, optimizer) -> tp.Tensor:
        per_device_dtype: dict[tuple[str, Any], list[tp.Tensor]] = defaultdict(list)
        first_device = None
        for group in optimizer.param_groups:
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if first_device is None:
                    first_device = grad.device
                per_device_dtype[(str(grad.device), grad.dtype)].append(grad)

        if first_device is None:
            device = self._scale_tensor.device if self._scale_tensor is not None else tp.device("gcu")
            self._lazy_init_scale_growth_tracker(device)
            return tp.zeros((), dtype=tp.float32, device=device)

        self._lazy_init_scale_growth_tracker(first_device)
        found_inf = tp.zeros((), dtype=tp.float32, device=first_device)
        inv_scale = self._scale_tensor.to(first_device).reciprocal()

        for (_, _), grads in per_device_dtype.items():
            dev = grads[0].device
            dev_found_inf = found_inf if dev == first_device else tp.zeros((), dtype=tp.float32, device=dev)
            dev_inv_scale = inv_scale if dev == first_device else inv_scale.to(dev)
            tp.ops.tp._amp_foreach_non_finite_check_and_unscale_.default(
                grads, dev_found_inf, dev_inv_scale
            )
            if dev != first_device:
                found_inf = found_inf + dev_found_inf.to(first_device)
        return found_inf

    def unscale_(self, optimizer) -> None:
        if not self.enabled:
            return
        opt_id = id(optimizer)
        state = self._per_optimizer_states.get(opt_id)
        if state is not None and state["stage"] != "ready":
            raise RuntimeError("unscale_() has already been called on this optimizer since the last update()")
        found_inf = self._unscale_grads_(optimizer)
        self._per_optimizer_states[opt_id] = {"stage": "unscaled", "found_inf": found_inf}

    def step(self, optimizer, *args, **kwargs):
        if not self.enabled:
            return optimizer.step(*args, **kwargs)

        opt_id = id(optimizer)
        state = self._per_optimizer_states.get(opt_id)
        if state is None or state["stage"] == "ready":
            self.unscale_(optimizer)
            state = self._per_optimizer_states[opt_id]
        elif state["stage"] == "stepped":
            raise RuntimeError("step() has already been called on this optimizer since the last update()")

        found_inf = state["found_inf"]
        state["stage"] = "stepped"
        # Single scalar sync per optimizer step instead of per-parameter host checks.
        if float(found_inf.item()) == 0.0:
            return optimizer.step(*args, **kwargs)
        return None

    def update(self, new_scale: float | tp.Tensor | None = None) -> None:
        if not self.enabled:
            return
        if new_scale is not None:
            if isinstance(new_scale, tp.Tensor):
                self._scale_tensor = new_scale.to(dtype=tp.float32)
            else:
                self._init_scale = float(new_scale)
                if self._scale_tensor is not None:
                    self._scale_tensor.fill_(float(new_scale))
            self._per_optimizer_states.clear()
            return

        if self._scale_tensor is not None and self._per_optimizer_states:
            found_inf_combined = tp.zeros((), dtype=tp.float32, device=self._scale_tensor.device)
            for state in self._per_optimizer_states.values():
                fi = state.get("found_inf")
                if fi is not None:
                    found_inf_combined = found_inf_combined + fi.to(self._scale_tensor.device)
            tp.ops.tp._amp_update_scale_.default(
                self._scale_tensor,
                self._growth_tracker,
                found_inf_combined,
                self._growth_factor,
                self._backoff_factor,
                self._growth_interval,
            )
        self._per_optimizer_states.clear()

    def get_scale(self) -> float:
        if not self.enabled:
            return 1.0
        if self._scale_tensor is not None:
            return float(self._scale_tensor.item())
        return self._init_scale

    def get_growth_factor(self) -> float:
        return self._growth_factor

    def get_backoff_factor(self) -> float:
        return self._backoff_factor

    def get_growth_interval(self) -> int:
        return self._growth_interval

    def state_dict(self) -> dict[str, Any]:
        tracker = int(self._growth_tracker.item()) if self._growth_tracker is not None else self._init_growth_tracker
        return {
            "scale": self.get_scale(),
            "growth_factor": self._growth_factor,
            "backoff_factor": self._backoff_factor,
            "growth_interval": self._growth_interval,
            "_growth_tracker": tracker,
            "step": tracker,
            "enabled": self.enabled,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._init_scale = float(state.get("scale", self._init_scale))
        self._growth_factor = float(state.get("growth_factor", self._growth_factor))
        self._backoff_factor = float(state.get("backoff_factor", self._backoff_factor))
        self._growth_interval = int(state.get("growth_interval", self._growth_interval))
        self._init_growth_tracker = int(state.get("_growth_tracker", state.get("step", 0)))
        self.enabled = bool(state.get("enabled", self.enabled))
        self._scale_tensor = None
        self._growth_tracker = None
        self._per_optimizer_states.clear()
