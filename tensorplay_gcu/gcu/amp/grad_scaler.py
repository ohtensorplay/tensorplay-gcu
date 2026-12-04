"""Loss scaling for mixed-precision training on GCU."""

from __future__ import annotations

import tensorplay as tp

__all__ = ["GradScaler"]


class GradScaler:
    """Scale gradients before the step and unscale them after it."""

    def __init__(self, init_scale: float = 65536.0, growth_factor: float = 2.0,
                 backoff_factor: float = 0.5, growth_interval: int = 2000,
                 enabled: bool = True) -> None:
        self._scale = float(init_scale)
        self._growth_factor = growth_factor
        self._backoff_factor = backoff_factor
        self._growth_interval = growth_interval
        self._step = 0
        self.enabled = bool(enabled)

    def scale(self, loss):
        return loss * self._scale if self.enabled else loss

    def unscale_(self, optimizer) -> None:
        if self.enabled:
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if param.grad is not None:
                        param.grad.div_(self._scale)

    def step(self, optimizer, *args, **kwargs):
        if self.enabled:
            found_inf = False
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if param.grad is not None and bool(tp.isinf(param.grad).any()):
                        found_inf = True
            self._step += 1
            if found_inf:
                self._scale *= self._backoff_factor
                self._step = 0
                return
            if self._step % self._growth_interval == 0:
                self._scale *= self._growth_factor
        return optimizer.step(*args, **kwargs)

    def update(self) -> None:
        return None

    def get_scale(self) -> float:
        return self._scale if self.enabled else 1.0

    def state_dict(self) -> dict:
        return {"scale": self._scale, "step": self._step, "enabled": self.enabled}

    def load_state_dict(self, state: dict) -> None:
        self._scale = state.get("scale", self._scale)
        self._step = state.get("step", 0)
        self.enabled = state.get("enabled", self.enabled)
