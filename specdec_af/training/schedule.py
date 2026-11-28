"""Learning-rate schedules shared by the VAE and LDM trainers (scale-2: cosine decay)."""
from __future__ import annotations

import math

import torch

LR_SCHEDULES = ("constant", "cosine", "wsd")


def lr_factor(step: int, *, warmup: int, total: int, schedule: str = "constant", min_ratio: float = 0.1) -> float:
    """Multiplier on the base LR at optimizer step ``step`` (0-based): linear warmup over ``warmup``
    steps, then 1 (``constant``) or a half-cosine from 1 to ``min_ratio`` at ``total`` (``cosine``)."""
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"lr schedule must be one of {LR_SCHEDULES}, got {schedule!r}")
    w = min(1.0, (step + 1) / warmup) if warmup > 0 else 1.0
    if schedule == "constant":
        return w
    if schedule == "wsd":   # static warmup-stable-decay: linear decay over the last WSD_DEFAULT_DECAY_FRAC of ``total``
        ds = max(1, int(round(WSD_DEFAULT_DECAY_FRAC * total)))
        prog = min(1.0, max(0.0, (step - (total - ds)) / ds))
        return w * (1.0 - (1.0 - min_ratio) * prog)
    span = max(1, total - max(warmup, 0))
    prog = min(1.0, max(0.0, (step - max(warmup, 0)) / span))
    return w * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


WSD_DEFAULT_DECAY_FRAC = 0.15


class AnytimeSchedule:
    """Warmup-Stable-Decay with an *early-exit trigger* (``lr_schedule="wsd"``): the learning rate is constant after
    warmup until ``decay_start``, then falls linearly to ``min_ratio`` over ``decay_steps``; the run ends at
    ``decay_start + decay_steps`` (= :attr:`total`). By default the decay is the last ``decay_frac`` of the nominal
    ``n_steps`` (a normal WSD run). :meth:`trigger` moves the decay forward to *now* (file ``DECAY_NOW`` in the run
    directory, or ``decay_at_step``), so a run that is cut short still ends on a properly annealed model.

    The state (``decay_start``, ``decay_steps``) is checkpointed by the trainers."""

    def __init__(self, *, warmup: int, total: int, min_ratio: float = 0.1, decay_frac: float = WSD_DEFAULT_DECAY_FRAC,
                 min_decay_steps: int = 1000) -> None:
        self.warmup, self.nominal_total, self.min_ratio = int(warmup), int(total), float(min_ratio)
        self.decay_frac, self.min_decay_steps = float(decay_frac), int(min_decay_steps)
        self.decay_steps = max(1, int(round(self.decay_frac * self.nominal_total)))
        self.decay_start = self.nominal_total - self.decay_steps
        self.triggered = False

    @property
    def total(self) -> int:
        return self.decay_start + self.decay_steps

    def factor(self, step: int) -> float:
        w = min(1.0, (step + 1) / self.warmup) if self.warmup > 0 else 1.0
        if step < self.decay_start:
            return w
        prog = min(1.0, (step - self.decay_start) / max(1, self.decay_steps))
        return w * (1.0 - (1.0 - self.min_ratio) * prog)

    def trigger(self, step: int, decay_steps: int | None = None) -> bool:
        """Start the decay at ``step`` (identical on every rank). ``decay_steps`` default: ``decay_frac`` of the steps
        done so far (at least ``min_decay_steps``). No-op (False) if the decay already started."""
        if step >= self.decay_start:
            return False
        n = int(decay_steps) if decay_steps else max(self.min_decay_steps, int(round(self.decay_frac * step)))
        self.decay_steps = max(1, min(n, self.nominal_total - step) or 1)
        self.decay_start = int(step)
        self.triggered = True
        return True

    def state_dict(self) -> dict:
        return {"decay_start": self.decay_start, "decay_steps": self.decay_steps, "triggered": self.triggered,
                "nominal_total": self.nominal_total}

    def load_state_dict(self, d: dict) -> None:
        self.decay_start, self.decay_steps = int(d["decay_start"]), int(d["decay_steps"])
        self.triggered = bool(d.get("triggered", False))


def make_anytime(opt, *, warmup: int, total: int, min_ratio: float = 0.1, decay_frac: float = WSD_DEFAULT_DECAY_FRAC,
                 min_decay_steps: int = 1000):
    """``(LambdaLR, AnytimeSchedule)`` for ``lr_schedule="wsd"``; the LambdaLR reads the live schedule state."""
    any_s = AnytimeSchedule(warmup=warmup, total=total, min_ratio=min_ratio, decay_frac=decay_frac,
                            min_decay_steps=min_decay_steps)
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=any_s.factor), any_s


def make_scheduler(opt, *, warmup: int, total: int, schedule: str = "constant", min_ratio: float = 0.1):
    """``LambdaLR`` for :func:`lr_factor`, or ``None`` when it is identically 1 (constant, no warmup).
    (``wsd`` here is the static form; trainers that support the early-exit trigger use :func:`make_anytime`.)"""
    if schedule == "constant" and warmup <= 0:
        return None
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: lr_factor(s, warmup=warmup, total=total, schedule=schedule, min_ratio=min_ratio))
