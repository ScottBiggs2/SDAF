"""Push-2 sampling and edit primitives. **Every sample here comes from the canonical g* SDE**
(``ldm/flow.py::ancestral_sample``, exact Gaussian-posterior steps); there is no ODE path in this module.

* :func:`sde_sample`: endpoints (and optionally the path) from t = 1 under condition indices ``ci``.
* :func:`sde_from`: the same sampler started at level t0 from given states (``ts = linspace(t0, 0, k + 1)``).
* :func:`sdedit`: SDEdit at level t0. Forward-noise a real latent, Z_t0 = (1 − t0)·Z + t0·ε, then run the
  ancestral sampler from t0 under an edited condition. t0 = 0 is the identity; t0 = 1 is a fresh sample.
* **Paired runs** (P3): two calls with the same ``seed`` and the same row layout share the initial noise
  **and every per-step draw**, so ``sde_sample(c′) − sde_sample(c)`` is a per-sample edit on a common path
  noise. It is the SDE replacement for the thesis's "paired ODE" primitive.
* :func:`cond_mean`: G's implied conditional mean E[Z | c] = z − v_c(z, 1). At t = 1 the source is independent
  of the data, so this is exact at the optimum for any z. The difference of two such means is the t = 1
  contrast field (the thesis's DiffMeans slice); no sampling is involved.

Coordinates: DiT coordinates ``[B, n_blocks, d]`` (``LatentInterface``), as in ``velocity.py``.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from specdec_af.concepts.velocity import CondVelocity
from specdec_af.ldm.flow import ancestral_sample, ancestral_step  # noqa: F401 (ancestral_sample: parity test)

SAMPLER = "g*-ancestral"   # recorded in every output's provenance


def _grid(t0: float, steps: int) -> Tensor:
    """Descending grid t0 → 0 with about ``steps · t0`` steps (at least 2), so step size matches a full run."""
    k = max(2, int(math.ceil(steps * float(t0))))
    return torch.linspace(float(t0), 0.0, k + 1, dtype=torch.float64)


def grid_with(t0: float, steps: int, keep: list[float] | None) -> Tensor:
    """:func:`_grid` with the levels ``keep`` (inside (0, t0]) inserted, so path states land on them exactly."""
    ts = _grid(t0, steps)
    if keep:
        extra = torch.tensor([float(k) for k in keep if 0.0 < float(k) <= float(t0)], dtype=torch.float64)
        ts = torch.unique(torch.cat([ts, extra])).flip(0)
    return ts


@torch.no_grad()
def sde_from(cv: CondVelocity, ci: Tensor, x_t0: Tensor, t0: float, *, steps: int = 50, seed: int = 0,
             batch: int = 512, return_path: bool = False, keep: list[float] | None = None, t_end: float = 0.0):
    """Ancestral g* sampling from ``x_t0 [B, n, d]`` at level ``t0`` down to ``t_end`` (default 0), row b under
    ``ci[b]``. Every step is :func:`~specdec_af.ldm.flow.ancestral_step` (the canonical exact Gaussian-posterior
    step; the step into s = 0 is the deterministic x̂₀, as in ``ancestral_sample``). Per-step noise comes from a
    CPU generator seeded by (``seed``, batch offset): equal seeds and row layouts give identical draws (paired
    runs). ``keep``: levels whose states to return (inserted into the grid) → ``(x, {t: [B, n, d] CPU}, ts)``.
    ``return_path``: every state → ``(x, [S, B, n, d] CPU, ts)``. ``t_end > 0`` stops at that level (branches)."""
    if not 0.0 < float(t0) <= 1.0 or not 0.0 <= float(t_end) < float(t0):
        raise ValueError(f"need 0 <= t_end < t0 <= 1 (t0={t0}, t_end={t_end})")
    if t_end > 0:
        k = max(2, int(math.ceil(steps * (float(t0) - float(t_end)))))
        ts = torch.linspace(float(t0), float(t_end), k + 1, dtype=torch.float64)
    else:
        ts = grid_with(t0, steps, keep)
    dev = cv.ctx.device
    outs, paths = [], []
    kept: dict[float, list] = {float(t): [] for t in ts.tolist()} if keep else {}
    want = {float(t) for t in ts.tolist() if keep and any(abs(float(t) - float(k)) < 1e-9 for k in keep)}
    for b0 in range(0, len(ci), batch):
        cb = ci[b0:b0 + batch].to(dev)
        g = torch.Generator().manual_seed(seed * 100003 + b0 + 7919)
        v = cv.sampler_fn(cb)
        x = x_t0[b0:b0 + batch].to(dev).float()
        B, n = x.shape[:2]
        path = [x.cpu()] if return_path else None
        if float(ts[0]) in want:
            kept[float(ts[0])].append(x.cpu())
        for i in range(len(ts) - 1):
            t = ts[i].float().to(dev).expand(B, n)
            s = ts[i + 1].float().to(dev).expand(B, n)
            z = torch.randn(x.shape, generator=g).to(dev) if float(ts[i + 1]) > 0 else None
            x = ancestral_step(x, t, s, v(x, t), z)
            if path is not None:
                path.append(x.cpu())
            if float(ts[i + 1]) in want:
                kept[float(ts[i + 1])].append(x.cpu())
        outs.append(x)
        if path is not None:
            paths.append(torch.stack(path))
    x = torch.cat(outs)
    if return_path:
        return x, torch.cat(paths, 1), ts
    if keep:
        return x, {t: torch.cat(v) for t, v in kept.items() if t in want}, ts
    return x


@torch.no_grad()
def sde_sample(cv: CondVelocity, ci: Tensor, *, steps: int = 50, seed: int = 0, batch: int = 512,
               return_path: bool = False, keep: list[float] | None = None):
    """Endpoints ``[B, n, d]`` from t = 1 (fresh N(0, I) source per row from the same seeded generator)."""
    n, d = cv.live.n_tok, cv.live.d
    noise = torch.cat([torch.randn(min(batch, len(ci) - b0), n, d,
                                   generator=torch.Generator().manual_seed(seed * 100003 + b0))
                       for b0 in range(0, len(ci), batch)])
    return sde_from(cv, ci, noise, 1.0, steps=steps, seed=seed, batch=batch, return_path=return_path, keep=keep)


def forward_noise(z: Tensor, t0: float, *, seed: int) -> Tensor:
    """Z_t0 = (1 − t0)·z + t0·ε, with ε from a CPU generator seeded by ``seed`` (shared across conditions)."""
    eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(seed * 7 + 17)).to(z.device)
    return (1 - t0) * z.float() + t0 * eps


@torch.no_grad()
def sdedit(cv: CondVelocity, ci: Tensor, z: Tensor, t0: float, *, steps: int = 50, seed: int = 0,
           batch: int = 512) -> Tensor:
    """SDEdit at level ``t0`` of real latents ``z [B, n, d]`` under conditions ``ci``. t0 = 0 returns ``z``."""
    if float(t0) <= 0.0:
        return z.float().clone()
    return sde_from(cv, ci, forward_noise(z, t0, seed=seed), t0, steps=steps, seed=seed, batch=batch)


@torch.no_grad()
def cond_mean(cv: CondVelocity, ci: Tensor, *, n_z: int = 4, seed: int = 0) -> Tensor:
    """E[Z | c] implied by G at t = 1, x̂₀ = z − v_c(z, 1), averaged over ``n_z`` source points per condition
    (exactly z-independent at the optimum; the spread across z is a check). Returns ``[len(ci), n, d]``."""
    n, d = cv.live.n_tok, cv.live.d
    g = torch.Generator().manual_seed(seed + 31)
    acc = None
    for _ in range(n_z):
        z = torch.randn(len(ci), n, d, generator=g).to(cv.ctx.device)
        t = torch.ones(len(ci), n, device=z.device)
        m = z - cv.sampler_fn(ci.to(z.device))(z, t)
        acc = m if acc is None else acc + m
    return acc / n_z
