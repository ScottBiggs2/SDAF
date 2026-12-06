"""rev-8 rectified flow (D10): interpolant, v-target, x̂₀ / ε̂ accessors, t sampling, samplers.

Convention (t = 1 is noise)::

    x_t = (1 − t)·z₀ + t·ε,    v = dx_t/dt = ε − z₀
    x̂₀ = x_t − t·v,            ε̂ = x_t + (1 − t)·v

All interp code goes through :func:`x0_hat` / :func:`eps_hat`. ``t`` is
per-token ``[B, n_tok]`` throughout (shared t is a broadcast), so the
Diffusion-Forcing path (``p_token_t`` of batches draw i.i.d. t per token) is
native.

Training t ~ logit-normal(mean, std) (SD3's lognorm(0, 1)). Sampling
integrates the ODE from t = 1 → 0 with Euler steps; :func:`em_sample` is
the Euler–Maruyama SDE stub the filtration work needs later (``churn = 0``
reduces it to the ODE). CFG: ``v = v_null + w·(v_cond − v_null)``, null =
the all-[MASK] window, exactly the training null.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

VelocityFn = Callable[[Tensor, Tensor], Tensor]  # (x_t [B, n, d], t [B, n]) → v [B, n, d]


def interpolate(z0: Tensor, eps: Tensor, t: Tensor) -> Tensor:
    t = t[..., None]
    return (1 - t) * z0 + t * eps


def velocity_target(z0: Tensor, eps: Tensor) -> Tensor:
    return eps - z0


def x0_hat(z_t: Tensor, t: Tensor, v: Tensor) -> Tensor:
    return z_t - t[..., None] * v


def eps_hat(z_t: Tensor, t: Tensor, v: Tensor) -> Tensor:
    return z_t + (1 - t[..., None]) * v


def logit_normal_t(B: int, n_tok: int, *, generator: torch.Generator, mean: float = 0.0, std: float = 1.0,
                   p_token_t: float = 0.0) -> Tensor:
    """``[B, n_tok]`` training times. With probability ``p_token_t`` (per *batch*) i.i.d. per token,
    else one t per sample broadcast over tokens."""
    per_token = bool(torch.rand((), generator=generator) < p_token_t)
    u = torch.randn(B, n_tok if per_token else 1, generator=generator)
    return torch.sigmoid(mean + std * u).expand(B, n_tok).contiguous()


def mse_per_sample(pred: Tensor, target: Tensor, weights: Tensor | None = None) -> Tensor:
    """Per-sample MSE over all tokens × dims ``[B]``. ``weights`` (``[n, d]``, broadcast over the batch;
    scale-2 per-block weights × live-dim mask) gives the weighted mean ``Σ w·err² / Σ w``."""
    sq = (pred - target).pow(2)
    if weights is None:
        return sq.flatten(1).mean(1)
    w = weights.to(sq.dtype).expand_as(sq)
    return (sq * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-12)


def rf_loss(v_pred: Tensor, z0: Tensor, eps: Tensor, weights: Tensor | None = None) -> Tensor:
    """Rectified-flow loss per sample ``[B]``: MSE of v against ε − z₀ (optionally weighted)."""
    return mse_per_sample(v_pred, velocity_target(z0, eps), weights)


def cfg_combine(v_cond: Tensor, v_null: Tensor, w: float) -> Tensor:
    return v_null + w * (v_cond - v_null)


@torch.no_grad()
def euler_sample(velocity: VelocityFn, noise: Tensor, *, steps: int = 50) -> Tensor:
    """Integrate dx/dt = v from t = 1 (``noise``) to t = 0 with ``steps`` uniform Euler steps."""
    x = noise
    B, n = noise.shape[:2]
    ts = torch.linspace(1.0, 0.0, steps + 1, device=noise.device)
    for i in range(steps):
        t = ts[i].expand(B, n)
        x = x + (ts[i + 1] - ts[i]) * velocity(x, t)
    return x


@torch.no_grad()
def em_sample(velocity: VelocityFn, noise: Tensor, *, steps: int = 50, churn: float = 0.0,
              generator: torch.Generator | None = None, t_min: float = 1e-3) -> Tensor:
    """Euler–Maruyama for the reverse SDE with constant diffusion ``g = churn`` (stub).

    Score from the velocity: s(x, t) = −ε̂ / t. Drift ``v − ½ g² s``, run
    backwards in t; ``churn = 0`` is exactly :func:`euler_sample`.
    """
    x = noise
    B, n = noise.shape[:2]
    ts = torch.linspace(1.0, 0.0, steps + 1, device=noise.device)
    for i in range(steps):
        t = ts[i].expand(B, n)
        dt = ts[i + 1] - ts[i]  # < 0
        v = velocity(x, t)
        if churn == 0.0:
            x = x + dt * v
            continue
        score = -eps_hat(x, t, v) / t.clamp(min=t_min)[..., None]
        z = torch.randn(x.shape, generator=generator).to(x.device)
        x = x + dt * (v - 0.5 * churn**2 * score) + churn * (-dt).sqrt() * z
    return x


def ancestral_step(x: Tensor, t: Tensor, s: Tensor, v: Tensor, z: Tensor | None) -> Tensor:
    """One exact Gaussian-posterior step ``t → s`` (s < t) of the g* reverse SDE.

    Forward: Z_t | Z ~ N((1−t)Z, t²I), so Z_t | Z_s has a = (1−t)/(1−s), b² = t² − a²s². The step
    draws from q(Z_s | Z_t, Z = x̂₀): mean (a s²/t²)·x + ((1−s) b²/t²)·x̂₀, std s·b/t. Non-singular at
    t = 1 (it is then N((1−s)x̂₀, s²I)). ``z = None`` returns the posterior mean. ``t``, ``s`` are
    ``[B, n]``; DDPM ancestral sampling in rectified-flow coordinates, one network call per step.
    """
    tt, ss = t[..., None], s[..., None]
    a = (1 - tt) / (1 - ss)
    b2 = (tt.pow(2) - a.pow(2) * ss.pow(2)).clamp_min(0)
    mean = (a * ss.pow(2) / tt.pow(2)) * x + ((1 - ss) * b2 / tt.pow(2)) * x0_hat(x, t, v)
    return mean if z is None else mean + (ss * b2.sqrt() / tt) * z


@torch.no_grad()
def ancestral_sample(velocity: VelocityFn, noise: Tensor, *, steps: int = 50,
                     generator: torch.Generator | None = None, ts: Tensor | None = None,
                     return_path: bool = False, tie: int = 1):
    """g* ancestral sampler (concept-algebra brief §5): t = 1 → 0 by :func:`ancestral_step`.

    Its paths have the joint law of the forward chain (at the optimum), unlike the ODE, so snapshots
    along them carry graded information. ``ts`` overrides the uniform grid (descending, 1 → 0; a grid
    starting below 1 is a partial denoise from that level, see :func:`partial_ancestral`). The
    last step (s = 0) is deterministic: x̂₀. ``return_path``: also the states ``[steps + 1, B, n, d]``
    at ``ts`` (CPU). ``tie = k``: the batch is ``k`` equal groups (``[g_0; g_1; ...]``) that share the
    per-step noise (common random numbers; the caller ties the starting state), so paired runs that differ
    only in the condition differ only through the velocity.
    """
    x = noise
    B, n = noise.shape[:2]
    if B % tie:
        raise ValueError(f"batch {B} is not divisible by tie={tie}")
    ts = torch.linspace(1.0, 0.0, steps + 1) if ts is None else ts.double().cpu()
    path = [x.cpu()] if return_path else None
    for i in range(len(ts) - 1):
        t = ts[i].float().to(noise.device).expand(B, n)
        s = ts[i + 1].float().to(noise.device).expand(B, n)
        v = velocity(x, t)
        z = None
        if float(ts[i + 1]) > 0:
            z = torch.randn((B // tie, *x.shape[1:]), generator=generator).to(x.device).repeat(tie, 1, 1)
        x = ancestral_step(x, t, s, v, z)
        if path is not None:
            path.append(x.cpu())
    return (x, torch.stack(path)) if return_path else x


def noise_to(z0: Tensor, t0: float, eps: Tensor) -> Tensor:
    """Forward kernel at a scalar level: ``(1 − t0)·z0 + t0·ε`` (the interpolant with a shared t)."""
    return (1 - t0) * z0 + t0 * eps


@torch.no_grad()
def partial_ancestral(velocity: VelocityFn, z0: Tensor, t0: float, *, steps: int, eps: Tensor,
                      generator: torch.Generator | None = None, tie: int = 1) -> Tensor:
    """SDEdit with the canonical g* SDE: noise ``z0`` to ``t0`` with ``eps`` (forward kernel), then
    :func:`ancestral_sample` on the grid ``t0 → 0`` (``steps`` uniform steps). ``t0 = 0`` returns ``z0``."""
    if not 0.0 <= t0 <= 1.0:
        raise ValueError(f"t0={t0} outside [0, 1]")
    if t0 == 0.0:
        return z0.clone()
    ts = torch.linspace(float(t0), 0.0, steps + 1)
    return ancestral_sample(velocity, noise_to(z0, t0, eps), ts=ts, generator=generator, tie=tie)


def clamped_velocity(velocity: VelocityFn, known: Tensor, clamp: Tensor) -> VelocityFn:
    """Inpainting wrapper: tokens with ``clamp [n]`` (bool) are held at ``known [B, n, d]`` with t = 0 in every
    call (the per-token-t conditioning the DiT trained on); the sampler's state at those tokens is ignored.
    The free tokens' update is unchanged; overwrite the clamped tokens of the result with ``known``."""
    cm = clamp.to(known.device)

    def v(x: Tensor, t: Tensor) -> Tensor:
        x = torch.where(cm[None, :, None], known, x)
        t = torch.where(cm[None, :], torch.zeros_like(t), t)
        return velocity(x, t)
    return v
