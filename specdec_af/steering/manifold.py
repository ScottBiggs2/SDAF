"""On-manifold measures of a steered run (``steering_plan_1204.md``, "On-manifold measures").

1. Prior excess loss: the flow-matching loss of the steered trace's posterior mean under the DiT (fixed t-grid and
   fixed ε, conditioned on the row's real window and on null), compared with clean traces (z-score).
2. Downstream VAE consistency: per-block round-trip relative error and rate KL(q || N(0, I)) of the live chunks the
   model computed (the steered blocks include their nudge; blocks after them are the model's own recompute).
3. FD of the per-dim standardized residual after chosen blocks, against a clean reference (GLP Table 1 geometry).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from specdec_af.ldm.metrics import frechet_distance
from specdec_af.steering.hooks import SteerHooks
from specdec_af.steering.prior import DiTPrior

T_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)


class ManifoldRecorder:
    """Collects per acted-on item (row, position): posterior mean (fp16), per-block recon rel. error and rate, and
    the residual after each block in ``fd_layers``. Pass as ``recorder`` to :func:`~specdec_af.steering.hooks.generate`."""

    def __init__(self, prior: DiTPrior | None, *, fd_layers=(7, 11, 15), keep_mu: bool = True) -> None:
        self.prior, self.fd_layers, self.keep_mu = prior, tuple(fd_layers), keep_mu
        self.rows, self.pos, self.mu, self.rel, self.rate = [], [], [], [], []
        self.resid: dict[int, list] = {l: [] for l in self.fd_layers}

    @torch.no_grad()
    def add(self, step: int, pos: Tensor, tokens: Tensor, st: dict, hooks: SteerHooks) -> None:
        B, n = tokens.shape[0], pos.shape[0]
        self.rows.append(torch.arange(B).repeat_interleave(n))
        self.pos.append(pos.cpu().repeat(B))
        for l in self.fd_layers:
            self.resid[l].append(st["rout"][l].reshape(B * n, -1).cpu())
        if self.prior is None:
            return
        ch = hooks.live_chunks(st).reshape(B * n, hooks.L, -1)
        mu, lv = self.prior.encode(ch)
        rel = torch.zeros(B * n, hooks.L)
        for l in range(hooks.L):
            rec = self.prior.decode_block(mu[:, l], l)
            rel[:, l] = ((rec - ch[:, l]).norm(dim=-1) / ch[:, l].norm(dim=-1).clamp_min(1e-12)).cpu()
        self.rel.append(rel)
        self.rate.append((0.5 * (mu.pow(2) + lv.exp() - 1 - lv)).sum(-1).cpu())
        if self.keep_mu:
            self.mu.append(mu.half().cpu())

    def result(self) -> dict:
        out = {"row": torch.cat(self.rows), "pos": torch.cat(self.pos),
               "resid": {l: torch.cat(v) for l, v in self.resid.items()}}
        if self.rel:
            out |= {"rel": torch.cat(self.rel), "rate": torch.cat(self.rate)}
        if self.mu:
            out["mu"] = torch.cat(self.mu)
        return out


@torch.no_grad()
def prior_loss(prior: DiTPrior, mu: Tensor, tokens: Tensor, row: Tensor, pos: Tensor, *, kind: str = "x",
               ts=T_GRID, micro: int = 256, seed_key: int = 0) -> Tensor:
    """Flow-matching loss ``[N, L]`` of raw latents ``mu`` under the window of ``tokens[row]`` at ``pos`` (``kind``
    ``x`` or ``null``). The ε per item is keyed by its position only, so clean and steered items at the same
    position see the same noise."""
    dev = prior.device
    outs = []
    for s in range(0, mu.shape[0], micro):
        m, r, p = mu[s:s + micro].to(dev).float(), row[s:s + micro], pos[s:s + micro]
        cond = prior.cond(tokens[r].to(dev), p.to(dev), kind)
        x0 = prior.to_x(m)
        v = prior.velocity(cond)
        acc = torch.zeros(x0.shape[:2], device=dev)
        for i, t in enumerate(ts):
            e = torch.stack([prior.eps(1, (seed_key, int(pp), i))[0] for pp in p])
            tt = torch.full(x0.shape[:2], float(t), device=dev)
            acc += (v((1 - t) * x0 + t * e, tt) - (e - x0)).pow(2).mean(-1)
        outs.append((acc / len(ts)).cpu())
    return torch.cat(outs)


def zscore(x: Tensor, ref: Tensor) -> Tensor:
    """Per block: ``(x - mean(ref)) / std(ref)`` (``x``, ``ref`` ``[N, L]``)."""
    return (x - ref.mean(0)) / ref.std(0).clamp_min(1e-12)


def fd_standardized(ref: Tensor, x: Tensor) -> float:
    """FD between ``x`` and ``ref`` after standardizing both with ``ref``'s per-dim mean / std."""
    mu, sd = ref.mean(0), ref.std(0).clamp_min(1e-6)
    return float(frechet_distance(((ref - mu) / sd).double(), ((x - mu) / sd).double()))


def summarize(res: dict, *, clean: dict | None = None, loss: Tensor | None = None,
              clean_loss: Tensor | None = None) -> dict:
    """Scalar summary of one recorded run (optionally against the clean run)."""
    out: dict = {"n_items": int(res["row"].shape[0])}
    if "rel" in res:
        out["vae_rel_err"] = res["rel"].mean(0).tolist()
        out["vae_rate"] = res["rate"].mean(0).tolist()
    if loss is not None:
        out["prior_loss"] = loss.mean(0).tolist()
        if clean_loss is not None:
            z = zscore(loss, clean_loss)
            out["prior_loss_z"] = z.mean(0).tolist()
            out["prior_loss_z_all"] = float(z.mean())
    if clean is not None:
        for l, x in res["resid"].items():
            if x.shape[0] >= 2 and clean["resid"][l].shape[0] >= 2:
                out[f"fd_resid_{l}"] = fd_standardized(clean["resid"][l], x)
                out[f"rnorm_ratio_{l}"] = float(x.norm(dim=-1).mean() / clean["resid"][l].norm(dim=-1).mean())
    return out


def to_numpy(d: dict) -> dict:
    return {k: (v.numpy() if isinstance(v, Tensor) else v) for k, v in d.items() if not isinstance(v, dict)}
