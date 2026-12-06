"""The conditional trace prior p(z_1..L | x_{<=T}) as a steering instrument: VAE + DiT, g* SDE sampling only.

Every sampling path here is the canonical g* ancestral SDE (:func:`specdec_af.ldm.flow.ancestral_sample`), never
the Euler ODE. Paired draws (two conditions, or two starting states) tie the starting noise and the per-step noise
(``tie=2``), so their difference is driven by the condition / start alone.

Coordinates: ``z`` raw VAE latents ``[N, L, d]``; ``x`` the DiT's standardized coordinates (``LatentInterface``).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from specdec_af.ldm.data import ConditionSampler, batch_generator
from specdec_af.ldm.flow import ancestral_sample, clamped_velocity, partial_ancestral
from specdec_af.models.chunk_index import SLOT_OFFSETS

_SA, _EA = SLOT_OFFSETS["attn_proj_out"]
_SM, _EM = SLOT_OFFSETS["mlp_proj_out"]
TAG_EPS, TAG_STEP = 71, 72


def _cat_cond(a: dict, b: dict) -> dict:
    return {k: torch.cat([a[k], b[k]]) for k in ("ids", "visible", "T")}


class DiTPrior:
    def __init__(self, ldm, dit, vae, chunk_norm, sampler: ConditionSampler, *, steps: int = 50, seed: int = 0,
                 space: str = "option_d", micro: int = 256) -> None:
        self.ldm, self.dit, self.vae, self.cn, self.sampler = ldm, dit, vae, chunk_norm, sampler
        self.steps, self.seed, self.space, self.micro = steps, seed, space, micro
        self.W = sampler.cfg.W
        self.n_pos = int(getattr(getattr(dit, "cfg", None), "n_positions", self.W))

    @classmethod
    def load(cls, ldm_checkpoint: Path | str, *, device, steps: int = 50, seed: int = 0, weights: str = "ema",
             vae_checkpoint: Path | str | None = None) -> "DiTPrior":
        from specdec_af.ldm.data import ConditionConfig
        from specdec_af.ldm.train_ldm import load_ldm_checkpoint
        from specdec_af.training.checkpoint import load_vae_checkpoint
        ck = load_ldm_checkpoint(ldm_checkpoint, device=device)
        vpath = Path(vae_checkpoint or ck["config"].vae_checkpoint)
        ld = load_vae_checkpoint(vpath, device=device)
        sampler = ConditionSampler(ConditionConfig.from_dict(ck["config"].condition))
        self = cls(ck["ldm"], ck["ema"] if weights == "ema" else ck["ldm"].dit, ld["vae"], ld["chunk_norm"],
                   sampler, steps=steps, seed=seed, space=ld["mode"])
        self.meta = {"ldm_checkpoint": str(ldm_checkpoint), "ldm_step": ck["step"], "vae_checkpoint": str(vpath),
                     "vae_step": ld["step"], "weights": weights, "steps": steps, "sampler": "sde"}
        return self

    @property
    def device(self):
        return self.ldm.latents.mean.device

    # -- conditions ---------------------------------------------------------------------------------------------
    def cond(self, tokens: Tensor, pos: Tensor, kind: str = "x") -> dict:
        """Full-window condition (suffix, m = W - 1) of rows ``tokens [N, t]`` at ``pos [N]``; ``kind="null"`` is
        the all-[MASK] window (the unconditional prior, GLP's setting)."""
        if int(pos.max()) >= self.n_pos:
            raise ValueError(f"position {int(pos.max())} >= the DiT's {self.n_pos} positions")
        g = torch.Generator().manual_seed(0)    # the suffix draw at fixed m uses no randomness that matters
        c = self.sampler.sample(tokens, pos, generator=g, regime="null" if kind == "null" else "suffix",
                                m=None if kind == "null" else self.W - 1)
        return {k: c[k].to(self.device) for k in ("ids", "visible", "T")}

    def velocity(self, cond: dict):
        ctx = self.ldm.encode(cond)
        return lambda x, t: self.ldm(x, t, cond, ctx=ctx, dit=self.dit)

    # -- VAE ----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, chunks: Tensor) -> tuple[Tensor, Tensor]:
        """``chunks [N, L, D]`` raw → ``(mu, logvar) [N, L, d]``."""
        N, L, D = chunks.shape
        flat = chunks.reshape(N * L, D)
        bid = torch.arange(L, device=chunks.device).repeat(N)
        mus, lvs = [], []
        for s in range(0, flat.shape[0], self.micro):
            mu, lv = self.vae.encode(self.cn.forward_per_item(flat[s:s + self.micro], bid[s:s + self.micro]))
            mus.append(mu.float())
            lvs.append(lv.float())
        return torch.cat(mus).view(N, L, -1), torch.cat(lvs).view(N, L, -1)

    def decode_block(self, z: Tensor, l: int) -> Tensor:
        """``z [N, d]`` → raw chunk ``[N, D]`` of block ``l`` (differentiable; used under ``torch.func.jvp``)."""
        bid = torch.full((z.shape[0],), l, dtype=torch.long, device=z.device)
        out = self.vae.decode(z, bid).float()
        if self.space == "option_4":
            out = self.cn.invert_per_item(out, bid)
        return out

    @torch.no_grad()
    def writes(self, z: Tensor, blocks) -> dict[int, tuple[Tensor, Tensor]]:
        """Decoded writes ``{l: (a [N, d], m [N, d])}`` of raw latents ``z [N, L, d]``."""
        out = {}
        for l in blocks:
            c = torch.cat([self.decode_block(z[s:s + self.micro, l], l) for s in range(0, z.shape[0], self.micro)])
            out[l] = (c[:, _SA:_EA], c[:, _SM:_EM])
        return out

    def to_x(self, z: Tensor) -> Tensor:
        return self.ldm.latents.encode(z)

    def to_z(self, x: Tensor) -> Tensor:
        return self.ldm.latents.decode(x)

    # -- noise --------------------------------------------------------------------------------------------------
    def eps(self, N: int, key: tuple[int, ...], share: int = 1) -> Tensor:
        """``[N, L, d]`` noise; ``share = k`` repeats ``N // k`` draws ``k`` times (rows that share noise)."""
        L, d = self.ldm.latents.mean.shape
        if N % share:
            raise ValueError(f"N={N} not divisible by share={share}")
        e = torch.randn(N // share, L, d, generator=batch_generator(self.seed, TAG_EPS, *key))
        return e.repeat(share, 1, 1).to(self.device)

    def step_gen(self, key: tuple[int, ...]) -> torch.Generator:
        return batch_generator(self.seed, TAG_STEP, *key)

    # -- g* SDE draws -------------------------------------------------------------------------------------------
    @torch.no_grad()
    def sample_pair(self, cond_a: dict, cond_b: dict, key: tuple[int, ...], share: int = 1) -> tuple[Tensor, Tensor]:
        """Two full SDE samples (raw z) under ``cond_a`` / ``cond_b`` with common noise (start and every step).
        ``share = k``: the N items are k equal contiguous groups (e.g. rows) that also share noise."""
        N = cond_a["ids"].shape[0]
        e = self.eps(N, key, share)
        v = self.velocity(_cat_cond(cond_a, cond_b))
        x = ancestral_sample(v, torch.cat([e, e]), steps=self.steps, generator=self.step_gen(key), tie=2 * share)
        z = self.to_z(x)
        return z[:N], z[N:]

    @torch.no_grad()
    def sample(self, cond: dict, key: tuple[int, ...], share: int = 1) -> Tensor:
        N = cond["ids"].shape[0]
        x = ancestral_sample(self.velocity(cond), self.eps(N, key, share), steps=self.steps,
                             generator=self.step_gen(key), tie=share)
        return self.to_z(x)

    @torch.no_grad()
    def sdedit_pair(self, x0_a: Tensor, x0_b: Tensor, cond: dict, t0: float, key: tuple[int, ...], *,
                    clamp: Tensor | None = None, known: Tensor | None = None,
                    share: int = 1) -> tuple[Tensor, Tensor]:
        """Partial SDE denoise (from ``t0``) of two starts in DiT coordinates under one condition, common noise.
        ``clamp [L]`` / ``known [N, L, d]``: hold those block tokens at ``known`` with t = 0 (inpainting)."""
        N = x0_a.shape[0]
        e = self.eps(N, key, share)
        cond2 = _cat_cond(cond, cond)
        v = self.velocity(cond2)
        if clamp is not None:
            v = clamped_velocity(v, torch.cat([known, known]), clamp)
        x = partial_ancestral(v, torch.cat([x0_a, x0_b]), t0, steps=self.steps, eps=torch.cat([e, e]),
                              generator=self.step_gen(key), tie=2 * share)
        if clamp is not None:
            cm = clamp.to(x.device)[None, :, None]
            x = torch.where(cm, torch.cat([known, known]), x)
        return x[:N], x[N:]

    @torch.no_grad()
    def fm_loss(self, x0: Tensor, cond: dict, ts: tuple[float, ...], key: tuple[int, ...]) -> Tensor:
        """Flow-matching loss per item ``[N, L]`` (mean over dims and the fixed ``ts`` grid, fixed ε): the excess-loss
        typicality score of ``x0`` under the condition."""
        v = self.velocity(cond)
        out = torch.zeros(x0.shape[:2], device=x0.device)
        for i, t in enumerate(ts):
            e = self.eps(x0.shape[0], (*key, i))
            tt = torch.full(x0.shape[:2], float(t), device=x0.device)
            pred = v((1 - t) * x0 + t * e, tt)
            out += (pred - (e - x0)).pow(2).mean(-1)
        return out / len(ts)
