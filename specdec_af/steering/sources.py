"""Steering sources: what gets added at the acted-on positions (see ``steering_plan_1204.md``, Axis A).

    Constant        a fixed per-block write (DiffMean, amortized DiT directions)            alpha * v
    Contrast   (S1) D(x') - D(x): decoded SDE samples under the counterfactual window x' and the real x,
                    common noise; contextual, per position                                   alpha * delta
    Tangent    (S2) J_dec(mu) . [-t_s (v(z_t|x') - v(z_t|x))] * std: the concept field at the live state pushed
                    through the VAE decoder; two DiT evaluations, no sampling                alpha * delta
    PathSteer  (S4) SDEdit (from t*) of (1 - s) z_live + s z_cf against the same SDEdit of z_live, common noise;
                    s = alpha (the path parameter)                                           D(path(s)) - D(path(0))
    ProjectInpaint  GLP analogue: m_L += alpha v in the live chunk, re-encode, re-noise block L to t0 with the other
                    blocks clamped (t = 0), SDE denoise, decode block L; ``ref="live"`` writes it (GLP: replaces the
                    activation), ``ref="paired"`` adds D(proj(alpha)) - D(proj(0)).
    Substitute (S0) the decoded writes of an SDE sample under x' (control; mode "sub").
    ProjectConsequence  GLP analogue, consistent version (12-05): the probe pass runs WITH alpha v added at block L
                    (so blocks > L are the model's own recompute), the whole steered trace is re-noised to t0 and
                    SDE-denoised (all 16 blocks), paired with the same on the unsteered trace; the write at block L is
                    r̂_{L+1}(proj steered) - r̂_{L+1}(proj unsteered).

``inject="resid"`` (Contrast, Tangent; Scott's recipe): instead of one write per block in scope, ONE write at the
output of the target block L: the residual difference r̂_{L+1}(z') - r̂_{L+1}(z) = sum_{l<=L} (a_l + m_l)(z') -
(a_l + m_l)(z) of the decoded traces (boundary_in excluded: the token embedding is the same in both). ``blocks``
must then be ``[L]``.

Counterfactual windows (Axis C): :class:`Counterfactual` (prepend text after BOS / at an index, or replace tokens).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from specdec_af.models.chunk_index import SLOT_OFFSETS
from specdec_af.steering.hooks import StepCtx
from specdec_af.steering.prior import DiTPrior

_SA, _EA = SLOT_OFFSETS["attn_proj_out"]
_SM, _EM = SLOT_OFFSETS["mlp_proj_out"]


# ----------------------------------------------------------------------
# Counterfactual windows
# ----------------------------------------------------------------------

@dataclass
class Counterfactual:
    """``x -> x'``. ``insert`` (token ids) goes in at index ``at`` (1 = right after BOS): positions after it shift by
    ``len(insert)``. ``replace`` maps token id -> token id at every occurrence at index >= ``replace_from``
    (no shift)."""
    insert: tuple[int, ...] = ()
    at: int = 1
    replace: dict = field(default_factory=dict)
    replace_from: int = 0

    @property
    def shift(self) -> int:
        return len(self.insert)

    def __call__(self, tokens: Tensor) -> Tensor:
        out = tokens
        if self.replace:
            out = out.clone()
            tail = out[:, self.replace_from:]
            src = tail.clone()
            for a, b in self.replace.items():
                tail[src == int(a)] = int(b)
        if self.insert:
            ins = torch.tensor(self.insert, dtype=out.dtype, device=out.device)[None].expand(out.shape[0], -1)
            out = torch.cat([out[:, :self.at], ins, out[:, self.at:]], 1)
        return out

    def is_identity(self) -> bool:
        return not self.insert and all(int(a) == int(b) for a, b in self.replace.items())


def _items(ctx: StepCtx, cf: Counterfactual | None = None) -> tuple[Tensor, Tensor]:
    """Row-major items (row b, column j): tokens ``[B * n, t]`` and positions ``[B * n]``."""
    B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
    tok = ctx.tokens if cf is None else cf(ctx.tokens)
    pos = ctx.pos + (0 if cf is None else cf.shift)
    return tok.repeat_interleave(n, 0), pos.repeat(B)


def _scale(d: dict[int, tuple[Tensor, Tensor]], alphas: Tensor, B: int, n: int) -> dict:
    a = alphas.view(B, 1, 1)
    return {l: (None if da is None else a * da.view(B, n, -1), a * dm.view(B, n, -1)) for l, (da, dm) in d.items()}


def _delta(wa: dict, wb: dict) -> dict:
    return {l: (wa[l][0] - wb[l][0], wa[l][1] - wb[l][1]) for l in wa}


def _resid(d: dict, L: int) -> dict:
    """Per-block write deltas ``{l: (da, dm)}`` for l <= L -> one residual write at block L ``{L: (None, sum)}``."""
    tot = sum(da + dm for l, (da, dm) in d.items() if l <= L)
    return {L: (None, tot)}


def _check_inject(inject: str, blocks: list[int]) -> None:
    if inject not in ("blocks", "resid"):
        raise ValueError(f"inject={inject!r}")
    if inject == "resid" and len(blocks) != 1:
        raise ValueError("inject='resid' takes one target block")


# ----------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------

class Constant:
    """Fixed per-block writes ``{l: (va [d] | None, vm [d])}`` scaled by alpha."""
    needs_live, mode = False, "add"

    def __init__(self, vecs: dict[int, tuple[Tensor | None, Tensor]]) -> None:
        self.vecs = vecs

    def writes(self, ctx: StepCtx) -> dict:
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        a = ctx.alphas.view(B, 1, 1)
        out = {}
        for l, (va, vm) in self.vecs.items():
            out[l] = (None if va is None else a * va.to(a.device).view(1, 1, -1).expand(B, n, -1),
                      a * vm.to(a.device).view(1, 1, -1).expand(B, n, -1))
        return out


class Contrast:
    """S1: ``alpha * (D(z | x') - D(z | x))``, z the g* SDE sample, noise shared across x / x' and across rows."""
    needs_live, mode = False, "add"

    def __init__(self, prior: DiTPrior, cf: Counterfactual, blocks, *, ref: str = "x", inject: str = "blocks") -> None:
        self.prior, self.cf, self.blocks, self.ref, self.inject = prior, cf, sorted(blocks), ref, inject
        _check_inject(inject, self.blocks)

    def writes(self, ctx: StepCtx) -> dict:
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        tok_x, pos_x = _items(ctx)
        tok_c, pos_c = _items(ctx, self.cf)
        cx = self.prior.cond(tok_x, pos_x, "null" if self.ref == "null" else "x")
        cc = self.prior.cond(tok_c, pos_c)
        z_c, z_x = self.prior.sample_pair(cc, cx, key=(ctx.step, int(ctx.pos[0])), share=B)
        dec = range(self.blocks[0] + 1) if self.inject == "resid" else self.blocks
        d = _delta(self.prior.writes(z_c, dec), self.prior.writes(z_x, dec))
        if self.inject == "resid":
            d = _resid(d, self.blocks[0])
        return _scale(d, ctx.alphas, B, n)


class Substitute:
    """S0 (control): overwrite a, m with the decoded writes of one SDE sample under x' (alphas ignored)."""
    needs_live, mode = False, "sub"

    def __init__(self, prior: DiTPrior, cf: Counterfactual | None, blocks) -> None:
        self.prior, self.cf, self.blocks = prior, cf, sorted(blocks)

    def writes(self, ctx: StepCtx) -> dict:
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        tok, pos = _items(ctx, self.cf)
        z = self.prior.sample(self.prior.cond(tok, pos), key=(ctx.step, int(ctx.pos[0])), share=B)
        return {l: (a.view(B, n, -1), m.view(B, n, -1)) for l, (a, m) in self.prior.writes(z, self.blocks).items()}


class Tangent:
    """S2: the concept field at the live state, ``-t_s (v(x_t | x') - v(x_t | x))`` (the x̂₀ difference), mapped to raw
    latents and pushed through the VAE decoder Jacobian (``torch.func.jvp``). ``jvp=False``: the finite difference
    ``D(mu + dz) - D(mu)`` instead (the full, non-linearized decoder response)."""
    needs_live, mode = True, "add"

    def __init__(self, prior: DiTPrior, cf: Counterfactual, blocks, *, t_s: float = 0.2, jvp: bool = True,
                 inject: str = "blocks") -> None:
        if not 0.0 < t_s <= 1.0:
            raise ValueError(f"t_s={t_s} outside (0, 1]")
        self.prior, self.cf, self.blocks, self.t_s, self.jvp = prior, cf, sorted(blocks), t_s, jvp
        self.inject = inject
        _check_inject(inject, self.blocks)

    def dz(self, ctx: StepCtx) -> tuple[Tensor, Tensor]:
        """``(mu, dz)`` raw ``[N, L, d]``: the live posterior mean and the concept displacement at it."""
        pr = self.prior
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        mu, _ = pr.encode(ctx.live.reshape(B * n, *ctx.live.shape[2:]))
        x0 = pr.to_x(mu)
        e = pr.eps(B * n, key=(ctx.step, int(ctx.pos[0])), share=B)
        xt = (1 - self.t_s) * x0 + self.t_s * e
        tok_x, pos_x = _items(ctx)
        tok_c, pos_c = _items(ctx, self.cf)
        from specdec_af.steering.prior import _cat_cond
        v = pr.velocity(_cat_cond(pr.cond(tok_c, pos_c), pr.cond(tok_x, pos_x)))
        with torch.no_grad():
            vv = v(torch.cat([xt, xt]), torch.full((2 * B * n, x0.shape[1]), self.t_s, device=x0.device))
        dx0 = -self.t_s * (vv[:B * n] - vv[B * n:])
        lat = pr.ldm.latents
        dz = torch.where(lat.keep, dx0 * lat.std, torch.zeros_like(dx0))
        return mu, dz

    def writes(self, ctx: StepCtx) -> dict:
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        mu, dz = self.dz(ctx)
        out = {}
        for l in (range(self.blocks[0] + 1) if self.inject == "resid" else self.blocks):
            if self.jvp:
                f = lambda z, _l=l: self.prior.decode_block(z, _l)
                _, dc = torch.func.jvp(f, (mu[:, l],), (dz[:, l],))
            else:
                with torch.no_grad():
                    dc = self.prior.decode_block(mu[:, l] + dz[:, l], l) - self.prior.decode_block(mu[:, l], l)
            out[l] = (dc[:, _SA:_EA].detach(), dc[:, _SM:_EM].detach())
        if self.inject == "resid":
            out = _resid(out, self.blocks[0])
        return _scale(out, ctx.alphas, B, n)


class PathSteer:
    """S4: path in the DiT's coordinates from the live state toward a counterfactual sample, re-projected by a partial
    g* SDE denoise from ``t_star`` under ``denoise_cond`` (``x``, ``cf`` or ``null``). Row strength s = alpha."""
    needs_live, mode = True, "add"

    def __init__(self, prior: DiTPrior, cf: Counterfactual, blocks, *, t_star: float = 0.5,
                 denoise_cond: str = "x") -> None:
        self.prior, self.cf, self.blocks, self.t_star, self.dc = prior, cf, sorted(blocks), t_star, denoise_cond

    def writes(self, ctx: StepCtx) -> dict:
        pr = self.prior
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        key = (ctx.step, int(ctx.pos[0]))
        mu, _ = pr.encode(ctx.live.reshape(B * n, *ctx.live.shape[2:]))
        x_live = pr.to_x(mu)
        tok_c, pos_c = _items(ctx, self.cf)
        cc = pr.cond(tok_c, pos_c)
        x_cf = pr.to_x(pr.sample(cc, key=(*key, 1), share=B))
        s = ctx.alphas.repeat_interleave(n).view(-1, 1, 1)
        x_s = x_live + s * (x_cf - x_live)
        if self.dc == "cf":
            cond = cc
        else:
            tok_x, pos_x = _items(ctx)
            cond = pr.cond(tok_x, pos_x, "null" if self.dc == "null" else "x")
        out_s, out_0 = pr.sdedit_pair(x_s, x_live, cond, self.t_star, key, share=B)
        d = _delta(pr.writes(pr.to_z(out_s), self.blocks), pr.writes(pr.to_z(out_0), self.blocks))
        return {l: (da.view(B, n, -1), dm.view(B, n, -1)) for l, (da, dm) in d.items()}


class ProjectInpaint:
    """GLP analogue at one block: residual vector ``vec`` added to m_L of the live chunk, block L re-encoded and
    inpainted (others clamped to their live latents at t = 0) by a partial SDE denoise from ``t0``."""
    needs_live, mode = True, "add"

    def __init__(self, prior: DiTPrior, vec: Tensor, block: int, *, t0: float = 0.5, cond: str = "x",
                 ref: str = "live") -> None:
        if ref not in ("live", "paired"):
            raise ValueError(f"ref={ref!r}")
        self.prior, self.vec, self.block, self.t0, self.cond_kind, self.ref = prior, vec, block, t0, cond, ref

    def writes(self, ctx: StepCtx) -> dict:
        pr, L = self.prior, self.block
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        live = ctx.live.reshape(B * n, *ctx.live.shape[2:])
        steered = live.clone()
        s = ctx.alphas.repeat_interleave(n).view(-1, 1)
        steered[:, L, _SM:_EM] += s * self.vec.to(live.device)
        mu_s, _ = pr.encode(steered)    # only block L differs (ChunkNorm is per block, so encode the full trace)
        mu_0, _ = pr.encode(live)
        x_0 = pr.to_x(mu_0)
        x_s = x_0.clone()
        x_s[:, L] = pr.to_x(mu_s)[:, L]
        clamp = torch.ones(live.shape[1], dtype=torch.bool)
        clamp[L] = False
        tok_x, pos_x = _items(ctx)
        cond = pr.cond(tok_x, pos_x, "null" if self.cond_kind == "null" else "x")
        out_s, out_0 = pr.sdedit_pair(x_s, x_0, cond, self.t0, (ctx.step, int(ctx.pos[0])), clamp=clamp,
                                      known=x_0, share=B)
        w_s = pr.writes(pr.to_z(out_s), [L])[L]
        if self.ref == "paired":
            w_0 = pr.writes(pr.to_z(out_0), [L])[L]
            da, dm = w_s[0] - w_0[0], w_s[1] - w_0[1]
        else:
            da, dm = w_s[0] - live[:, L, _SA:_EA], w_s[1] - live[:, L, _SM:_EM]
        return {L: (da.view(B, n, -1), dm.view(B, n, -1))}


class ProjectConsequence:
    """GLP analogue, consistent version. ``probe_writes`` adds ``alpha * vec`` at block L's output in a probe pass, so
    the hooks hand over both the unsteered live trace (``ctx.live``) and the steered one (``ctx.live_steered``), whose
    blocks > L are the model's own recompute. Both are encoded, re-noised to ``t0`` with common noise and SDE-denoised
    jointly (all blocks) under ``cond`` (``x`` or ``null``); the write at block L is the residual difference
    r̂_{L+1}(proj steered) - r̂_{L+1}(proj unsteered). ``diag`` collects, per row, ||mu_steered - mu_live|| / ||mu_live||
    per block before any denoising (does the encoder see the edit at all?)."""
    needs_live, mode = True, "add"

    def __init__(self, prior: DiTPrior, vec: Tensor, block: int, *, t0: float = 0.5, cond: str = "x") -> None:
        self.prior, self.vec, self.block, self.t0, self.cond_kind = prior, vec, block, t0, cond
        self.diag: list[Tensor] = []

    def probe_writes(self, ctx: StepCtx) -> dict:
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        v = self.vec.to(ctx.alphas.device).view(1, 1, -1)
        return {self.block: (None, ctx.alphas.view(B, 1, 1) * v.expand(B, n, -1))}

    def writes(self, ctx: StepCtx) -> dict:
        pr, L = self.prior, self.block
        B, n = ctx.tokens.shape[0], ctx.pos.shape[0]
        mu_0, _ = pr.encode(ctx.live.reshape(B * n, *ctx.live.shape[2:]))
        mu_s, _ = pr.encode(ctx.live_steered.reshape(B * n, *ctx.live_steered.shape[2:]))
        rel = (mu_s - mu_0).norm(dim=-1) / mu_0.norm(dim=-1).clamp_min(1e-12)       # [N, n_blocks]
        self.diag.append(rel.view(B, n, -1).mean(1).cpu())
        tok_x, pos_x = _items(ctx)
        cond = pr.cond(tok_x, pos_x, "null" if self.cond_kind == "null" else "x")
        out_s, out_0 = pr.sdedit_pair(pr.to_x(mu_s), pr.to_x(mu_0), cond, self.t0, (ctx.step, int(ctx.pos[0])),
                                      share=B)
        dec = range(L + 1)
        d = _resid(_delta(pr.writes(pr.to_z(out_s), dec), pr.writes(pr.to_z(out_0), dec)), L)
        return {L: (None, d[L][1].view(B, n, -1))}

    def diag_per_row(self) -> Tensor | None:
        """``[B, n_blocks]`` mean relative latent shift per row over the steps so far."""
        return torch.stack(self.diag).mean(0) if self.diag else None
