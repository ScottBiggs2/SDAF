"""rev-8 latent DiT (D2, D3, D10): 12 block tokens, cross-attention to the prefix + adaLN-Zero.

Input z_t ``[B, 12, d_latent]`` → ``Linear(d_latent, d)`` + learned depth
embedding ``[12, d]``. Per-token conditioning vector::

    c_tok [B, 12, d] = t_embed(t_tok) + T_embed(T) + pool_proj(mean_W(encoder states))

``t_tok`` is ``[B, 12]`` (per-token t is native). T enters here because
MDLM is RoPE-only. **Null condition** (no visible slot — the all-[MASK]
window) also drops T: ``T_embed`` has one extra "null" row, so the null
branch models the unconditional E = p(Z_T), as the brainstorm (§2) requires,
not p(Z_T | T).

Each block (PixArt-α ordering):
  1. adaLN-Zero(c_tok) → self-attention over the 12 tokens → gated residual;
  2. LN → cross-attention (queries from tokens; K/V = separate projections of
     all W encoder states; output projection zero-init) → residual (unmodulated,
     so UCE/TIME-style K/V edits stay closed-form);
  3. adaLN-Zero(c_tok) → SwiGLU MLP → gated residual.
Final: adaLN(shift, scale) → zero-init ``Linear(d, d_latent)`` → v. At init v ≡ 0.

**Pre-start slots** (D18, ``mask_prestart``): slot j holds position T−W+1+j;
slots with a negative position do not exist, so they are masked out of the
cross-attention keys (and, via :class:`LatentLDM`, out of the encoder's
attention). "Absent" stays distinct from "hidden" ([MASK] inside the
sequence, which is attended). Null rows keep every slot: masking by T would
leak T into the unconditional branch.

Llama family (``n_tokens`` = 16 blocks): ``trim_hidden_prefix`` narrows the keys to the span from the first
visible slot to x_T (a null row keeps only x_T's [MASK] slot; pooling follows), and ``bucket_ctx_caps``
projects cross-attention K/V only over each row's span bucket (exact; K/V over all W slots would otherwise
be most of the DiT's FLOPs). Both default off, so the GPT-2 path is unchanged.

``self_attn_mask="diag"`` makes blocks independent given the condition (the
Stage-7 per-block baseline). Interp hooks: ``return_attn`` (manual attention
path; self ``[B, H, 12, 12]`` and cross ``[B, H, 12, W]`` per layer) and
``return_resid`` (token states before/after each layer and the per-layer
deltas). SDPA otherwise.

:class:`LatentLDM` pairs the frozen prefix encoder with the DiT and samples
(Euler ODE + CFG with the exact training null).

Scale-2 :class:`LatentInterface` (identity by default, so older checkpoints are
unchanged): the DiT models ``(μ − mean) / std`` per block and dim, every dim. The
dead-dim mask (``drop_dead``) was **removed on 2026-11-28** (``dead_dim_ablation_1128.md``):
dims at the free-bits floor are not posterior collapse (free bits makes up to the
floor free, so they still carry information; S2 had AU 256/256), and with the mask on,
``sample`` left masked coordinates at ε where training had t·ε. The ``keep`` buffer
stays only so pre-11-28 checkpoints load and decode as trained. ``objective="regress"`` is the deterministic baseline: one forward at
t = 1 from a zero input predicts the standardized μ directly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from specdec_af.ldm.flow import ancestral_sample, cfg_combine, euler_sample
from specdec_af.ldm.prefix_block import TimestepEmbedder
from specdec_af.models.chunk_index import N_LAYERS_DEFAULT


@dataclass
class DiTConfig:
    d_latent: int = 128
    n_tokens: int = N_LAYERS_DEFAULT   # one token per traced block (GPT-2 12, Llama-3.2-1B 16)
    depth: int = 12
    d_model: int = 384
    n_heads: int = 6
    mlp_hidden: int | None = None
    d_cond: int = 768        # encoder hidden size
    n_positions: int = 256   # T ∈ [0, n_positions); row n_positions = null
    ctx_len: int = 256       # condition window W (slot W-1 = x_T); D18: = seq_len
    self_attn_mask: str = "full"
    mask_prestart: bool = True  # D18; checkpoints saved before it load with False
    trim_hidden_prefix: bool = False  # Llama conditioner: also drop the hidden slots before the first visible one
    bucket_ctx_caps: tuple | None = None  # cross-attention K/V over span buckets (exact; None = all W slots)

    @classmethod
    def from_dict(cls, d: dict | None, **over) -> "DiTConfig":
        return cls(**{**(d or {}), **over})

    @property
    def hidden(self) -> int:
        return self.mlp_hidden or int(math.ceil(8 * self.d_model / 3 / 64) * 64)


def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift


def _attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None, return_attn: bool):
    """``q`` ``[B, H, Sq, Dh]``; ``mask`` bool, broadcastable to ``[B, H, Sq, Sk]`` (True = attend)."""
    if not return_attn:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask), None
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    p = s.softmax(-1)
    return p @ v, p


class SelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int) -> None:
        super().__init__()
        self.h = n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x: Tensor, mask: Tensor | None, return_attn: bool):
        B, S, d = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        o, p = _attend(q, k, v, mask, return_attn)
        return self.out(o.transpose(1, 2).reshape(B, S, d)), p


class CrossAttention(nn.Module):
    def __init__(self, d: int, d_kv: int, n_heads: int) -> None:
        super().__init__()
        self.h = n_heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d_kv, d)
        self.v = nn.Linear(d_kv, d)
        self.out = nn.Linear(d, d)

    def forward(self, x: Tensor, ctx: Tensor, key_mask: Tensor | None, return_attn: bool,
                caps: tuple[int, ...] | None = None):
        """``key_mask [B, W]`` bool (True = attend) or None. ``caps``: the keys are a suffix of the window
        (``key_mask[b] = j >= first_b``, true for both key rules here), so rows are bucketed by span length
        and K/V are projected only over each bucket's last ``cap`` slots — exact, and the K/V projections
        over all W slots otherwise dominate the DiT's cost."""
        B, S, d = x.shape
        W = ctx.shape[1]
        if caps and key_mask is not None and not return_attn:
            first = key_mask.int().argmax(1)
            lens = W - first
            out, lo = None, 0
            for cap in sorted({min(c, W) for c in caps} | {W}):
                sel = ((lens > lo) & (lens <= cap)).nonzero().squeeze(1)
                lo = cap
                if sel.numel() == 0:
                    continue
                cb, kb = ctx[sel][:, W - cap:], key_mask[sel][:, W - cap:]
                qb = self.q(x[sel]).view(len(sel), S, self.h, -1).transpose(1, 2)
                kk = self.k(cb).view(len(sel), cap, self.h, -1).transpose(1, 2)
                vv = self.v(cb).view(len(sel), cap, self.h, -1).transpose(1, 2)
                ob, _ = _attend(qb, kk, vv, kb[:, None, None, :], False)
                if out is None:
                    out = ob.new_zeros(B, self.h, S, ob.shape[-1])
                out[sel] = ob
            return self.out(out.transpose(1, 2).reshape(B, S, d)), None
        q = self.q(x).view(B, S, self.h, -1).transpose(1, 2)
        k = self.k(ctx).view(B, W, self.h, -1).transpose(1, 2)
        v = self.v(ctx).view(B, W, self.h, -1).transpose(1, 2)
        o, p = _attend(q, k, v, None if key_mask is None else key_mask[:, None, None, :], return_attn)
        return self.out(o.transpose(1, 2).reshape(B, S, d)), p


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d, hidden)
        self.w3 = nn.Linear(d, hidden)
        self.w2 = nn.Linear(hidden, d)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class DiTBlock(nn.Module):
    def __init__(self, cfg: DiTConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(d, cfg.n_heads)
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        self.cross = CrossAttention(d, cfg.d_cond, cfg.n_heads)
        self.norm3 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(d, cfg.hidden)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

    def forward(self, x: Tensor, c: Tensor, ctx: Tensor, mask: Tensor | None, return_attn: bool,
                key_mask: Tensor | None = None, caps: tuple[int, ...] | None = None):
        sh1, sc1, g1, sh2, sc2, g2 = self.adaLN(c).chunk(6, dim=-1)
        a, p_self = self.attn(_modulate(self.norm1(x), sh1, sc1), mask, return_attn)
        x = x + g1 * a
        ca, p_cross = self.cross(self.norm2(x), ctx, key_mask, return_attn, caps)
        x = x + ca
        x = x + g2 * self.mlp(_modulate(self.norm3(x), sh2, sc2))
        return x, p_self, p_cross


def slot_exists(T: Tensor, null: Tensor, W: int) -> Tensor:
    """``[B, W]`` bool: slot j holds position T−W+1+j ≥ 0 (the sampler's ``in_seq``); all True for
    null rows, whose T is dropped."""
    j = torch.arange(W, device=T.device)
    return (T[:, None] - (W - 1) + j >= 0) | null[:, None]


def context_keys(T: Tensor, null: Tensor, visible: Tensor | None, W: int, *, mask_prestart: bool = True,
                 trim_hidden_prefix: bool = False) -> Tensor | None:
    """``[B, W]`` bool of the slots that are keys (encoder attention and DiT cross-attention), or None (all).

    ``trim_hidden_prefix``: keys are the slots from the first visible one to x_T (slot W-1); a null row keeps
    only x_T's [MASK] slot. The dropped slots are pre-start (absent) or hidden-before-everything, and carry no
    information beyond their count, which the DiT's ``T`` embedding and slot embedding already give. Otherwise
    D18 (:func:`slot_exists`, or None when ``mask_prestart`` is off)."""
    if not trim_hidden_prefix:
        return slot_exists(T, null, W) if mask_prestart else None
    j = torch.arange(W, device=T.device)
    first = torch.where(visible.any(-1), visible.int().argmax(-1), torch.full_like(T, W - 1))
    return j[None] >= first[:, None]


def _pool(ctx: Tensor, visible: Tensor | None) -> Tensor:
    """Mean of ``ctx`` over visible slots ([MASK] padding excluded); all slots for null rows."""
    if visible is None:
        return ctx.mean(1)
    w = visible.to(ctx.dtype)
    w = torch.where(w.sum(1, keepdim=True) > 0, w, torch.ones_like(w))
    return (ctx * w[..., None]).sum(1) / w.sum(1, keepdim=True)


class LatentDiT(nn.Module):
    def __init__(self, cfg: DiTConfig) -> None:
        super().__init__()
        if cfg.self_attn_mask not in ("full", "diag"):
            raise ValueError(f"self_attn_mask={cfg.self_attn_mask!r}; expected 'full' or 'diag'")
        self.cfg = cfg
        d = cfg.d_model
        self.in_proj = nn.Linear(cfg.d_latent, d)
        self.depth_embed = nn.Parameter(torch.zeros(cfg.n_tokens, d))
        self.t_embed = TimestepEmbedder(d)
        self.T_embed = nn.Embedding(cfg.n_positions + 1, d)
        self.pool_proj = nn.Linear(cfg.d_cond, d)
        # Learned slot embedding on the cross-attention keys/values. The encoder's RoPE only
        # acts inside its own attention, so without this the window is an unordered set to
        # the DiT and x_T is lost among the visible tokens as m grows (Stage-6 finding).
        self.ctx_pos = nn.Parameter(torch.zeros(cfg.ctx_len, cfg.d_cond))
        self.blocks = nn.ModuleList(DiTBlock(cfg) for _ in range(cfg.depth))
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.final = nn.Linear(d, cfg.d_latent)
        mask = torch.eye(cfg.n_tokens, dtype=torch.bool) if cfg.self_attn_mask == "diag" else None
        self.register_buffer("attn_mask", mask, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        def _basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.apply(_basic)
        nn.init.normal_(self.depth_embed, std=0.02)
        nn.init.normal_(self.T_embed.weight, std=0.02)
        nn.init.normal_(self.ctx_pos, std=0.02)
        for lin in (self.t_embed.mlp[0], self.t_embed.mlp[2]):
            nn.init.normal_(lin.weight, std=0.02)
        for blk in self.blocks:
            nn.init.zeros_(blk.adaLN[-1].weight)
            nn.init.zeros_(blk.adaLN[-1].bias)
            nn.init.zeros_(blk.cross.out.weight)
            nn.init.zeros_(blk.cross.out.bias)
        for lin in (self.final_adaLN[-1], self.final):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, z_t: Tensor, t: Tensor, ctx: Tensor, T: Tensor, null: Tensor, *,
                visible: Tensor | None = None, key_mask: Tensor | None = None, return_attn: bool = False,
                return_resid: bool = False):
        """``z_t [B, 12, d_latent]``, ``t [B, 12]`` (or ``[B]``), ``ctx [B, W, d_cond]``,
        ``T [B]`` long, ``null [B]`` bool, ``visible [B, W]`` bool (pooling mask; all slots if
        None or none visible), ``key_mask [B, W]`` bool (None: derived from ``T`` / ``visible`` by
        :func:`context_keys`) → v ``[B, 12, d_latent]`` (+ aux dict if hooks requested)."""
        B, n, _ = z_t.shape
        if ctx.shape[1] != self.cfg.ctx_len:
            raise ValueError(f"ctx window {ctx.shape[1]} != DiTConfig.ctx_len {self.cfg.ctx_len}")
        if t.dim() == 1:
            t = t[:, None].expand(B, n)
        if key_mask is None:
            key_mask = context_keys(T, null, visible, self.cfg.ctx_len, mask_prestart=self.cfg.mask_prestart,
                                    trim_hidden_prefix=self.cfg.trim_hidden_prefix)
        if self.cfg.trim_hidden_prefix:
            visible = key_mask if visible is None else torch.where(null[:, None], key_mask, visible)  # null rows: their one key
        elif visible is None:
            visible = key_mask  # no pooling mask given: pool over the slots that exist
        T_idx = torch.where(null, torch.full_like(T, self.cfg.n_positions), T)
        c = (self.t_embed(1000.0 * t.reshape(-1)).view(B, n, -1)
             + self.T_embed(T_idx)[:, None] + self.pool_proj(_pool(ctx, visible))[:, None])
        ctx = ctx + self.ctx_pos
        x = self.in_proj(z_t) + self.depth_embed
        aux = {"self_attn": [], "cross_attn": [], "resid": [x], "delta": []} if (return_attn or return_resid) else None
        for blk in self.blocks:
            x_new, p_self, p_cross = blk(x, c, ctx, self.attn_mask, return_attn, key_mask, self.cfg.bucket_ctx_caps)
            if aux is not None:
                if return_attn:
                    aux["self_attn"].append(p_self)
                    aux["cross_attn"].append(p_cross)
                if return_resid:
                    aux["resid"].append(x_new)
                    aux["delta"].append(x_new - x)
            x = x_new
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        v = self.final(_modulate(self.final_norm(x), shift, scale))
        return (v, aux) if aux is not None else v


class LatentLDM(nn.Module):
    """Frozen prefix encoder + :class:`LatentDiT`. ``cond`` = the dict from
    :func:`specdec_af.ldm.data.condition_batch` (``ids``, ``visible``, ``T``)."""

    def __init__(self, encoder: nn.Module, dit: LatentDiT, *, mask_id: int = 50257, objective: str = "flow") -> None:
        super().__init__()
        if objective not in ("flow", "regress"):
            raise ValueError(f"objective must be 'flow' or 'regress', got {objective!r}")
        self.encoder, self.dit, self.mask_id, self.objective = encoder, dit, mask_id, objective
        self.latents = LatentInterface(dit.cfg.n_tokens, dit.cfg.d_latent)

    def encode(self, cond: dict) -> Tensor:
        """Encoder states for ``cond``; pre-start slots are masked out of its attention (D18)."""
        key_mask = self.key_mask(cond)
        with torch.set_grad_enabled(torch.is_grad_enabled() and getattr(self.encoder, "trainable", False)):
            return self.encoder(cond["ids"], key_mask=key_mask)

    def key_mask(self, cond: dict) -> Tensor | None:
        c = self.dit.cfg
        return context_keys(cond["T"], ~cond["visible"].any(-1), cond["visible"], cond["ids"].shape[1],
                            mask_prestart=c.mask_prestart, trim_hidden_prefix=c.trim_hidden_prefix)

    def forward(self, z_t: Tensor, t: Tensor, cond: dict, *, ctx: Tensor | None = None,
                dit: LatentDiT | None = None, **kw):
        ctx = self.encode(cond) if ctx is None else ctx
        null = ~cond["visible"].any(-1)
        return (dit or self.dit)(z_t, t, ctx, cond["T"], null, visible=cond["visible"],
                                 key_mask=self.key_mask(cond), **kw)

    def null_cond(self, cond: dict) -> dict:
        ids = torch.full_like(cond["ids"], self.mask_id)
        return {"ids": ids, "visible": torch.zeros_like(cond["visible"]), "T": cond["T"]}

    @torch.no_grad()
    def sample(self, cond: dict, noise: Tensor, *, steps: int = 50, cfg_w: float = 1.0,
               dit: LatentDiT | None = None, sampler: str = "ode",
               generator: torch.Generator | None = None) -> Tensor:
        """Euler ODE t = 1 → 0 from ``noise`` (fixed noise gives paired comparisons), returned in raw
        VAE coordinates (through :class:`LatentInterface`). ``cfg_w = 1`` is the plain conditional
        model; ``dit`` overrides (e.g. EMA weights). ``objective="regress"``: one forward at t = 1 from
        zeros (``noise`` only sets the shape; CFG combines the two predictions the same way).
        ``sampler="sde"``: the g* reverse SDE (:func:`~specdec_af.ldm.flow.ancestral_sample`, exact Gaussian-posterior
        steps; same marginals as the ODE at the optimum), fresh noise per step from ``generator``."""
        ctx = self.encode(cond)
        nc = self.null_cond(cond) if cfg_w != 1.0 else None
        ctx_null = self.encode(nc) if nc is not None else None

        def v(x, t):
            out = self(x, t, cond, ctx=ctx, dit=dit)
            return out if nc is None else cfg_combine(out, self(x, t, nc, ctx=ctx_null, dit=dit), cfg_w)
        if self.objective == "regress":
            x = v(torch.zeros_like(noise), torch.ones(noise.shape[:2], device=noise.device))
        else:
            if sampler == "ode":
                x = euler_sample(v, noise, steps=steps)
            elif sampler == "sde":
                x = ancestral_sample(v, noise, steps=steps, generator=generator)
            else:
                raise ValueError(f"sampler must be 'ode' or 'sde', not {sampler!r}")
        return self.latents.decode(x)


class LatentInterface(nn.Module):
    """Raw VAE coordinates ↔ DiT coordinates: per-(block, dim) standardization.

    Buffers ``mean``, ``std`` ``[n, d]`` and ``keep`` ``[n, d]`` bool; the default is the identity.
    ``keep`` is always all-True for new fits (the dead-dim mask was removed 2026-11-28); a False entry
    only appears in pre-11-28 checkpoints, where it pins that dim to 0 / decodes it to its mean.
    """

    def __init__(self, n_tok: int, d_latent: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_tok, d_latent))
        self.register_buffer("std", torch.ones(n_tok, d_latent))
        self.register_buffer("keep", torch.ones(n_tok, d_latent, dtype=torch.bool))

    @property
    def is_identity(self) -> bool:
        return bool(self.keep.all() and (self.mean == 0).all() and (self.std == 1).all())

    def encode(self, z: Tensor) -> Tensor:
        return torch.where(self.keep, (z - self.mean) / self.std, torch.zeros_like(z))

    def decode(self, x: Tensor) -> Tensor:
        return torch.where(self.keep, x * self.std + self.mean, self.mean.expand_as(x))

    @torch.no_grad()
    def fit(self, mu: Tensor) -> dict:
        """Per-(block, dim) standardization from export rows ``mu`` ``[N, n, d]``: ``mean`` and ``std`` of μ
        (``std`` clamped at 1e-3); every dim kept. Returns a summary."""
        mu = mu.double()
        raw_std = mu.std(0)
        self.mean.copy_(mu.mean(0).float())
        self.std.copy_(raw_std.clamp_min(1e-3).float())
        self.keep.fill_(True)
        return {"n_rows": int(mu.shape[0]), "dims": int(self.keep.numel()),
                "std_median": float(self.std.median()), "std_min": float(raw_std.min()),
                "n_std_clamped": int((raw_std < 1e-3).sum())}


def count_params(m: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)
