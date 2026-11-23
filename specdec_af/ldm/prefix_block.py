"""rev-8 prefix encoder (D4 / P7): MDLM-OWT ``vocab_embed`` + DDiT block 0, frozen.

(Llama-3.2-1B family: :class:`LlamaPrefixEncoder` at the end of this module replaces the MDLM
encoder; the GPT-2 / MDLM path below is unchanged.)

A pure-torch re-implementation of the DDiT block of
``kuleshov-group/mdlm-no_flashattn-fp32-owt`` (``modeling_mdlm_2.py``), whose
HF remote code hard-imports ``flash_attn`` (no V100 build). Weights are read
directly from the checkpoint's ``model.safetensors``; parameter names match
``backbone.blocks.N.*`` so the state dict loads as-is.

DDiT block (``x`` ``[B, S, 768]``, ``c`` ``[cond_dim]``)::

    shift₁, scale₁, gate₁, shift₂, scale₂, gate₂ = adaLN_modulation(c).chunk(6)
    x = x + gate₁ · attn_out(Attn(RoPE(qkv(LN₁(x)·(1 + scale₁) + shift₁))))
    x = x + gate₂ · MLP(LN₂(x)·(1 + scale₂) + shift₂)

LayerNorms carry a weight and no bias; attention is bidirectional over all S
slots ([MASK] slots included, as in MDLM training); ``qkv`` is packed
``(three, heads, head_dim)``. Rotary = flash-attn's ``apply_rotary_emb_qkv_``
with ``interleaved=False`` (rotate-half) on q and k, frequencies
``base^(-2i/head_dim)``, positions ``0 .. S-1``.

MDLM-OWT has ``time_conditioning: false`` (σ ≡ 0), so every block sees the
constant ``c = silu(sigma_map(0))``. It is computed once at load and stored
as a buffer.

Two deliberately broken variants exist for the Gate-2 non-circular check
(``scripts/ldm/mdlm_functional_check.py``): ``rotary_interleaved=True`` and a
permuted ``mod_order``. Either should collapse the full model's masked-token
accuracy.

:class:`MDLMFull` rebuilds all 12 blocks + the output layer for that check;
:class:`MDLMBlock0Encoder` is the frozen prefix encoder the LDM uses.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

MDLM_REPO = "kuleshov-group/mdlm-no_flashattn-fp32-owt"
MDLM_REVISION = "60054720485e8aa080d5d2f3eaebafe1b829afb9"
MDLM_CONFIG = dict(vocab_size=50258, hidden_dim=768, n_heads=12, n_blocks=12, cond_dim=128)
IDENTITY_MOD_ORDER = (0, 1, 2, 3, 4, 5)


# ----------------------------------------------------------------------
# Rotary
# ----------------------------------------------------------------------

def rotary_cos_sin(seq_len: int, head_dim: int, *, base: float = 10_000.0,
                   device=None, dtype=torch.float32) -> tuple[Tensor, Tensor]:
    """``(cos, sin)`` ``[seq_len, head_dim // 2]`` (MDLM's ``Rotary`` before flash-attn halves it)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor, *, interleaved: bool = False) -> Tensor:
    """``x`` ``[B, S, H, D]``; ``cos``/``sin`` ``[S, D/2]``. Rotate-half unless ``interleaved``."""
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    if interleaved:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


# ----------------------------------------------------------------------
# Layers (parameter names = MDLM's)
# ----------------------------------------------------------------------

class LayerNorm(nn.Module):
    """LayerNorm with a weight and no bias (MDLM)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x.float(), [self.dim]) * self.weight


class TimestepEmbedder(nn.Module):
    """MDLM's ``sigma_map``: sinusoidal (256) → MLP."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(),
                                 nn.Linear(hidden_size, hidden_size))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: Tensor, dim: int, max_period: float = 10_000.0) -> Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t: Tensor) -> Tensor:
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class DDiTBlock(nn.Module):
    """One MDLM DDiT block (eval semantics: no dropout)."""

    def __init__(self, dim: int = 768, n_heads: int = 12, cond_dim: int = 128, mlp_ratio: int = 4, *,
                 rotary_interleaved: bool = False, mod_order: tuple[int, ...] = IDENTITY_MOD_ORDER) -> None:
        super().__init__()
        self.dim, self.n_heads = dim, n_heads
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(mlp_ratio * dim, dim))
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
        self.rotary_interleaved = rotary_interleaved  # Gate-2 broken control only
        self.mod_order = tuple(mod_order)             # Gate-2 broken control only

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, c: Tensor, key_mask: Tensor | None = None) -> Tensor:
        """``x`` ``[B, S, dim]``, ``c`` ``[B, cond_dim]`` or ``[cond_dim]``, ``key_mask [B, S]`` bool
        (True = attend; None = MDLM's own unmasked attention)."""
        B, S, _ = x.shape
        mod = self.adaLN_modulation(c.reshape(-1, c.shape[-1]))[:, None].chunk(6, dim=2)
        shift1, scale1, gate1, shift2, scale2, gate2 = (mod[i] for i in self.mod_order)

        h = self.norm1(x) * (1 + scale1) + shift1
        qkv = self.attn_qkv(h).view(B, S, 3, self.n_heads, self.dim // self.n_heads)
        q = apply_rotary(qkv[:, :, 0], cos, sin, interleaved=self.rotary_interleaved)
        k = apply_rotary(qkv[:, :, 1], cos, sin, interleaved=self.rotary_interleaved)
        v = qkv[:, :, 2]
        am = None if key_mask is None else key_mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=am)
        x = x + gate1 * self.attn_out(a.transpose(1, 2).reshape(B, S, self.dim))
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class DDitFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, cond_dim: int) -> None:
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c.reshape(-1, c.shape[-1]))[:, None].chunk(2, dim=2)
        return self.linear(self.norm_final(x) * (1 + scale) + shift)


class EmbeddingLayer(nn.Module):
    def __init__(self, dim: int, vocab_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Parameter(torch.empty(vocab_dim, dim))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        return self.embedding[x]


# ----------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------

def mdlm_safetensors_path(repo: str = MDLM_REPO, revision: str = MDLM_REVISION, *,
                          local_only: bool = False) -> Path | None:
    """Local path of ``model.safetensors`` (downloads unless ``local_only``; None if not cached)."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    if local_only:
        p = try_to_load_from_cache(repo, "model.safetensors", revision=revision)
        return Path(p) if isinstance(p, str) else None
    return Path(hf_hub_download(repo, "model.safetensors", revision=revision))


def load_mdlm_state(repo: str = MDLM_REPO, revision: str = MDLM_REVISION, *,
                    path: Path | str | None = None) -> dict[str, Tensor]:
    """``backbone.*`` tensors of the checkpoint with the ``backbone.`` prefix stripped."""
    from safetensors.torch import load_file
    sd = load_file(str(path or mdlm_safetensors_path(repo, revision)))
    return {k.removeprefix("backbone."): v for k, v in sd.items()}


def _sub(sd: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


@torch.no_grad()
def constant_condition(sd: dict[str, Tensor], cond_dim: int) -> Tensor:
    """``c = silu(sigma_map(0))`` ``[cond_dim]``."""
    sm = TimestepEmbedder(cond_dim)
    sm.load_state_dict(_sub(sd, "sigma_map."))
    return F.silu(sm(torch.zeros(1)))[0]


# ----------------------------------------------------------------------
# Modules
# ----------------------------------------------------------------------

class MDLMBlock0Encoder(nn.Module):
    """``ids [B, W]`` (GPT-2 ids, [MASK] = 50257) → MDLM states after ``n_blocks`` DDiT blocks
    ``[B, W, hidden_dim]`` (block 0 by default; scale-2 uses blocks 0–1, trainable).

    Frozen and in eval mode unless ``trainable``. ``init="random"`` builds the
    same architecture with random weights (tests / ablations; MDLM itself
    zero-inits adaLN, which would make the block an identity, so random init
    draws N(0, 0.02) for it). Block 0 stays at ``block`` (checkpoint keys unchanged);
    blocks 1.. live in ``extra``. Every block gets the same RoPE, constant ``c`` and key mask.
    """

    def __init__(self, *, vocab_size: int = MDLM_CONFIG["vocab_size"], hidden_dim: int = MDLM_CONFIG["hidden_dim"],
                 n_heads: int = MDLM_CONFIG["n_heads"], cond_dim: int = MDLM_CONFIG["cond_dim"],
                 trainable: bool = False, n_blocks: int = 1) -> None:
        super().__init__()
        if not 1 <= n_blocks <= MDLM_CONFIG["n_blocks"]:
            raise ValueError(f"n_blocks must be in [1, {MDLM_CONFIG['n_blocks']}], got {n_blocks}")
        self.hidden_dim, self.n_heads, self.cond_dim, self.n_blocks = hidden_dim, n_heads, cond_dim, n_blocks
        self.vocab_embed = EmbeddingLayer(hidden_dim, vocab_size)
        self.block = DDiTBlock(hidden_dim, n_heads, cond_dim)
        self.extra = nn.ModuleList(DDiTBlock(hidden_dim, n_heads, cond_dim) for _ in range(n_blocks - 1))
        self.register_buffer("c", torch.zeros(cond_dim))
        self.trainable = trainable
        self.source: dict = {"init": "random"}
        self._freeze()

    def _freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(self.trainable)
        if not self.trainable:
            self.eval()

    def train(self, mode: bool = True):
        return super().train(mode and self.trainable)

    @classmethod
    def random(cls, *, seed: int = 0, **kw) -> "MDLMBlock0Encoder":
        enc = cls(**kw)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in enc.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            for blk in (enc.block, *enc.extra):
                blk.norm1.weight.fill_(1.0)
                blk.norm2.weight.fill_(1.0)
            enc.c.copy_(torch.randn(enc.cond_dim, generator=g))
        enc.source = {"init": "random", "seed": seed}
        return enc

    @classmethod
    def from_pretrained(cls, repo: str = MDLM_REPO, revision: str = MDLM_REVISION, *,
                        path: Path | str | None = None, trainable: bool = False,
                        n_heads: int = MDLM_CONFIG["n_heads"], n_blocks: int = 1) -> "MDLMBlock0Encoder":
        sd = load_mdlm_state(repo, revision, path=path)
        vocab_size, hidden_dim = sd["vocab_embed.embedding"].shape
        enc = cls(vocab_size=vocab_size, hidden_dim=hidden_dim, n_heads=n_heads,
                  cond_dim=sd["sigma_map.mlp.0.weight"].shape[0], trainable=trainable, n_blocks=n_blocks)
        enc.vocab_embed.embedding.data.copy_(sd["vocab_embed.embedding"])
        enc.block.load_state_dict(_sub(sd, "blocks.0."))
        for i, blk in enumerate(enc.extra, start=1):
            blk.load_state_dict(_sub(sd, f"blocks.{i}."))
        enc.c.copy_(constant_condition(sd, enc.cond_dim))
        enc.source = {"init": "pretrained", "repo": repo, "revision": revision, "n_blocks": n_blocks}
        enc._freeze()
        return enc

    def forward(self, ids: Tensor, key_mask: Tensor | None = None) -> Tensor:
        """``key_mask [B, W]`` bool drops absent (pre-start) slots from the attention keys (D18)."""
        cos, sin = rotary_cos_sin(ids.shape[1], self.hidden_dim // self.n_heads, device=ids.device)
        h = self.block(self.vocab_embed(ids), cos, sin, self.c, key_mask)
        for blk in self.extra:
            h = blk(h, cos, sin, self.c, key_mask)
        return h


class MDLMFull(nn.Module):
    """All 12 DDiT blocks + output layer, for the Gate-2 functional check.

    ``forward(ids)`` → ``(logits [B, S, vocab], hidden_states)`` with
    ``hidden_states[0]`` = embeddings, ``hidden_states[i]`` = block ``i-1``'s
    output (the HF model's ``output_hidden_states`` convention).
    """

    def __init__(self, *, rotary_interleaved: bool = False, mod_order: tuple[int, ...] = IDENTITY_MOD_ORDER,
                 **cfg) -> None:
        super().__init__()
        cfg = {**MDLM_CONFIG, **cfg}
        self.cfg = cfg
        self.vocab_embed = EmbeddingLayer(cfg["hidden_dim"], cfg["vocab_size"])
        self.blocks = nn.ModuleList(
            DDiTBlock(cfg["hidden_dim"], cfg["n_heads"], cfg["cond_dim"],
                      rotary_interleaved=rotary_interleaved, mod_order=mod_order)
            for _ in range(cfg["n_blocks"]))
        self.output_layer = DDitFinalLayer(cfg["hidden_dim"], cfg["vocab_size"], cfg["cond_dim"])
        self.register_buffer("c", torch.zeros(cfg["cond_dim"]))

    @classmethod
    def from_state(cls, sd: dict[str, Tensor], **kw) -> "MDLMFull":
        m = cls(**kw)
        m.vocab_embed.embedding.data.copy_(sd["vocab_embed.embedding"])
        for i, blk in enumerate(m.blocks):
            blk.load_state_dict(_sub(sd, f"blocks.{i}."))
        m.output_layer.load_state_dict(_sub(sd, "output_layer."))
        m.c.copy_(constant_condition(sd, m.cfg["cond_dim"]))
        return m.eval()

    def forward(self, ids: Tensor) -> tuple[Tensor, list[Tensor]]:
        cos, sin = rotary_cos_sin(ids.shape[1], self.cfg["hidden_dim"] // self.cfg["n_heads"], device=ids.device)
        x = self.vocab_embed(ids)
        hs = [x]
        for blk in self.blocks:
            x = blk(x, cos, sin, self.c)
            hs.append(x)
        return self.output_layer(x, self.c), hs


# ----------------------------------------------------------------------
# Llama-3.2-1B conditioner (family ``llama32_1b``)
# ----------------------------------------------------------------------

LLAMA_REPO = "meta-llama/Llama-3.2-1B-Instruct"
LLAMA_MASK_ID = 128002          # <|reserved_special_token_0|>: never occurs in text; the id only marks slots
LLAMA_BUCKET_CAPS = (16, 64, 128)


def llama_inv_freq(head_dim: int, theta: float = 500_000.0, scaling: dict | None = None) -> Tensor:
    """Llama-3 RoPE inverse frequencies (``rope_type="llama3"`` scaling when ``scaling`` is given)."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    if not scaling or scaling.get("rope_type", scaling.get("type")) != "llama3":
        return inv
    f, lo, hi, orig = (float(scaling[k]) for k in ("factor", "low_freq_factor", "high_freq_factor",
                                                   "original_max_position_embeddings"))
    wl = 2 * math.pi / inv
    scaled = torch.where(wl > orig / lo, inv / f, inv)
    smooth = (orig / wl - lo) / (hi - lo)
    mid = (1 - smooth) * inv / f + smooth * inv
    return torch.where((wl >= orig / hi) & (wl <= orig / lo), mid, scaled)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


class _LlamaAttn(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv: int, head_dim: int) -> None:
        super().__init__()
        self.h, self.kv, self.dh = n_heads, n_kv, head_dim
        self.q_proj = nn.Linear(d, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d, bias=False)


class _LlamaMLP(nn.Module):
    def __init__(self, d: int, ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)


class LlamaDecoderLayer(nn.Module):
    """One Llama decoder layer, parameter names = HF ``model.layers.N.*`` (state loads as-is).
    Attention goes through SDPA with an explicit boolean key mask; ``causal`` exists only for the
    parity test against HF (the conditioner is bidirectional)."""

    def __init__(self, d: int, n_heads: int, n_kv: int, head_dim: int, ff: int, eps: float) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(d, eps)
        self.self_attn = _LlamaAttn(d, n_heads, n_kv, head_dim)
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.mlp = _LlamaMLP(d, ff)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, key_mask: Tensor | None, causal: bool = False) -> Tensor:
        a, (B, S, _) = self.self_attn, x.shape
        h = self.input_layernorm(x)
        q = a.q_proj(h).view(B, S, a.h, a.dh)
        k = a.k_proj(h).view(B, S, a.kv, a.dh)
        v = a.v_proj(h).view(B, S, a.kv, a.dh)
        q, k = apply_rotary(q, cos, sin).to(v.dtype), apply_rotary(k, cos, sin).to(v.dtype)
        if a.kv != a.h:
            k, v = k.repeat_interleave(a.h // a.kv, dim=2), v.repeat_interleave(a.h // a.kv, dim=2)
        m = None if key_mask is None else key_mask[:, None, None, :]
        if causal:
            c = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()[None, None]
            m = c if m is None else m & c
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=m)
        x = x + a.o_proj(o.transpose(1, 2).reshape(B, S, a.h * a.dh))
        h = self.post_attention_layernorm(x)
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))


class LlamaPrefixEncoder(nn.Module):
    """Llama conditioner for the LDM: frozen ``embed_tokens`` (+ one learned [MASK] vector) → the first
    ``n_layers`` (2) Llama decoder layers, fine-tuned, **bidirectional** → ``RMSNorm`` → ``Linear`` to ``d_cond``.

    ``ids [B, W]`` → ``[B, W, d_cond]``. MDLM / dLLM-style stochastic masking is the rev-8
    :class:`~specdec_af.ldm.data.ConditionSampler` (p_null 0.10 / p_suffix 0.75 / p_holes 0.15, m-mixture bins,
    holes_rate): slots hidden by the sampler carry ``mask_id`` and enter as the learned ``mask_embed`` (the
    embedding table is never trained, and the id only marks the slot, so a reserved special token is safe). The
    DiT therefore learns a JOINT prior over the prefix tokens: every visible subset is a condition, and the
    all-mask window is the unconditional prior E = p(Z_T). Attention has no causal mask (RoPE is kept, so
    slot order still reaches the layers); hidden slots are attended like tokens, as in MDLM training.

    Keys: ``key_mask [B, W]`` bool (True = a key). Slots outside it (pre-start / pad, D18, and with
    ``trim_hidden_prefix`` also the run of hidden slots before the first visible one) are dropped from every
    layer's keys, and their output is exactly 0. **Cost**: rows are bucketed by their key span (always a suffix
    of the window, ending at x_T) into length caps ``bucket_caps`` + W and each bucket is padded only to its
    cap, so a row pays for roughly its visible span (RoPE is relative, so trimming leading slots is exact).
    Layers are fp32 parameters; the token table is a bf16 non-persistent buffer (lossless: it is Llama's bf16
    table) reloaded from the HF checkpoint, so our checkpoints hold only the trainable part.

    The new head (``out_norm``, ``out_proj``) and ``mask_embed`` always train; the layers train iff
    ``trainable`` (``lr_groups`` lets the trainer give the layers ``lr_mult``).
    """

    def __init__(self, *, vocab_size: int = 128256, d_model: int = 2048, n_heads: int = 32, n_kv_heads: int = 8,
                 head_dim: int | None = None, d_ff: int = 8192, n_layers: int = 2, d_cond: int = 1024,
                 rms_eps: float = 1e-5, rope_theta: float = 500_000.0, rope_scaling: dict | None = None,
                 mask_id: int = LLAMA_MASK_ID, trainable: bool = True,
                 bucket_caps: tuple[int, ...] = LLAMA_BUCKET_CAPS) -> None:
        super().__init__()
        if not 0 <= mask_id < vocab_size:
            raise ValueError(f"mask_id={mask_id} outside the vocabulary [0, {vocab_size})")
        self.d_model, self.hidden_dim, self.mask_id = d_model, d_cond, mask_id   # hidden_dim = output width (DiT d_cond)
        self.n_layers, self.layers_trainable, self.bucket_caps = n_layers, trainable, tuple(bucket_caps)
        self.head_dim = head_dim or d_model // n_heads
        self.trainable = True                                       # the head and [MASK] vector always learn
        self.register_buffer("embed_table", torch.zeros(vocab_size, d_model, dtype=torch.bfloat16), persistent=False)
        self.mask_embed = nn.Parameter(torch.zeros(d_model))
        self.layers = nn.ModuleList(LlamaDecoderLayer(d_model, n_heads, n_kv_heads, self.head_dim, d_ff, rms_eps)
                                    for _ in range(n_layers))
        self.out_norm = RMSNorm(d_model, rms_eps)
        self.out_proj = nn.Linear(d_model, d_cond)
        self.register_buffer("inv_freq", llama_inv_freq(self.head_dim, rope_theta, rope_scaling), persistent=False)
        self.source: dict = {"init": "random"}
        for p in self.layers.parameters():
            p.requires_grad_(trainable)

    # -- construction --------------------------------------------------

    @classmethod
    def random(cls, *, seed: int = 0, **kw) -> "LlamaPrefixEncoder":
        enc = cls(**kw)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            enc.embed_table.copy_((torch.randn(enc.embed_table.shape, generator=g) * 0.02).to(torch.bfloat16))
            for p in enc.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            for m in enc.modules():
                if isinstance(m, RMSNorm):
                    m.weight.fill_(1.0)
            enc.mask_embed.copy_(enc.embed_table.float().mean(0))
        enc.source = {"init": "random", "seed": seed}
        return enc

    @classmethod
    def from_hf(cls, model, *, n_layers: int = 2, d_cond: int = 1024, mask_id: int = LLAMA_MASK_ID,
                trainable: bool = True, seed: int = 0, **kw) -> "LlamaPrefixEncoder":
        """From an HF ``LlamaForCausalLM`` (or its ``.model``): copies ``embed_tokens`` and layers ``0..n_layers-1``."""
        base = getattr(model, "model", model)
        tensors = {"embed_tokens.weight": base.embed_tokens.weight.detach()}
        for i in range(n_layers):
            tensors.update({f"layers.{i}.{k}": v for k, v in base.layers[i].state_dict().items()})
        return cls._from_tensors(base.config, tensors, n_layers=n_layers, d_cond=d_cond, mask_id=mask_id,
                                 trainable=trainable, seed=seed, source={"init": "hf_model"}, **kw)

    @classmethod
    def from_pretrained(cls, repo: str = LLAMA_REPO, *, path: Path | str | None = None, n_layers: int = 2,
                        d_cond: int = 1024, mask_id: int = LLAMA_MASK_ID, trainable: bool = True, seed: int = 0,
                        **kw) -> "LlamaPrefixEncoder":
        """Reads only ``embed_tokens`` + the first layers from the checkpoint's safetensors (never the whole
        model). ``path`` = a local snapshot dir; otherwise ``repo`` is fetched through ``huggingface_hub``."""
        from safetensors import safe_open
        from transformers import AutoConfig
        if path is None:
            from huggingface_hub import snapshot_download
            path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"])
        path = Path(path)
        cfg = AutoConfig.from_pretrained(str(path))
        want = ["model.embed_tokens.weight"] + [f"model.layers.{i}." for i in range(n_layers)]
        idx = path / "model.safetensors.index.json"
        files = ({path / f for f in set(json.loads(idx.read_text())["weight_map"].values())} if idx.exists()
                 else {path / "model.safetensors"})
        tensors = {}
        for f in sorted(files):
            with safe_open(str(f), framework="pt") as sf:
                for k in sf.keys():
                    if any(k == w or k.startswith(w) for w in want):
                        tensors[k.removeprefix("model.")] = sf.get_tensor(k)
        return cls._from_tensors(cfg, tensors, n_layers=n_layers, d_cond=d_cond, mask_id=mask_id,
                                 trainable=trainable, seed=seed, source={"init": "pretrained", "repo": repo,
                                                                         "path": str(path)}, **kw)

    @classmethod
    def _from_tensors(cls, c, tensors: dict, *, n_layers: int, d_cond: int, mask_id: int, trainable: bool,
                      seed: int, source: dict, **kw) -> "LlamaPrefixEncoder":
        rp = getattr(c, "rope_parameters", None) or {}
        enc = cls(vocab_size=c.vocab_size, d_model=c.hidden_size, n_heads=c.num_attention_heads,
                  n_kv_heads=c.num_key_value_heads, head_dim=getattr(c, "head_dim", None),
                  d_ff=c.intermediate_size, n_layers=n_layers, d_cond=d_cond, rms_eps=c.rms_norm_eps,
                  rope_theta=float(rp.get("rope_theta") or getattr(c, "rope_theta", None) or 500_000.0),
                  rope_scaling=getattr(c, "rope_scaling", None) or rp or None,
                  mask_id=mask_id, trainable=trainable, **kw)
        with torch.no_grad():
            enc.embed_table.copy_(tensors["embed_tokens.weight"].to(torch.bfloat16))
            enc.layers.load_state_dict({k[len("layers."):]: v.float() for k, v in tensors.items()
                                        if k.startswith("layers.")})
            g = torch.Generator().manual_seed(seed)
            enc.out_proj.weight.copy_(torch.randn(enc.out_proj.weight.shape, generator=g) * 0.02)
            enc.out_proj.bias.zero_()
            # Reserved-token rows are untrained in Llama-3, so the [MASK] vector starts at the table mean.
            enc.mask_embed.copy_(sum(enc.embed_table[i:i + 8192].float().sum(0) for i in range(0, c.vocab_size, 8192))
                                 / c.vocab_size)
        enc.source = {**source, "n_layers": n_layers, "mask_id": mask_id}
        return enc

    # -- training hooks ------------------------------------------------

    def lr_groups(self) -> dict[str, list[nn.Parameter]]:
        """``layers`` (pretrained, fine-tuned at ``lr_mult``) and ``new`` (head + [MASK] vector)."""
        return {"layers": [p for p in self.layers.parameters() if p.requires_grad],
                "new": [self.mask_embed, *self.out_norm.parameters(), *self.out_proj.parameters()]}

    def checkpoint_state(self) -> dict:
        return self.state_dict()          # the frozen table is a non-persistent buffer: not included

    def load_checkpoint_state(self, sd: dict) -> None:
        self.load_state_dict(sd)

    # -- forward -------------------------------------------------------

    def _run(self, ids: Tensor, key_mask: Tensor, causal: bool) -> Tensor:
        S = ids.shape[1]
        ang = torch.outer(torch.arange(S, device=ids.device).float(), self.inv_freq)
        cos, sin = ang.cos(), ang.sin()
        emb = F.embedding(ids, self.embed_table).float()
        x = torch.where((ids == self.mask_id)[..., None], self.mask_embed.float(), emb)   # always in the graph
        for layer in self.layers:
            x = layer(x, cos, sin, key_mask, causal)
        return self.out_proj(self.out_norm(x))

    def forward(self, ids: Tensor, key_mask: Tensor | None = None, *, causal: bool = False,
                bucket: bool = True) -> Tensor:
        """``ids [B, W]`` long, ``key_mask [B, W]`` bool (None = all slots; x_T's slot is always a key) →
        ``[B, W, d_cond]`` (0 at non-key slots). ``bucket=False`` runs one full-W pass (reference)."""
        B, W = ids.shape
        km = torch.ones_like(ids, dtype=torch.bool) if key_mask is None else key_mask.clone()
        km[:, -1] = True
        if not bucket:
            return self._run(ids, km, causal) * km[..., None]
        first = km.int().argmax(1)                  # slots before it are not keys
        lens = W - first
        j = torch.arange(W, device=ids.device)
        out, lo = None, 0
        for cap in sorted({min(c, W) for c in self.bucket_caps} | {W}):
            sel = ((lens > lo) & (lens <= cap)).nonzero().squeeze(1)
            lo = cap
            if sel.numel() == 0:
                continue
            kb = km[sel][:, W - cap:] & (j[W - cap:][None] >= first[sel, None])
            h = self._run(ids[sel][:, W - cap:], kb, causal) * kb[..., None]
            if out is None:
                out = h.new_zeros(B, W, h.shape[-1])
            out[sel, W - cap:] = h
        return out
