"""Fidelity suite for the Llama trace VAE and the latent DiT: one code path for every substitution.

Plan and running notebook: ``llama1b_eval_plan_1202.md`` (repo root). Generalizes
:mod:`specdec_af.analysis.substitution` (single position) and the layer-7 splice of
:mod:`specdec_af.analysis.glp_compare` (all positions, one layer) to a grid

    block scope    B<b>  single block b         (other blocks run live)
                   P<b>  prefix chain 0..b      (blocks > b run live); F = P<L-1>, all blocks
                   T     terminal readout: lm_head(decoded boundary_out of the last block), no forward
    position scope @all  every eligible position (p >= sub_min, non-BOS, non-pad) of the window  [default]
                   @p    one position per row (exact localization; rows are copies of the window)

and a *source* that supplies the replacement writes ``a_l`` (o_proj out) and ``m_l`` (down_proj out):

    live   vae        round trip of the LIVE chunk (computed on the possibly perturbed residual): free-running
           identity   the live writes through the splice (must reproduce clean)
           meanabl    calibration means of the writes;  zero: zeros
           noise_iso  live + isotropic noise, norm = the VAE error norm (per position, per slot)
           noise_cov  live + Gaussian noise with the slot's calibration covariance, same norm (Gurnee 2024)
    banked vae_tf     decode(mu) of the CLEAN chunk (teacher-forced: no compounding through the encoder)
           vae_sample decode(mu + sigma eps) of the clean chunk
           dit        decoded DiT sample conditioned on x_{<=p} (suffix m = W-1; the LDM suite's ``mfull``)
           dit_null   DiT sample with the null (all-[MASK]) condition;  dit_shuf: another row's prefix
           sae        EleutherAI MLP-out TopK SAE applied to the LIVE m_l (``:mlp`` only; B scope: live = clean;
                      P scope: every SAE in 0..b reads its own perturbed input, the standard multi-layer splice)
    live   noise_iso_sae / noise_cov_sae   (``:mlp``, B) live m + noise with the SAE error norm (Gurnee's control)

The splice at an active block overwrites the block output at the masked positions with ``r_in + a' + m'``
(``r_in`` = the block's incoming residual of this run). ``:mlp`` replaces m only (a stays live): the like-for-like
cell for the MLP-out SAE. Every banked source also records the MLP-out reconstruction per block
(``mlp/<src>/{sq,dm,nx,cos,n}``: FVU against the calibration mean, NMSE, cosine), the SAE included; the VAE
records its rate KL(q(z|C) || N(0, I)) per block (``rate/vae``). Slot splices ``:ln1`` (input_layernorm out; q/k/v recomputed), ``:kv`` (k_proj, v_proj
out, pre-RoPE) and ``:gateup`` (gate_proj, up_proj out; down_proj recomputes m) replace a component *input* so the
model recomputes everything after it (whole-activation-space check; banked sources, B scope).

Condition names: ``<source>.<scope>[:<slots>][@p]``, e.g. ``vae.B3``, ``vae.P7``, ``vae_tf.F``, ``dit.B3:mlp``,
``sae.B5:mlp``, ``vae_tf.B2:kv``, ``dit.T``, ``vae.B3@p``; plus ``clean`` and ``teacher_bf16`` (the bf16 teacher vs
the fp32 one: the scale of a harmless perturbation).

Per token (scored = substituted positions with a next token), against the clean fp32 teacher P:
CE on the gold token, KL(P||Q), KL(Q||P), TV (acceptance = 1 - TV), top-1 agreement, top-5 / top-10 overlap, rank
of P's argmax under Q, rank of the gold token, gold top-1. Per sequence (@all): logit-lens KL / top-1 per layer at
probe positions, residual rel. error / cosine / squared error per layer (FVU with the calibration mean), latent drift
KL(q(z|C_clean) || q(z|C_live)) per block at probe positions, per-head attention KL per layer (optional). Per batch:
per-slot reconstruction error of every banked source, DiT-sample NLL / Mahalanobis under the clean posterior,
weight-identity consistency of decoded traces, Frechet moments (standardized residual at ``fd_layers``, GLP-style;
latents per block). Aggregation and CIs (sequence-cluster bootstrap): :mod:`specdec_af.analysis.fidelity_report`.

Precision: the teacher runs fp32 with eager attention, splices are written fp32, KL / TV in fp64.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from specdec_af.analysis.substitution import _block_modules, _blocks, _final_norm, _inner
from specdec_af.models.chunk_index import D_CHUNK, SLOT_NAMES, SLOT_OFFSETS
from specdec_af.models.family import SPEC
from specdec_af.utils.precision import readout

BOS_ID, PAD_ID = 128000, 128001
LIVE_SOURCES = ("vae", "identity", "meanabl", "zero", "noise_iso", "noise_cov", "noise_iso_sae", "noise_cov_sae")
BANK_SOURCES = ("vae_tf", "vae_sample", "dit", "dit_null", "dit_shuf", "sae")
DIT_KINDS = {"dit": "cond", "dit_null": "null", "dit_shuf": "shuf"}
LATENT_SOURCES = ("vae_tf", "vae_sample", "dit", "dit_null", "dit_shuf")   # banked, decoded from a latent
SLOT_GROUPS = {"ln1": ("ln_1_out",), "kv": ("k_out", "v_out"), "gateup": ("gate_out", "up_out")}
TOKEN_KEYS = ("ce", "kl_pq", "kl_qp", "tv", "top1", "top5", "top10", "gold_top1", "rank_teacher", "rank_gold",
              "ent_q", "conf_q")   # ent_q / conf_q: entropy and top-1 probability of Q (calibration with gold_top1)
_TAG = {"cond": 50, "null": 51, "shuf": 52, "noise": 53, "eps": 54, "probe": 55, "single": 56, "fd": 57}
_RX = re.compile(r"(?P<src>[a-z_]+)\.(?:(?P<sc>[BP])(?P<b>\d+)|(?P<sp>[FT]))"
                 r"(?::(?P<slots>write|mlp|ln1|kv|gateup))?(?P<single>@p)?$")


# ----------------------------------------------------------------------
# Conditions
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Cond:
    name: str
    source: str
    scope: str            # B | P | T | clean | teacher_bf16
    block: int = -1
    slots: str = "write"  # write | mlp | ln1 | kv | gateup
    single: bool = False

    @property
    def active(self) -> set[int]:
        if self.scope == "B":
            return {self.block}
        if self.scope == "P":
            return set(range(self.block + 1))
        return set()

    @property
    def forward(self) -> bool:
        return self.scope in ("B", "P")


def parse_cond(name: str, n_layers: int) -> Cond:
    if name in ("clean", "teacher_bf16"):
        return Cond(name, name, name)
    m = _RX.match(name)
    if not m or m["src"] not in LIVE_SOURCES + BANK_SOURCES:
        raise ValueError(f"bad condition {name!r} (see module docstring)")
    src, slots, single = m["src"], m["slots"] or "write", bool(m["single"])
    if m["sp"] == "F":
        scope, b = "P", n_layers - 1
    elif m["sp"] == "T":
        scope, b = "T", n_layers - 1
    else:
        scope, b = m["sc"], int(m["b"])
    if not 0 <= b < n_layers:
        raise ValueError(f"{name}: block {b} outside [0, {n_layers})")
    if scope == "T":
        if src not in ("vae", *LATENT_SOURCES) or slots != "write" or single:
            raise ValueError(f"{name}: T takes a latent source, no slots, no @p")
        src = "vae_tf" if src == "vae" else src   # the terminal readout of the clean chunk
    if src == "sae" and slots != "mlp":
        raise ValueError(f"{name}: the SAE replaces the MLP output only; use ':mlp'")
    if slots in SLOT_GROUPS:
        if scope != "B" or src not in ("vae", *LATENT_SOURCES):
            raise ValueError(f"{name}: slot splices need B scope and a latent source")
        src = "vae_tf" if src == "vae" else src   # upstream is clean, so live == clean chunk
    if src in ("meanabl", "zero") and scope != "B":
        raise ValueError(f"{name}: {src} is a single-block control")
    if src.startswith("noise_") and scope not in ("B", "P"):
        raise ValueError(f"{name}: noise controls take B (single block) or P (chain, noise at every block 0..b)")
    if src.endswith("_sae") and slots != "mlp":
        raise ValueError(f"{name}: the SAE-matched noise replaces the MLP output only; use ':mlp'")
    return Cond(name, src, scope, b, slots, single)


def preset(kind: str, n_layers: int) -> list[str]:
    """``core``: the headline grid. ``full``: + controls, slot splices, shuffled DiT. ``base_sae``: SAE on the base
    model (no VAE / DiT). ``smoke``: a handful of each kind."""
    L = range(n_layers)
    if kind == "smoke":
        last = n_layers - 1
        return ["clean", "teacher_bf16", "identity.B0", "identity.F", "vae.B0", f"vae.P{last}", f"vae_tf.F", "vae.T",
                "dit.B0", "dit.F", "dit.T", "dit_null.T", "meanabl.B0", "zero.B0", "noise_iso.B0", "noise_cov.B0",
                "sae.B0:mlp", "vae.B0:mlp", "vae_tf.B0:kv", "vae_tf.B0:ln1", "vae_tf.B0:gateup", "vae.B0@p",
                "dit.B0@p", "vae.F@p"]
    if kind == "base_sae":
        return ["clean", *[f"sae.B{b}:mlp" for b in L], *[f"meanabl.B{b}:mlp" for b in L],
                *[f"zero.B{b}:mlp" for b in L], *[f"noise_iso_sae.B{b}:mlp" for b in L],
                *[f"noise_cov_sae.B{b}:mlp" for b in L], *[f"sae.P{b}:mlp" for b in L]]
    if kind == "mlp":
        # MLP-out -> MLP-out, like for like with the SAE: only m_l is replaced (a_l live), same positions, same
        # controls (ablations of m only; noise at the VAE's and at the SAE's error norm); single blocks, prefix
        # chains 0..b of m-only splices (free-running for the VAE and the SAE, teacher-forced VAE, DiT), and @p
        return ["clean", "teacher_bf16", "identity.F:mlp",
                *[f"{s}.B{b}:mlp" for b in L for s in ("sae", "vae", "dit", "meanabl", "zero", "noise_iso",
                                                         "noise_iso_sae", "noise_cov_sae")],
                *[f"{s}.P{b}:mlp" for b in L for s in ("sae", "vae", "vae_tf", "dit")],
                *[f"{s}.B{b}:mlp@p" for b in (0, 3, 7, 11, 15) if b < n_layers for s in ("sae", "vae")]]
    if kind == "noise_chains_write":
        # baseline for the full-write chain curves: VAE-error-norm noise on a_l and m_l at every block 0..b
        # (run at the main grid's sub_min)
        return ["clean", *[f"{s}.P{b}" for b in L for s in ("noise_iso", "noise_cov")]]
    if kind == "noise_chains_mlp":
        # baseline for the MLP-out chain curves: SAE-error-norm noise on m_l at every block 0..b (run at sub_min 32,
        # like preset:mlp)
        return ["clean", *[f"{s}.P{b}:mlp" for b in L for s in ("noise_iso_sae", "noise_cov_sae")]]
    if kind in ("fd_blocks_B", "fd_blocks_P"):
        # per-block FD heatmaps (run with --fd-layers all --fd-treated all on fd_docs): treated stream after each
        # single-block (B) or chain (P) replacement, + every source rebuild at every layer (from the bank)
        if kind == "fd_blocks_B":
            return ["clean", "dit_null.T", *[f"{s}.B{b}" for b in L for s in ("vae", "dit", "noise_cov", "meanabl")],
                    *[f"{s}.B{b}:mlp" for b in L for s in ("sae", "noise_cov_sae")]]
        return ["clean", "dit_null.T", *[f"{s}.P{b}" for b in L for s in ("vae", "vae_tf", "dit", "noise_cov")],
                *[f"sae.P{b}:mlp" for b in L]]
    if kind == "sampler":
        # DiT sampling sweeps (steps / guidance / ODE vs SDE / seeds): a few DiT scopes + fixed references
        last = n_layers - 1
        mid = min(7, last)
        return ["clean", "dit.B0", f"dit.B{mid}", f"dit.B{last}", "dit.F", "dit.T",
                f"vae.B{mid}", "vae_tf.F", "vae.T", f"sae.B{mid}:mlp"]
    if kind == "fd":
        # one token per document (GLP's FD protocol); the FD sources come from the bank (vae_tf, dit, dit_null, sae)
        b = min(7, n_layers - 1)
        return ["clean", f"dit.B{b}", f"dit_null.B{b}", f"sae.B{b}:mlp"]
    core = ["clean", "teacher_bf16", "identity.F",
            *[f"vae.B{b}" for b in L], *[f"vae.P{b}" for b in L], *[f"vae_tf.P{b}" for b in L],
            *[f"dit.B{b}" for b in L], *[f"dit.P{b}" for b in L], "dit_null.F",
            "vae.T", "vae_sample.T", "dit.T", "dit_null.T",
            *[f"meanabl.B{b}" for b in L], *[f"zero.B{b}" for b in L],
            *[f"sae.B{b}:mlp" for b in L], *[f"vae.B{b}:mlp" for b in L], *[f"dit.B{b}:mlp" for b in L],
            *[f"meanabl.B{b}:mlp" for b in L],
            *[f"vae.B{b}@p" for b in L], *[f"dit.B{b}@p" for b in L], "vae.F@p", "vae_tf.F@p", "dit.F@p"]
    if kind == "core":
        return core
    if kind == "full":
        return core + ["identity.B0", f"identity.B{n_layers - 1}",
                       *[f"noise_iso.B{b}" for b in L], *[f"noise_cov.B{b}" for b in L],
                       *[f"vae_tf.B{b}:{g}" for b in L for g in SLOT_GROUPS],
                       *[f"dit.B{b}:{g}" for b in L for g in SLOT_GROUPS],
                       "dit_shuf.F", "dit_shuf.T", "vae_sample.F"]
    raise ValueError(f"unknown preset {kind!r}")


def expand(names: list[str], n_layers: int) -> list[str]:
    out: list[str] = []
    for n in names:
        if n.startswith("preset:"):
            out += preset(n.split(":", 1)[1], n_layers)
        else:
            out.append(n)
    seen, uniq = set(), []
    for n in out:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    if "clean" not in seen:
        uniq.insert(0, "clean")
    return uniq


# ----------------------------------------------------------------------
# Small math helpers
# ----------------------------------------------------------------------

def gauss_kl(mu0: Tensor, lv0: Tensor, mu1: Tensor, lv1: Tensor) -> Tensor:
    """KL( N(mu0, e^lv0) || N(mu1, e^lv1) ) summed over the last dim (diagonal Gaussians)."""
    return 0.5 * (lv1 - lv0 + (lv0.exp() + (mu0 - mu1).pow(2)) / lv1.exp() - 1).sum(-1)


@torch.no_grad()
def token_metrics(logits: Tensor, ref_logits: Tensor, gold: Tensor, *, rows: int = 256) -> dict[str, Tensor]:
    """Per-row metrics of the treated logits Q against the clean logits P (both log-softmaxed in fp64)."""
    out = {k: [] for k in TOKEN_KEYS}
    for s in range(0, logits.shape[0], rows):
        lq = F.log_softmax(logits[s:s + rows].double(), -1)
        lp = F.log_softmax(ref_logits[s:s + rows].double(), -1)
        g = gold[s:s + rows].long()
        p, q = lp.exp(), lq.exp()
        tp, tq = lp.argmax(-1), lq.argmax(-1)
        out["ce"].append(-lq.gather(1, g[:, None])[:, 0])
        out["kl_pq"].append((p * (lp - lq)).sum(-1))
        out["kl_qp"].append((q * (lq - lp)).sum(-1))
        out["tv"].append(0.5 * (p - q).abs().sum(-1))
        out["top1"].append((tp == tq).double())
        out["gold_top1"].append((tq == g).double())
        for k in (5, 10):
            kk = min(k, lp.shape[-1])
            ip, iq = lp.topk(kk, -1).indices, lq.topk(kk, -1).indices
            out[f"top{k}"].append((ip[:, :, None] == iq[:, None, :]).any(-1).double().mean(-1))
        out["rank_teacher"].append((lq > lq.gather(1, tp[:, None])).sum(-1).double())
        out["rank_gold"].append((lq > lq.gather(1, g[:, None])).sum(-1).double())
        out["ent_q"].append(-(q * lq).sum(-1))
        out["conf_q"].append(q.max(-1).values)
    return {k: (torch.cat(v).float() if v else torch.zeros(0)) for k, v in out.items()}


class Moments:
    """Running first / second moments (fp64) for Frechet distances from sufficient statistics."""

    def __init__(self, d: int, device) -> None:
        self.n, self.s1 = 0, torch.zeros(d, dtype=torch.float64, device=device)
        self.s2 = torch.zeros(d, d, dtype=torch.float64, device=device)

    def add(self, x: Tensor) -> None:
        if x.shape[0] == 0:
            return
        x = x.double()
        self.n += x.shape[0]
        self.s1 += x.sum(0)
        self.s2 += x.T @ x

    def stats(self, mean: Tensor | None = None, std: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``(mu, cov)`` in coordinates standardized by ``(mean, std)`` (per dim) when given."""
        mu = self.s1 / self.n
        cov = (self.s2 - self.n * torch.outer(mu, mu)) / max(self.n - 1, 1)
        if mean is not None:
            s = std.double().to(mu.device)
            mu = (mu - mean.double().to(mu.device)) / s
            cov = cov / torch.outer(s, s)
        return mu.cpu(), cov.cpu()

    def state(self) -> dict:
        return {"n": self.n, "s1": self.s1.cpu(), "s2": self.s2.cpu()}


# ----------------------------------------------------------------------
# DiT handle
# ----------------------------------------------------------------------

class DiTHandle:
    """Latent DiT sampler: z ``[N, L, d]`` (raw VAE coordinates) at given (row tokens, position) pairs."""

    def __init__(self, ldm_checkpoint: Path, *, device, steps: int = 50, cfg_w: float = 1.0, weights: str = "ema",
                 seed: int = 0, sampler: str = "ode") -> None:
        from specdec_af.ldm.data import ConditionConfig, ConditionSampler
        from specdec_af.ldm.train_ldm import load_ldm_checkpoint
        ck = load_ldm_checkpoint(ldm_checkpoint, device=device)
        self.cfg, self.ldm = ck["config"], ck["ldm"]
        self.dit = ck["ema"] if weights == "ema" else self.ldm.dit
        self.sampler = ConditionSampler(ConditionConfig.from_dict(self.cfg.condition))
        self.step, self.steps, self.cfg_w, self.weights, self.seed = ck["step"], steps, cfg_w, weights, seed
        self.sampler_kind = sampler
        self.vae_checkpoint = Path(self.cfg.vae_checkpoint)
        self.W = self.sampler.cfg.W

    @classmethod
    def from_parts(cls, ldm, dit, sampler, *, steps: int = 50, cfg_w: float = 1.0, seed: int = 0,
                   kind: str = "ode") -> "DiTHandle":
        self = cls.__new__(cls)
        self.cfg, self.ldm, self.dit, self.sampler = None, ldm, dit, sampler
        self.step, self.steps, self.cfg_w, self.weights, self.seed = -1, steps, cfg_w, "given", seed
        self.sampler_kind = kind
        self.vae_checkpoint, self.W = None, sampler.cfg.W
        return self

    @torch.no_grad()
    def sample(self, tokens: Tensor, pos: Tensor, kind: str, n_layers: int, d: int, *, key: tuple[int, ...],
               micro: int = 256) -> Tensor:
        from specdec_af.ldm.data import batch_generator
        outs = []
        for i, s in enumerate(range(0, tokens.shape[0], micro)):
            tk, ps = tokens[s:s + micro], pos[s:s + micro]
            g = batch_generator(self.seed, _TAG[kind], *key, i)
            if kind == "null":
                cond = self.sampler.sample(tk, ps, generator=g, regime="null")
            else:
                cond = self.sampler.sample(tk, ps, generator=g, regime="suffix", m=self.W - 1)
            ki = list(DIT_KINDS.values()).index(kind)
            noise = torch.randn(tk.shape[0], n_layers, d, generator=batch_generator(self.seed, _TAG["noise"], *key, i, ki))
            g_sde = batch_generator(self.seed, _TAG["noise"], *key, i, ki, 1) if self.sampler_kind == "sde" else None
            outs.append(self.ldm.sample(cond, noise.to(tokens.device), steps=self.steps, cfg_w=self.cfg_w,
                                        dit=self.dit, sampler=self.sampler_kind, generator=g_sde).float())
        return torch.cat(outs) if outs else torch.zeros(0, n_layers, d, device=tokens.device)

    def describe(self) -> dict:
        return {"step": self.step, "steps": self.steps, "cfg_w": self.cfg_w, "weights": self.weights,
                "sampler": self.sampler_kind,
                "seed": self.seed, "vae_checkpoint": str(self.vae_checkpoint), "W": self.W,
                "z_source": getattr(self.cfg, "z_source", None)}


# ----------------------------------------------------------------------
# Config, calibration
# ----------------------------------------------------------------------

@dataclass
class FidelityConfig:
    probe_per_seq: int = 16          # positions per sequence for lens / latent drift / consistency
    single_per_seq: int = 4          # @p rows per sequence
    fd_layers: tuple = (3, 7, 11, 15)    # residual after block L (GLP: layer 7)
    fd_treated_layers: tuple = (7, 15)
    fd_per_seq: int | None = None    # FD positions per sequence (None = every scored position)
    fd_treated: tuple = ("P3", "P7", "P11", "P15", "B7")   # scopes whose treated residual enters the FD
    micro: int = 512                 # VAE micro-batch (items)
    dit_micro: int = 256
    seed: int = 0
    latent_drift: bool = True
    attn_div: bool = True
    attn_scopes: tuple = ("B", "F")  # which @all write conditions get the attention KL (F = the full chain)
    consistency: bool = True
    max_latent_fd_dim: int = 2048    # per-block latent FD (d x d moments) only for latents at most this wide
    dump_latents: int = 0            # save VAE mu / logvar + every banked latent at the first N probe positions


def _calib_positions(tokens: Tensor, lengths: Tensor, p_min: int) -> Tensor:
    T = tokens.shape[1]
    ar = torch.arange(T, device=tokens.device)[None]
    return (ar < lengths[:, None]) & (ar >= p_min) & (tokens != BOS_ID)


# ----------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------

class Engine:
    """Hooks a frozen fp32 Llama once; ``prepare`` runs the clean pass and fills the bank for a batch, ``run`` one
    condition. ``vae`` / ``chunk_norm`` / ``dit`` / ``saes`` are optional (conditions needing them refuse)."""

    def __init__(self, model, *, vae=None, chunk_norm=None, dit: DiTHandle | None = None, saes=None,
                 teacher_bf16=None, cfg: FidelityConfig | None = None) -> None:
        if SPEC.name != "llama32_1b":
            raise RuntimeError("fidelity is Llama-only: export SPECDEC_FAMILY=llama32_1b")
        self.model, self.vae, self.cn, self.dit, self.saes = model, vae, chunk_norm, dit, saes
        self.teacher_bf16 = teacher_bf16
        self.cfg = cfg or FidelityConfig()
        self.L = len(_blocks(model))
        self.d = int(model.config.hidden_size)
        self.H = int(model.config.num_attention_heads)
        self.dev = next(model.parameters()).device
        self.norm = _final_norm(model)
        if next(model.parameters()).dtype != torch.float32:
            raise ValueError("the teacher must be fp32 (splices are written in the model's dtype)")
        a0 = _blocks(model)[0].self_attn
        nq, nk = a0.q_proj.out_features, a0.k_proj.out_features
        s, _ = SLOT_OFFSETS["qkv_out"]
        self._sub = {"q_out": slice(s, s + nq), "k_out": slice(s + nq, s + nq + nk),
                     "v_out": slice(s + nq + nk, s + nq + 2 * nk)}
        bad = [x for x in (*self.cfg.fd_layers, *self.cfg.fd_treated_layers) if not 0 <= x < self.L]
        if bad:
            raise ValueError(f"fd layers {bad} outside [0, {self.L})")
        self.calib: dict | None = None
        self.st: dict = {"mode": "off"}
        self._handles = []
        self._register()

    # -- hooks --------------------------------------------------------------------------------------------------
    def _register(self) -> None:
        for l, block in enumerate(_blocks(self.model)):
            for name, mod in _block_modules(self.model, l).items():
                self._handles.append(mod.register_forward_hook(self._mod_hook(l, name)))
            self._handles.append(block.register_forward_pre_hook(self._pre_hook(l), with_kwargs=True))
            self._handles.append(block.register_forward_hook(self._post_hook(l)))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _mod_hook(self, l: int, name: str):
        def hook(_m, _i, out):
            st = self.st
            if st["mode"] == "off":
                return None
            sp = st.get("slot_splice")
            if sp is not None and l == sp["block"] and name in sp["values"]:
                out = out.clone()
                ri, ti = st["mask_idx"]
                out[ri, ti] = sp["values"][name].to(out.dtype)
                st["out"][name] = out
                return out
            st["out"][name] = out
            return None
        return hook

    def _pre_hook(self, l: int):
        def hook(_m, args, kwargs):
            st = self.st
            if st["mode"] == "off":
                return None
            hs = args[0] if args else kwargs["hidden_states"]
            st["rin"] = hs
            if st.get("resid") is not None:
                st["resid"][:, :, l] = hs.float()
            return None
        return hook

    def _post_hook(self, l: int):
        def hook(_m, _i, out):
            st = self.st
            if st["mode"] == "off":
                return None
            hs = out[0] if isinstance(out, tuple) else out
            if st["mode"] == "clean":
                self._clean_block(l, hs)
            elif st["mode"] == "calib":
                st["grab"](l)
            else:
                if st.get("drift") is not None:
                    self._drift_block(l)
                if l in st["active"] and st["slots"] in ("write", "mlp"):
                    hs = self._splice(l, hs)
            if st.get("resid") is not None and l == self.L - 1:
                st["resid"][:, :, self.L] = hs.float()
            st["out"] = {}
            if hs is not (out[0] if isinstance(out, tuple) else out):
                return (hs, *out[1:]) if isinstance(out, tuple) else hs
            return None
        return hook

    # -- chunk assembly ----------------------------------------------------------------------------------------
    def _live_chunk(self, l: int, ri: Tensor, ti: Tensor) -> Tensor:
        """Chunk of block ``l`` at positions (ri, ti) from this forward's module outputs (fp32)."""
        st = self.st
        c = torch.zeros(ri.shape[0], D_CHUNK, device=self.dev)
        for slot in SLOT_NAMES:
            if slot in ("boundary_in", "boundary_out"):
                continue
            s, e = SLOT_OFFSETS[slot]
            srcs = SPEC.sources(slot)
            c[:, s:e] = torch.cat([st["out"][h][ri, ti].float() for h in srcs], -1)
        r_in = st["rin"][ri, ti].float()
        if l == 0:
            s, e = SLOT_OFFSETS["boundary_in"]
            c[:, s:e] = r_in
        if l == self.L - 1:
            s, e = SLOT_OFFSETS["boundary_out"]
            a, m = st["out"]["attn_proj_out"][ri, ti].float(), st["out"]["mlp_proj_out"][ri, ti].float()
            c[:, s:e] = self.norm(r_in + a + m).float()
        return c

    def _bid(self, n: int, l: int) -> Tensor:
        return torch.full((n,), l, dtype=torch.long, device=self.dev)

    @torch.no_grad()
    def encode(self, chunk: Tensor, l: int) -> tuple[Tensor, Tensor]:
        mus, lvs = [], []
        for s in range(0, chunk.shape[0], self.cfg.micro):
            x = chunk[s:s + self.cfg.micro]
            mu, lv = self.vae.encode(self.cn.forward_per_item(x, self._bid(x.shape[0], l)))
            mus.append(mu.float())
            lvs.append(lv.float())
        if not mus:
            z = torch.zeros(0, self.vae.d_latent, device=self.dev)
            return z, z
        return torch.cat(mus), torch.cat(lvs)

    @torch.no_grad()
    def decode(self, z: Tensor, l: int) -> Tensor:
        outs = [self.vae.decode(z[s:s + self.cfg.micro], self._bid(z[s:s + self.cfg.micro].shape[0], l)).float()
                for s in range(0, z.shape[0], self.cfg.micro)]
        if not outs:
            return torch.zeros(0, D_CHUNK, device=self.dev)
        out = torch.cat(outs)
        if getattr(self, "space", "option_d") == "option_4":
            out = self.cn.invert_per_item(out, self._bid(out.shape[0], l))
        return out

    # -- clean pass: fills the bank block by block --------------------------------------------------------------
    def _clean_block(self, l: int, hs: Tensor) -> None:
        st, bank = self.st, self.st["bank"]
        bi, ti = bank["sub_idx"]
        a = st["out"]["attn_proj_out"][bi, ti].float()
        m = st["out"]["mlp_proj_out"][bi, ti].float()
        bank["a"][:, l], bank["m"][:, l] = a, m
        seq = bank["seq_of_sub"]
        if self.saes is not None:
            m_sae = self.saes[l](m)
            bank["w"]["sae"][:, l, 1] = m_sae
            bank["w"]["sae"][:, l, 0] = a
            bank["err_sae"][:, l] = (m_sae - m).norm(dim=-1)
            self._mlp_recon("sae", l, m_sae, m, seq)
        if self.vae is None or not bank["need_mu"]:
            return
        chunk = self._live_chunk(l, bi, ti)
        mu, lv = self.encode(chunk, l)
        bank["mu"][:, l], bank["lv"][:, l] = mu, lv
        self._acc("rate/vae", l, 0.5 * (mu.pow(2) + lv.exp() - lv - 1).sum(-1), seq)
        lw_mask = self.cn.mask[l]
        probe = bank["probe_of_sub"]
        if bank.get("clean_probe") is not None:
            bank["clean_probe"][:, l] = chunk[probe]
        for src in bank["latent_sources"]:
            if src == "vae_tf":
                z = mu
            elif src == "vae_sample":
                z = mu + (0.5 * lv).exp() * bank["eps"][:, l]
            else:
                z = bank["z"][src][:, l]
                self._latent_scores(src, l, z, mu, lv, seq)
            dec = self.decode(z, l)
            (sa, ea), (sm, em) = SLOT_OFFSETS["attn_proj_out"], SLOT_OFFSETS["mlp_proj_out"]
            bank["w"][src][:, l, 0], bank["w"][src][:, l, 1] = dec[:, sa:ea], dec[:, sm:em]
            if l == 0:
                s0, e0 = SLOT_OFFSETS["boundary_in"]
                bank["bin0"][src] = dec[:, s0:e0]
            if l == self.L - 1:
                s7, e7 = SLOT_OFFSETS["boundary_out"]
                bank["bout"][src] = dec[:, s7:e7]
            if src in bank["dec_probe"]:
                bank["dec_probe"][src][:, l] = dec[probe]
            self._slot_recon(src, l, dec, chunk, lw_mask, seq)
            self._mlp_recon(src, l, dec[:, sm:em], m, seq)
        if "vae_tf" in bank["latent_sources"]:   # VAE error norms per slot: the noise controls' scale
            w = bank["w"]["vae_tf"][:, l]
            bank["err"][:, l, 0] = (w[:, 0] - a).norm(dim=-1)
            bank["err"][:, l, 1] = (w[:, 1] - m).norm(dim=-1)

    def _acc(self, key: str, l: int, v: Tensor, seq: Tensor) -> None:
        acc, B = self.st["bank"]["per_seq"], self.st["bank"]["B"]
        if key not in acc:
            acc[key] = torch.zeros(B, self.L, dtype=torch.float64, device=self.dev)
        acc[key][:, l].index_add_(0, seq, v.double())

    def _mlp_recon(self, src: str, l: int, y: Tensor, x: Tensor, seq: Tensor) -> None:
        """MLP-out reconstruction of block ``l`` (SAE conventions): squared error, squared deviation from the
        calibration mean (FVU denominator), squared norm (NMSE denominator), cosine, count."""
        if self.calib is None:
            return
        sq = (y - x).pow(2).sum(-1)
        for k, v in (("sq", sq), ("dm", (x - self.calib["mean_m"][l]).pow(2).sum(-1)), ("nx", x.pow(2).sum(-1)),
                     ("cos", F.cosine_similarity(y, x, dim=-1)), ("n", torch.ones_like(sq))):
            self._acc(f"mlp/{src}/{k}", l, v, seq)

    def _slot_recon(self, src: str, l: int, dec: Tensor, chunk: Tensor, mask: Tensor, seq: Tensor) -> None:
        acc = self.st["bank"]["per_seq"]
        B = self.st["bank"]["B"]
        for j, slot in enumerate(SLOT_NAMES):
            s, e = SLOT_OFFSETS[slot]
            if mask[s] <= 0:
                continue
            x, y = chunk[:, s:e], dec[:, s:e]
            sq = (y - x).pow(2).sum(-1)
            nx = x.pow(2).sum(-1)
            cos = F.cosine_similarity(y, x, dim=-1)
            for key, v in (("sq", sq), ("nx", nx), ("cos", cos), ("n", torch.ones_like(sq))):
                k = f"recon/{src}/{key}"
                if k not in acc:
                    acc[k] = torch.zeros(B, self.L, len(SLOT_NAMES), dtype=torch.float64, device=self.dev)
                acc[k][:, l, j].index_add_(0, seq, v.double())

    def _latent_scores(self, src: str, l: int, z: Tensor, mu: Tensor, lv: Tensor, seq: Tensor) -> None:
        acc, B = self.st["bank"]["per_seq"], self.st["bank"]["B"]
        d2 = (z - mu).pow(2) / lv.exp()
        nll = 0.5 * (d2 + lv + math.log(2 * math.pi)).mean(-1)
        for key, v in (("nll", nll), ("mahal", d2.mean(-1))):
            k = f"lat/{src}/{key}"
            if k not in acc:
                acc[k] = torch.zeros(B, self.L, dtype=torch.float64, device=self.dev)
            acc[k][:, l].index_add_(0, seq, v.double())

    # -- treated pass ------------------------------------------------------------------------------------------
    def _src_writes(self, l: int, ri: Tensor, ti: Tensor) -> tuple[Tensor, Tensor]:
        st, bank = self.st, self.st["bank"]
        src = st["source"]
        a_live = st["out"]["attn_proj_out"][ri, ti].float()
        m_live = st["out"]["mlp_proj_out"][ri, ti].float()
        sr = bank["sub_row"][st["row_seq"][ri], ti]
        if (sr < 0).any():
            raise RuntimeError("substitution mask outside the bank's eligible positions")
        if src == "identity":
            return a_live, m_live
        if src == "vae":
            rec = self.decode(self.encode(self._live_chunk(l, ri, ti), l)[0], l)
            (sa, ea), (sm, em) = SLOT_OFFSETS["attn_proj_out"], SLOT_OFFSETS["mlp_proj_out"]
            return rec[:, sa:ea], rec[:, sm:em]
        if src == "sae":
            return a_live, self.saes[l](m_live)
        if src in bank["w"]:
            w = bank["w"][src][sr, l]
            return w[:, 0], w[:, 1]
        if src == "meanabl":
            return (self.calib["mean_a"][l].expand_as(a_live), self.calib["mean_m"][l].expand_as(m_live))
        if src == "zero":
            return torch.zeros_like(a_live), torch.zeros_like(m_live)
        if src.startswith("noise_"):
            from specdec_af.ldm.data import batch_generator
            g = batch_generator(self.cfg.seed, _TAG["noise"], bank["batch_key"], l, int(st["single"]))
            if src.endswith("_sae"):
                err = torch.stack([torch.zeros_like(bank["err_sae"][sr, l]), bank["err_sae"][sr, l]], -1)
            else:
                err = bank["err"][sr, l]
            out = []
            for j, x in enumerate((a_live, m_live)):
                n = torch.randn(x.shape, generator=g).to(self.dev)
                if src.startswith("noise_cov"):
                    n = n @ self.calib["chol"][l, j].T
                out.append(x + n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12) * err[:, j:j + 1])
            return out[0], out[1]
        raise ValueError(f"source {src!r} not available (bank has {sorted(bank['w'])})")

    def _splice(self, l: int, hs: Tensor) -> Tensor:
        st = self.st
        ri, ti = st["mask_idx"]
        if ri.numel() == 0:
            return hs
        a, m = self._src_writes(l, ri, ti)
        if st["slots"] == "mlp":
            a = st["out"]["attn_proj_out"][ri, ti].float()
        new = st["rin"][ri, ti].float() + a + m
        hs = hs.clone()
        hs[ri, ti] = new.to(hs.dtype)
        return hs

    def _drift_block(self, l: int) -> None:
        st, bank = self.st, self.st["bank"]
        ri, ti = st["drift"]
        if ri.numel() == 0:
            return
        mu, lv = self.encode(self._live_chunk(l, ri, ti), l)
        sr = bank["sub_row"][ri, ti]
        st["drift_kl"][:, l] = gauss_kl(bank["mu"][sr, l], bank["lv"][sr, l], mu, lv)

    # -- batch preparation -------------------------------------------------------------------------------------
    @torch.no_grad()
    def prepare(self, tokens: Tensor, lengths: Tensor, seq_ids: Tensor, *, sub_min: int, conds: list[Cond],
                batch_key: int, target: Tensor | None = None, z_cache: dict | None = None,
                minimal: bool = False) -> dict:
        """Clean pass + bank for one batch. ``z_cache`` (decoding): ``{source: z [B, T_prev, L, d]}`` of DiT samples
        already drawn for the first ``T_prev`` positions of these rows; only newer positions are sampled (a position's
        condition depends on its prefix only, so the cached samples stay valid). ``bank["z_dense"]`` is the update."""
        cfg, dev = self.cfg, self.dev
        tokens, lengths, seq_ids = tokens.to(dev), lengths.to(dev), torch.as_tensor(seq_ids).to(dev)
        B, T = tokens.shape
        ar = torch.arange(T, device=dev)[None]
        sub_mask = (ar < lengths[:, None]) & (ar >= sub_min) & (tokens != BOS_ID)
        score_mask = sub_mask & (ar < (lengths[:, None] - 1))
        sub_idx = sub_mask.nonzero(as_tuple=True)
        sub_row = torch.full((B, T), -1, dtype=torch.long, device=dev)
        sub_row[sub_idx] = torch.arange(sub_idx[0].numel(), device=dev)
        Ns = sub_idx[0].numel()
        # probe / single / fd positions: deterministic per global sequence id
        probe_mask = torch.zeros_like(score_mask)
        single_pos: list[list[int]] = []
        fd_mask = torch.zeros_like(score_mask)
        for b in range(B):
            cand = score_mask[b].nonzero().flatten().cpu().numpy()
            rng = np.random.default_rng([cfg.seed, _TAG["probe"], int(seq_ids[b])])
            pr = rng.permutation(cand)
            probe_mask[b, torch.as_tensor(pr[:cfg.probe_per_seq], device=dev, dtype=torch.long)] = True
            rs = np.random.default_rng([cfg.seed, _TAG["single"], int(seq_ids[b])])
            single_pos.append(sorted(rs.permutation(cand)[:cfg.single_per_seq].tolist()))
            rf = np.random.default_rng([cfg.seed, _TAG["fd"], int(seq_ids[b])])
            keep = rf.permutation(cand)[:cfg.fd_per_seq] if cfg.fd_per_seq else cand
            fd_mask[b, torch.as_tensor(keep, device=dev, dtype=torch.long)] = True
        need = {c.source for c in conds}
        # minimal (decoding): only the latents the conditions use; otherwise vae_tf always (FD, recon, noise scale)
        latent_sources = [s for s in LATENT_SOURCES
                          if s in need or (s == "vae_tf" and self.vae is not None and not minimal)]
        # VAE-norm noise needs the VAE's round-trip error; the *_sae variants take the SAE's (base model: no VAE)
        if any(s.startswith("noise") and not s.endswith("_sae") for s in need) and "vae_tf" not in latent_sources:
            latent_sources.insert(0, "vae_tf")
        if self.vae is None and (set(latent_sources) or need & {"vae", "noise_iso", "noise_cov"}):
            raise ValueError("these conditions need a VAE")
        if self.dit is None and need & set(DIT_KINDS):
            raise ValueError("dit* conditions need an LDM checkpoint")
        if self.saes is None and need & {"sae", "noise_iso_sae", "noise_cov_sae"}:
            raise ValueError("sae conditions need --sae-dir")
        dz = self.vae.d_latent if self.vae is not None else 0
        bank: dict = {"B": B, "T": T, "tokens": tokens, "lengths": lengths, "seq_ids": seq_ids, "sub_mask": sub_mask,
                      "score_mask": score_mask, "sub_idx": sub_idx, "sub_row": sub_row, "probe_mask": probe_mask,
                      "fd_mask": fd_mask, "single_pos": single_pos, "batch_key": int(batch_key),
                      "seq_of_sub": sub_idx[0], "probe_of_sub": probe_mask[sub_idx],
                      "latent_sources": latent_sources, "per_seq": {}, "target": target,
                      "need_mu": bool(latent_sources) or not minimal,
                      "a": torch.zeros(Ns, self.L, self.d, device=dev), "m": torch.zeros(Ns, self.L, self.d, device=dev),
                      "w": {}, "bin0": {}, "bout": {}, "z": {}, "dec_probe": {}}
        for src in latent_sources + (["sae"] if self.saes is not None else []):
            bank["w"][src] = torch.zeros(Ns, self.L, 2, self.d, device=dev)
        if self.saes is not None:
            bank["err_sae"] = torch.zeros(Ns, self.L, device=dev)
        if self.vae is not None:
            bank["mu"] = torch.zeros(Ns, self.L, dz, device=dev)
            bank["lv"] = torch.zeros(Ns, self.L, dz, device=dev)
            bank["err"] = torch.zeros(Ns, self.L, 2, device=dev)
            from specdec_af.ldm.data import batch_generator
            if "vae_sample" in latent_sources:
                bank["eps"] = torch.randn(Ns, self.L, dz, generator=batch_generator(cfg.seed, _TAG["eps"], batch_key)).to(dev)
            if cfg.consistency:
                n_probe = int(bank["probe_of_sub"].sum())
                bank["clean_probe"] = torch.zeros(n_probe, self.L, D_CHUNK, device=dev)
                for src in ("vae_tf", "dit"):
                    if src in latent_sources:
                        bank["dec_probe"][src] = torch.zeros(n_probe, self.L, D_CHUNK, device=dev)
        # DiT samples at every eligible position (paired across all conditions of this batch)
        bank["z_dense"] = {}
        for src in latent_sources:
            if src in DIT_KINDS:
                kind = DIT_KINDS[src]
                bi, ti = sub_idx
                dense = torch.zeros(B, T, self.L, dz, device=dev)
                prev = (z_cache or {}).get(src)
                have = torch.zeros(B, T, dtype=torch.bool, device=dev)
                if prev is not None:
                    tp = min(prev.shape[1], T)
                    dense[:, :tp] = prev[:, :tp]
                    have[:, :tp] = True
                new = ~have[bi, ti]
                if new.any():
                    rows = tokens[(bi[new] + 1) % B] if kind == "shuf" else tokens[bi[new]]
                    dense[bi[new], ti[new]] = self.dit.sample(rows, ti[new], kind, self.L, dz, key=(batch_key,),
                                                              micro=cfg.dit_micro)
                bank["z"][src] = dense[bi, ti]
                bank["z_dense"][src] = dense
        # clean forward (fp32): fills a / m / mu / lv / writes / per-slot recon block by block
        resid = torch.zeros(B, T, self.L + 1, self.d, device=dev)
        self.st = {"mode": "clean", "out": {}, "bank": bank, "resid": resid}
        try:
            out = _inner(self.model)(input_ids=tokens, use_cache=False, output_attentions=cfg.attn_div)
        finally:
            self.st = {"mode": "off"}
        bank["resid"] = resid
        bank["attn"] = [a.float() for a in out.attentions] if cfg.attn_div else None
        h = out.last_hidden_state
        score_idx = score_mask.nonzero(as_tuple=True)
        bank["score_idx"] = score_idx
        score_row = torch.full((B, T), -1, dtype=torch.long, device=dev)
        score_row[score_idx] = torch.arange(score_idx[0].numel(), device=dev)
        bank["score_row"] = score_row
        bank["gold"] = tokens[score_idx[0], score_idx[1] + 1]
        bank["lp"] = readout(self.model.lm_head, h[score_idx])          # clean logits (fp32)
        bank["last_logits"] = readout(self.model.lm_head, h[torch.arange(B, device=dev), lengths - 1])
        probe_idx = probe_mask.nonzero(as_tuple=True)
        bank["probe_idx"] = probe_idx
        bank["lens_lp"] = torch.stack([readout(self.model.lm_head, self.norm(resid[:, :, l + 1][probe_idx]))
                                       for l in range(self.L)], 1)                 # clean lens logits
        # clean residual spread around the calibration mean (FVU denominators), per sequence and layer
        if self.calib is not None:
            r = resid[score_idx][:, 1:]                       # [Nsc, L, d]
            var = (r - self.calib["resid_mean"][1:]).pow(2).sum(-1)
            bank["per_seq"]["clean/res_var"] = torch.zeros(B, self.L, dtype=torch.float64, device=dev).index_add_(
                0, score_idx[0], var.double())
        bank["per_seq"]["n_score"] = score_mask.sum(1).double()
        bank["per_seq"]["n_probe"] = probe_mask.sum(1).double()
        return bank

    # -- one condition -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def run(self, bank: dict, cond: Cond) -> dict:
        cfg, dev = self.cfg, self.dev
        B, T = bank["B"], bank["T"]
        res: dict = {"cond": cond.name}
        if cond.scope == "clean":
            tok = {k: [] for k in ("ce", "gold_top1", "ent_q", "conf_q")}
            for s in range(0, bank["lp"].shape[0], 256):      # rows: fp64 [rows, V] at a time
                lp = F.log_softmax(bank["lp"][s:s + 256].double(), -1)
                g = bank["gold"][s:s + 256]
                p = lp.exp()
                tok["ce"].append(-lp.gather(1, g[:, None])[:, 0])
                tok["gold_top1"].append((lp.argmax(-1) == g).double())
                tok["ent_q"].append(-(p * lp).sum(-1))
                tok["conf_q"].append(p.max(-1).values)
            res["tok"] = {k: (torch.cat(v).float() if v else torch.zeros(0, device=self.dev)) for k, v in tok.items()}
            return res
        if cond.scope == "teacher_bf16":
            if self.teacher_bf16 is None:
                raise ValueError("teacher_bf16 needs the bf16 teacher")
            h = _inner(self.teacher_bf16)(input_ids=bank["tokens"], use_cache=False).last_hidden_state
            logits = readout(self.teacher_bf16.lm_head, h[bank["score_idx"]])
            res["tok"] = token_metrics(logits, bank["lp"], bank["gold"])
            return res
        if cond.scope == "T":
            sc = bank["sub_row"][bank["score_idx"]]
            logits = readout(self.model.lm_head, bank["bout"][cond.source][sc])
            res["tok"] = token_metrics(logits, bank["lp"], bank["gold"])
            last = bank["sub_row"][torch.arange(B, device=dev), bank["lengths"] - 1]
            if (last >= 0).all():
                res["last_logits"] = readout(self.model.lm_head, bank["bout"][cond.source][last])
            return res
        if cond.single:
            rows = [(b, p) for b in range(B) for p in bank["single_pos"][b]]
            if not rows:
                return res | {"tok": {k: torch.zeros(0) for k in TOKEN_KEYS}, "single_idx": (torch.zeros(0), torch.zeros(0))}
            row_seq = torch.tensor([r[0] for r in rows], device=dev)
            ppos = torch.tensor([r[1] for r in rows], device=dev)
            tokens = bank["tokens"][row_seq]
            R = len(rows)
            mask = torch.zeros(R, T, dtype=torch.bool, device=dev)
            mask[torch.arange(R, device=dev), ppos] = True
        else:
            row_seq = torch.arange(B, device=dev)
            tokens, mask, R = bank["tokens"], bank["sub_mask"], B
        mask_idx = mask.nonzero(as_tuple=True)
        st = {"mode": "treat", "out": {}, "bank": bank, "active": cond.active, "slots": cond.slots,
              "source": cond.source, "row_seq": row_seq, "mask_idx": mask_idx, "single": cond.single, "resid": None}
        if cond.slots in SLOT_GROUPS:
            st["slot_splice"] = {"block": cond.block, "values": self._slot_values(bank, cond, row_seq, mask_idx)}
        full_metrics = not cond.single
        if full_metrics:
            st["resid"] = torch.zeros(R, T, self.L + 1, self.d, device=dev)
            if cfg.latent_drift and self.vae is not None and cond.slots == "write":
                pidx = bank["probe_mask"].nonzero(as_tuple=True)
                st["drift"] = pidx
                st["drift_kl"] = torch.zeros(pidx[0].numel(), self.L, device=dev)
        want_attn = (full_metrics and cfg.attn_div and cond.slots == "write"
                     and (("F" in cfg.attn_scopes and cond.scope == "P" and cond.block == self.L - 1)
                          or ("B" in cfg.attn_scopes and cond.scope == "B")))
        self.st = st
        try:
            out = _inner(self.model)(input_ids=tokens, use_cache=False, output_attentions=want_attn)
        finally:
            self.st = {"mode": "off"}
        h = out.last_hidden_state
        if cond.single:
            sidx = (torch.arange(R, device=dev), ppos)
            ok = bank["score_row"][row_seq, ppos]
            logits = readout(self.model.lm_head, h[sidx])
            res["tok"] = token_metrics(logits, bank["lp"][ok], bank["gold"][ok])
            res["single_idx"] = (bank["seq_ids"].cpu()[row_seq.cpu()], ppos.cpu())
            return res
        score_idx = bank["score_idx"]
        res["last_logits"] = readout(self.model.lm_head, h[torch.arange(B, device=dev), bank["lengths"] - 1])
        res["tok"] = token_metrics(readout(self.model.lm_head, h[score_idx]), bank["lp"], bank["gold"])
        ps = res["per_seq"] = {}
        rt, rc = st["resid"][score_idx][:, 1:], bank["resid"][score_idx][:, 1:]       # [Nsc, L, d]
        diff = (rt - rc)
        sq = diff.pow(2).sum(-1)
        rel = diff.norm(dim=-1) / rc.norm(dim=-1).clamp_min(1e-8)
        cos = F.cosine_similarity(rt, rc, dim=-1)
        for k, v in (("res_sq", sq), ("res_rel", rel), ("res_cos", cos)):
            ps[k] = torch.zeros(B, self.L, dtype=torch.float64, device=dev).index_add_(0, score_idx[0], v.double())
        # logit lens at probe positions
        pidx = bank["probe_idx"]
        lens_kl, lens_top1 = [], []
        for l in range(self.L):
            lq = F.log_softmax(readout(self.model.lm_head, self.norm(st["resid"][:, :, l + 1][pidx])).double(), -1)
            lp = F.log_softmax(bank["lens_lp"][:, l].double(), -1)
            lens_kl.append((lp.exp() * (lp - lq)).sum(-1))
            lens_top1.append((lp.argmax(-1) == lq.argmax(-1)).double())
        for k, v in (("lens_kl", torch.stack(lens_kl, 1)), ("lens_top1", torch.stack(lens_top1, 1))):
            ps[k] = torch.zeros(B, self.L, dtype=torch.float64, device=dev).index_add_(0, pidx[0], v)
        if st.get("drift") is not None:
            ps["drift_kl"] = torch.zeros(B, self.L, dtype=torch.float64, device=dev).index_add_(
                0, pidx[0], st["drift_kl"].double())
        if want_attn and bank["attn"] is not None:
            ps["attn_kl"] = self._attn_kl(bank, out.attentions)
        res["resid_treated"] = st["resid"]
        return res

    def _slot_values(self, bank: dict, cond: Cond, row_seq: Tensor, mask_idx) -> dict[str, Tensor]:
        """Decoded component slots of block ``cond.block`` from the banked latent, at the masked positions."""
        ri, ti = mask_idx
        sr = bank["sub_row"][row_seq[ri], ti]
        l = cond.block
        if cond.source == "vae_tf":
            z = bank["mu"][sr, l]
        elif cond.source == "vae_sample":
            z = bank["mu"][sr, l] + (0.5 * bank["lv"][sr, l]).exp() * bank["eps"][sr, l]
        else:
            z = bank["z"][cond.source][sr, l]
        dec = self.decode(z, l)
        out = {}
        for name in SLOT_GROUPS[cond.slots]:
            sl = self._sub.get(name) or slice(*SLOT_OFFSETS[name])
            out[name] = dec[:, sl]
        return out

    def _attn_kl(self, bank: dict, attn_t) -> Tensor:
        """Per sequence, layer, head: sum over scored query positions of KL(attn_clean || attn_treated)."""
        B = bank["B"]
        qmask = bank["score_mask"]
        out = torch.zeros(B, self.L, self.H, dtype=torch.float64, device=self.dev)
        for l, (ac, at) in enumerate(zip(bank["attn"], attn_t)):
            ac, at = ac.double(), at.double()                         # [B, H, T, T]
            kl = (ac * (ac.clamp_min(1e-30).log() - at.clamp_min(1e-30).log())).sum(-1)   # [B, H, T]
            out[:, l] = (kl * qmask[:, None, :]).sum(-1)
        return out


# ----------------------------------------------------------------------
# Calibration (means, covariances, standardization statistics)
# ----------------------------------------------------------------------

@torch.no_grad()
def calibrate(engine: Engine, tokens: Tensor, lengths: Tensor, *, p_min: int = 32, batch: int = 4,
              n_latent_positions: int = 20000) -> dict:
    """Clean pass over calibration windows (disjoint from every eval set): per-block means and covariance Cholesky
    factors of the two writes (meanabl / noise_cov), the residual mean per layer (FVU), per-dim mean / std of the
    residual at ``fd_layers`` (GLP-style FD standardization) and of the VAE posterior mean per block (latent FD)."""
    L, d, dev = engine.L, engine.d, engine.dev
    s_a = torch.zeros(L, d, dtype=torch.float64, device=dev)
    s_m = torch.zeros_like(s_a)
    mom = {(j, l): Moments(d, dev) for j in range(2) for l in range(L)}
    r_sum = torch.zeros(L + 1, d, dtype=torch.float64, device=dev)
    r_sq = torch.zeros_like(r_sum)
    dz = engine.vae.d_latent if engine.vae is not None else 0
    lat = torch.zeros(L, 3, dz, dtype=torch.float64, device=dev) if dz else None   # [n, sum, sum sq] per dim
    n, n_lat = 0, 0
    for s in range(0, tokens.shape[0], batch):
        tk, ln = tokens[s:s + batch].to(dev), lengths[s:s + batch].to(dev)
        idx = _calib_positions(tk, ln, p_min).nonzero(as_tuple=True)
        cap: dict = {}
        resid = torch.zeros(tk.shape[0], tk.shape[1], L + 1, d, device=dev)
        take_lat = lat is not None and n_lat < n_latent_positions

        def grab(l, _cap=cap, _idx=idx, _lat=take_lat):
            out = engine.st["out"]
            _cap[l] = (out["attn_proj_out"][_idx].float(), out["mlp_proj_out"][_idx].float())
            if _lat:
                mu = engine.encode(engine._live_chunk(l, *_idx), l)[0].double()
                lat[l, 0] += mu.shape[0]
                lat[l, 1] += mu.sum(0)
                lat[l, 2] += mu.pow(2).sum(0)
        engine.st = {"mode": "calib", "out": {}, "resid": resid, "grab": grab}
        try:
            _inner(engine.model)(input_ids=tk, use_cache=False)
        finally:
            engine.st = {"mode": "off"}
        for l in range(L):
            a, m = cap[l]
            s_a[l] += a.double().sum(0)
            s_m[l] += m.double().sum(0)
            mom[(0, l)].add(a)
            mom[(1, l)].add(m)
        r = resid[idx].double()                 # [N, L+1, d]
        r_sum += r.sum(0)
        r_sq += r.pow(2).sum(0)
        n += idx[0].numel()
        n_lat += idx[0].numel()
    if n < 2:
        raise ValueError("calibration needs at least two positions")
    chol = torch.zeros(L, 2, d, d, device=dev)
    for (j, l), mo in mom.items():
        _, cov = mo.stats()
        cov = cov.to(dev)
        jitter = 1e-6 * cov.diagonal().mean().clamp_min(1e-12)
        chol[l, j] = torch.linalg.cholesky(cov + jitter * torch.eye(d, device=dev, dtype=cov.dtype)).float()
    r_mean = r_sum / n
    r_std = (r_sq / n - r_mean.pow(2)).clamp_min(1e-12).sqrt()
    out = {"mean_a": (s_a / n).float(), "mean_m": (s_m / n).float(), "chol": chol,
           "resid_mean": r_mean.float(), "resid_std": r_std.float(), "n_positions": n, "p_min": p_min}
    if lat is not None:
        lm = lat[:, 1] / lat[:, 0]
        out["lat_mean"] = lm.float()
        out["lat_std"] = (lat[:, 2] / lat[:, 0] - lm.pow(2)).clamp_min(1e-12).sqrt().float()
    return out


# ----------------------------------------------------------------------
# Set runner
# ----------------------------------------------------------------------

def load_set(set_dir: Path) -> dict:
    set_dir = Path(set_dir)
    man = json.loads((set_dir / "manifest.json").read_text())
    tok = torch.from_numpy(np.load(set_dir / "tokens.npy").astype(np.int64))
    ln = torch.from_numpy(np.load(set_dir / "lengths.npy").astype(np.int64))
    tgt = torch.from_numpy(np.load(set_dir / "target.npy")) if (set_dir / "target.npy").exists() else None
    return {"manifest": man, "tokens": tok, "lengths": ln, "target": tgt}


class Collector:
    """CPU-side accumulation for one set: per-token arrays (@all share one index), per-@p arrays, per-sequence sums,
    Frechet moments, consistency errors."""

    def __init__(self, engine: Engine, conds: list[Cond]) -> None:
        self.e, self.conds = engine, conds
        self.tok: dict[str, dict[str, list]] = {c.name: {} for c in conds if not c.single}
        self.single: dict[str, dict[str, list]] = {c.name: {} for c in conds if c.single}
        self.index = {"seq": [], "pos": [], "target": []}
        self.per_seq: dict[str, list] = {}
        self.seq_ids: list = []
        self.fd: dict[tuple, Moments] = {}
        self.lat_fd: dict[tuple, Moments] = {}
        self.cons: dict[str, dict[str, list]] = {}
        self.lat_dump: dict[str, list] = {}
        self.n_dumped = 0

    def _dump_latents(self, bank: dict) -> None:
        """Latents at the probe positions (seeded by --seed, not the DiT seed: identical across sampler / seed runs)."""
        need = self.e.cfg.dump_latents - self.n_dumped
        if need <= 0 or "mu" not in bank:
            return
        rows = bank["probe_of_sub"].nonzero().flatten()[:need]
        if rows.numel() == 0:
            return
        d = self.lat_dump
        d.setdefault("seq", []).append(bank["seq_ids"].to(rows.device)[bank["seq_of_sub"][rows]].cpu())
        d.setdefault("pos", []).append(bank["sub_idx"][1][rows].cpu())
        d.setdefault("mu", []).append(bank["mu"][rows].half().cpu())
        d.setdefault("lv", []).append(bank["lv"][rows].half().cpu())
        for src, z in bank.get("z", {}).items():
            d.setdefault(f"z/{src}", []).append(z[rows].half().cpu())
        self.n_dumped += rows.numel()

    def _mom(self, store, key, d):
        if key not in store:
            store[key] = Moments(d, self.e.dev)
        return store[key]

    def add_bank(self, bank: dict) -> None:
        e, cfg = self.e, self.e.cfg
        si = bank["score_idx"]
        self.index["seq"].append(bank["seq_ids"].cpu()[si[0].cpu()])
        self.index["pos"].append(si[1].cpu())
        if cfg.dump_latents:
            self._dump_latents(bank)
        tg = bank["target"]
        self.index["target"].append(tg.to(e.dev)[si].cpu() if tg is not None else torch.zeros(si[0].numel(), dtype=torch.bool))
        self.seq_ids.append(bank["seq_ids"].cpu())
        for k, v in bank["per_seq"].items():
            self.per_seq.setdefault(k, []).append(v.cpu())
        # Frechet sets: group A (even sequence ids) = real reference, group B (odd) = lower bound + every source
        fd_idx = bank["fd_mask"].nonzero(as_tuple=True)
        grpB = (bank["seq_ids"].to(e.dev)[fd_idx[0]] % 2 == 1)
        resid = bank["resid"][fd_idx]                        # [Nfd, L+1, d]
        sr = bank["sub_row"][fd_idx]
        for L_ in cfg.fd_layers:
            self._mom(self.fd, ("real_A", L_), e.d).add(resid[~grpB, L_ + 1])
            self._mom(self.fd, ("real_B", L_), e.d).add(resid[grpB, L_ + 1])
            for src in bank["w"]:
                w = bank["w"][src][sr[grpB]]                 # [n, L, 2, d]
                if src == "sae":
                    m_clean = bank["m"][sr[grpB]]
                    r_hat = resid[grpB, L_ + 1] - (m_clean[:, :L_ + 1] - w[:, :L_ + 1, 1]).sum(1)
                else:
                    r_hat = bank["bin0"][src][sr[grpB]] + w[:, :L_ + 1].sum((1, 2))
                self._mom(self.fd, (src, L_), e.d).add(r_hat)
        if (e.vae is not None and e.calib is not None and "lat_mean" in e.calib
                and e.vae.d_latent <= cfg.max_latent_fd_dim):
            for l in range(e.L):
                mu = bank["mu"][sr, l]
                self._mom(self.lat_fd, ("real_A", l), mu.shape[-1]).add(mu[~grpB])
                self._mom(self.lat_fd, ("real_B", l), mu.shape[-1]).add(mu[grpB])
                for src, z in bank["z"].items():
                    self._mom(self.lat_fd, (src, l), mu.shape[-1]).add(z[sr[grpB], l])
                if "eps" in bank:
                    zs = bank["mu"][sr[grpB], l] + (0.5 * bank["lv"][sr[grpB], l]).exp() * bank["eps"][sr[grpB], l]
                    self._mom(self.lat_fd, ("vae_sample", l), mu.shape[-1]).add(zs)
        if cfg.consistency and bank.get("clean_probe") is not None:
            from specdec_af.analysis.consistency import load_consistency_weights, trace_consistency
            if not hasattr(self, "_cw"):
                self._cw = load_consistency_weights(e.model)
            for src, traces in (("clean", bank["clean_probe"]), *bank["dec_probe"].items()):
                errs = trace_consistency(traces, self._cw, n_layers=e.L)
                for k, v in errs.items():
                    self.cons.setdefault(src, {}).setdefault(k, []).append(v)

    def add_result(self, bank: dict, cond: Cond, res: dict) -> None:
        e, cfg = self.e, self.e.cfg
        store = self.single if cond.single else self.tok
        for k, v in res.get("tok", {}).items():
            store[cond.name].setdefault(k, []).append(v.cpu())
        if cond.single and "single_idx" in res:
            store[cond.name].setdefault("_seq", []).append(res["single_idx"][0])
            store[cond.name].setdefault("_pos", []).append(res["single_idx"][1])
        for k, v in res.get("per_seq", {}).items():
            self.per_seq.setdefault(f"{cond.name}/{k}", []).append(v.cpu())
        rt = res.get("resid_treated")
        tag = f"{cond.scope}{cond.block}" if cond.scope == "B" else (f"P{cond.block}" if cond.scope == "P" else "")
        if rt is not None and tag in cfg.fd_treated and cond.slots in ("write", "mlp"):
            fd_idx = bank["fd_mask"].nonzero(as_tuple=True)
            grpB = (bank["seq_ids"].to(e.dev)[fd_idx[0]] % 2 == 1)
            r = rt[fd_idx]
            for L_ in cfg.fd_treated_layers:
                self._mom(self.fd, (f"cond:{cond.name}", L_), e.d).add(r[grpB, L_ + 1])

    def finalize(self, out_dir: Path, meta: dict) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        e = self.e
        arrays = {f"index/{k}": torch.cat(v).numpy() for k, v in self.index.items()}
        for name, d in self.tok.items():
            for k, v in d.items():
                arrays[f"tok/{name}/{k}"] = torch.cat(v).numpy()
        for name, d in self.single.items():
            for k, v in d.items():
                arrays[f"single/{name}/{k}"] = torch.cat(v).numpy()
        arrays["seq/ids"] = torch.cat(self.seq_ids).numpy()
        for k, v in self.per_seq.items():
            arrays[f"seq/{k}"] = torch.cat(v).numpy()
        np.savez_compressed(out_dir / "arrays.npz", **arrays)
        if self.lat_dump:
            torch.save({k: torch.cat(v) for k, v in self.lat_dump.items()}, out_dir / "latents.pt")
        # Frechet distances (standardized by the calibration statistics; fp64 on CPU)
        from specdec_af.ldm.metrics import frechet_from_stats
        fd: dict = {}
        cal = e.calib or {}
        for (src, L_), mo in self.fd.items():
            if src == "real_A" or mo.n < 2:
                continue
            ref = self.fd[("real_A", L_)]
            mean, std = cal.get("resid_mean"), cal.get("resid_std")
            m_, s_ = (mean[L_ + 1], std[L_ + 1]) if mean is not None else (None, None)
            fd[f"{src}@L{L_}"] = {"fd": frechet_from_stats(*ref.stats(m_, s_), *mo.stats(m_, s_)),
                                  "fd_raw": frechet_from_stats(*ref.stats(), *mo.stats()),
                                  "n_ref": ref.n, "n": mo.n}
        lat_fd: dict = {}
        for (src, l), mo in self.lat_fd.items():
            if src == "real_A" or mo.n < 2:
                continue
            ref = self.lat_fd[("real_A", l)]
            m_, s_ = cal["lat_mean"][l], cal["lat_std"][l]
            lat_fd[f"{src}@b{l}"] = {"fd": frechet_from_stats(*ref.stats(m_, s_), *mo.stats(m_, s_)),
                                     "n_ref": ref.n, "n": mo.n}
        cons = {}
        if self.cons:
            from specdec_af.analysis.consistency import summarize_consistency
            for src, d in self.cons.items():
                cons[src] = summarize_consistency({k: torch.cat(v) for k, v in d.items()}, n_layers=e.L)
        (out_dir / "raw.json").write_text(json.dumps({"meta": meta, "fd": fd, "latent_fd": lat_fd,
                                                      "consistency": cons}, indent=1, default=str))


@torch.no_grad()
def run_set(engine: Engine, set_data: dict, conds: list[Cond], out_dir: Path, *, batch_size: int = 4,
            max_seqs: int | None = None, meta: dict | None = None, sub_min: int | None = None, log=print) -> Path:
    man = dict(set_data["manifest"])
    if sub_min is not None:                        # e.g. the matched MLP comparison at the VAE's range p >= 32
        man["sub_min_set"], man["sub_min"] = man["sub_min"], int(sub_min)
    tok, ln, tgt = set_data["tokens"], set_data["lengths"], set_data["target"]
    N = tok.shape[0] if max_seqs is None else min(max_seqs, tok.shape[0])
    col = Collector(engine, conds)
    t0 = time.time()
    timing: dict[str, float] = {}
    for bi, s in enumerate(range(0, N, batch_size)):
        e_ = min(s + batch_size, N)
        T = int(ln[s:e_].max())
        tb = time.time()
        bank = engine.prepare(tok[s:e_, :T], ln[s:e_], torch.arange(s, e_), sub_min=int(man["sub_min"]),
                              conds=conds, batch_key=bi, target=None if tgt is None else tgt[s:e_, :T])
        timing["prepare"] = timing.get("prepare", 0) + time.time() - tb
        col.add_bank(bank)
        for c in conds:
            tc = time.time()
            col.add_result(bank, c, engine.run(bank, c))
            timing[c.name] = timing.get(c.name, 0) + time.time() - tc
        del bank
        if bi % 10 == 0 or e_ == N:
            log(f"  [{man['name']}] {e_}/{N} seqs  {time.time() - t0:.0f}s", flush=True)
    meta = dict(meta or {}) | {"set": man, "n_seqs": N, "conditions": [c.name for c in conds],
                               "config": asdict(engine.cfg), "timing_s": timing, "wall_s": time.time() - t0}
    col.finalize(out_dir, meta)
    return out_dir


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def _fd_overrides(args, L: int) -> dict:
    """``--fd-layers`` / ``--fd-treated-layers`` (ints or ``all``) and ``--fd-treated`` (scope tags or ``all``)."""
    out: dict = {}
    for flag, key in (("fd_layers", "fd_layers"), ("fd_treated_layers", "fd_treated_layers")):
        v = getattr(args, flag, None)
        if v:
            out[key] = tuple(range(L)) if v == ["all"] else tuple(int(x) for x in v)
    v = getattr(args, "fd_treated", None)
    if v:
        out["fd_treated"] = (tuple(f"{s}{b}" for s in "BP" for b in range(L)) if v == ["all"] else tuple(v))
    return out


def build_engine(args, device) -> tuple[Engine, dict]:
    from specdec_af.data.stream import load_frozen_llama
    model_name = args.model or SPEC.hf_name
    model = load_frozen_llama(model_name, device=device, dtype=torch.float32)
    model.set_attn_implementation("eager")
    vae = cn = dit = saes = None
    meta: dict = {"model": model_name}
    ldm_ckpt = Path(args.ldm_checkpoint) if args.ldm_checkpoint else None
    if ldm_ckpt is not None:
        dit = DiTHandle(ldm_ckpt, device=device, steps=args.dit_steps, cfg_w=args.dit_cfg_w, weights=args.dit_weights,
                        seed=args.seed if args.dit_seed is None else args.dit_seed, sampler=args.dit_sampler)
        meta["dit"] = dit.describe() | {"checkpoint": str(ldm_ckpt)}
    vae_ckpt = Path(args.vae_checkpoint) if args.vae_checkpoint else (dit.vae_checkpoint if dit else None)
    if dit is not None and args.vae_checkpoint and Path(args.vae_checkpoint).resolve() != dit.vae_checkpoint.resolve():
        raise ValueError(f"the LDM was trained on {dit.vae_checkpoint}, not {args.vae_checkpoint}")
    space = "option_d"
    if vae_ckpt is not None:
        from specdec_af.training.checkpoint import load_vae_checkpoint
        ld = load_vae_checkpoint(vae_ckpt, device=device)
        vae, cn, space = ld["vae"], ld["chunk_norm"], ld["mode"]
        meta["vae"] = {"checkpoint": str(vae_ckpt), "step": ld["step"], "space": space}
    if args.sae_dir:
        from specdec_af.analysis.sae_baseline import load_all
        saes = load_all(args.sae_dir, len(_blocks(model)), device=device,
                        dtype=torch.bfloat16 if args.sae_dtype == "bf16" else torch.float32)
        meta["sae"] = {"dir": str(args.sae_dir), "dtype": args.sae_dtype, "k": saes[0].k,
                       "n_latents": int(saes[0].W_enc.shape[0])}
    t16 = None
    if args.teacher_bf16:
        t16 = load_frozen_llama(model_name, device=device, dtype=torch.bfloat16)
    cfg = FidelityConfig(probe_per_seq=args.probe_per_seq, single_per_seq=args.single_per_seq,
                         fd_per_seq=args.fd_per_seq, seed=args.seed, attn_div=not args.no_attn,
                         **_fd_overrides(args, len(_blocks(model))), dump_latents=args.dump_latents,
                         latent_drift=not args.no_drift, micro=args.micro)
    eng = Engine(model, vae=vae, chunk_norm=cn, dit=dit, saes=saes, teacher_bf16=t16, cfg=cfg)
    eng.space = space
    return eng, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets-dir", type=Path, required=True, help="output of scripts/aicr/build_eval_sets.py")
    ap.add_argument("--sets", nargs="+", required=True, help="set names under --sets-dir (e.g. owt_glp wikitext)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", default=["preset:core"], help="names and/or preset:<core|full|smoke|base_sae|mlp|fd|fd_blocks_B|fd_blocks_P|noise_chains_write|noise_chains_mlp|sampler>")
    ap.add_argument("--vae-checkpoint", default=None, help="default: the LDM's VAE")
    ap.add_argument("--ldm-checkpoint", default=None)
    ap.add_argument("--sae-dir", default=None, help="local copy of EleutherAI/sae-Llama-3.2-1B-131k")
    ap.add_argument("--sae-dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--model", default=None, help="teacher (default: the family's Instruct model)")
    ap.add_argument("--teacher-bf16", action="store_true", help="load a bf16 copy for the teacher_bf16 condition")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-seqs", type=int, default=None)
    ap.add_argument("--sub-min", type=int, default=None, help="override the sets' first substitutable position")
    ap.add_argument("--calib-seqs", type=int, default=128)
    ap.add_argument("--probe-per-seq", type=int, default=16)
    ap.add_argument("--single-per-seq", type=int, default=4)
    ap.add_argument("--fd-per-seq", type=int, default=None)
    ap.add_argument("--dump-latents", type=int, default=0, help="save latents at the first N probe positions")
    ap.add_argument("--fd-layers", nargs="+", default=None, help="residual layers for the source FD (ints or 'all')")
    ap.add_argument("--fd-treated-layers", nargs="+", default=None, help="layers of the treated-stream FD")
    ap.add_argument("--fd-treated", nargs="+", default=None, help="scope tags (B7, P15, ...) or 'all'")
    ap.add_argument("--micro", type=int, default=512)
    ap.add_argument("--dit-steps", type=int, default=50)
    ap.add_argument("--dit-cfg-w", type=float, default=1.0)
    ap.add_argument("--dit-weights", choices=["ema", "raw"], default="ema")
    ap.add_argument("--dit-sampler", choices=["ode", "sde"], default="ode",
                    help="ode: Euler probability-flow ODE (default, all runs to 12-04); sde: the g* ancestral reverse SDE")
    ap.add_argument("--dit-seed", type=int, default=None,
                    help="seed of the DiT noise only (default: --seed); positions / controls keep --seed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    eng, meta = build_engine(a, device)
    names = expand(a.conditions, eng.L)
    if "teacher_bf16" in names and eng.teacher_bf16 is None:
        names.remove("teacher_bf16")
    conds = [parse_cond(n, eng.L) for n in names]
    a.out.mkdir(parents=True, exist_ok=True)
    cal_path = a.out / "calib.pt"
    if cal_path.exists():
        eng.calib = {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in torch.load(cal_path).items()}
    else:
        cs = load_set(a.sets_dir / "calib")
        n = min(a.calib_seqs, cs["tokens"].shape[0])
        T = int(cs["lengths"][:n].max())
        eng.calib = calibrate(eng, cs["tokens"][:n, :T], cs["lengths"][:n], p_min=int(cs["manifest"]["sub_min"]))
        # concurrent jobs (one per set) compute the same statistics: write atomically, never a torn file
        tmp = cal_path.with_name(f"calib.{os.getpid()}.tmp")
        torch.save({k: (v.cpu() if isinstance(v, Tensor) else v) for k, v in eng.calib.items()}, tmp)
        os.replace(tmp, cal_path)
    print(f"[fidelity] {len(conds)} conditions; calib n={eng.calib['n_positions']}", flush=True)
    for name in a.sets:
        sd = load_set(a.sets_dir / name)
        out = run_set(eng, sd, conds, a.out / name, batch_size=a.batch_size, max_seqs=a.max_seqs, meta=meta,
                      sub_min=a.sub_min)
        from specdec_af.analysis.fidelity_report import report
        print(report(out).read_text()[:4000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
