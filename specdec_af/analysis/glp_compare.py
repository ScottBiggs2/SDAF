"""E6: SAE-style supporting measures on the layer-7 residual stream, matched to GLP (arXiv 2602.06964).

GLP (a diffusion prior on Llama-3.2-1B layer-7 residual activations, FineWeb) is judged by a Frechet
distance on the layer-7 residual and by the delta LM loss when its reconstruction / sample is spliced
into the network, against an SAE. Our trace VAE and DiT never see "the residual" as such; they decode
whole block traces, from which the layer-L residual follows exactly (plan sec. 2):

    resid after block L = boundary_in(0) + sum_{j <= L} (attn_proj_out_j + mlp_proj_out_j)

(L = 7 by default: the output of ``model.model.layers[7]``.) Given a frozen LM, a VAE checkpoint (and
optionally a DiT sampler callable) and token windows, this module reports:

  (a) reconstruction of the layer-L residual from the VAE-decoded trace: FVU / explained variance (against the
      dataset mean, the SAE convention), cosine, normalized MSE (sum ||x - x^||^2 / sum ||x||^2; plus the mean of
      the per-row ratio); and the same per (block, slot) of the whole trace.
  (b) delta LM loss (nats) from splicing the reconstructed layer-L residual at ALL positions of whole sequences
      (the SAE protocol: layers L+1.. run from the spliced residual): CE clean, CE spliced, delta vs clean,
      zero-ablation and mean-ablation, and the % of the gap recovered, (CE_abl - CE_x) / (CE_abl - CE_clean).
      Reported over all positions and over positions >= ``late_from`` (the VAE only saw positions >= p_min),
      with a "BOS kept clean" variant (the BOS residual is a massive-activation outlier). Next to it, the
      existing per-position substitution (:mod:`specdec_af.analysis.substitution`) on the same windows.
  (c) Frechet distance on the 2,048-d layer-L residual, each dimension standardized by the dataset mean / std
      (GLP: "activations standardized to zero mean, unit variance using pre-computed statistics"), n = 50k samples
      by default: VAE reconstruction, DiT samples (unconditional = all-[MASK] window, and conditioned on a prefix),
      and a real-vs-real lower bound (two disjoint real sets). fp64 eigendecomposition for ``tr sqrt(S1 S2)``.
  (d) latent descriptors from mu / logvar: active units, effective rank (participation ratio) and the fraction of
      latent dims sitting at the free-bits floor (or collapsed).

GLP reference constants, Llama-3.2-1B layer 7, FD on standardized 2048-d activations (from the GLP paper; quoted, not
re-measured)::

    FD lower bound (real vs real)    0.22
    SAE reconstruction               1.99
    GLP 3 / 6 / 12 / 24 layers       0.68 / 0.61 / 0.55 / 0.53

Do not read our FD against these without the caveats written to ``glp_compare.json`` (``caveats``): the
normalisation matches what GLP states, but the token distribution, position sampling (we exclude positions < p_min and
sample a few per sequence), the source and size of the standardization statistics, and the sample count are ours,
so only the order of magnitude and the ordering of methods are meaningful until those are matched.

Usage::

    SPECDEC_FAMILY=llama32_1b python -m specdec_af.analysis.glp_compare \\
      --vae-checkpoint .../train/L1B-vae/checkpoints/final.pt --ldm-checkpoint .../ldm/L1B-dit-B/checkpoints/final.pt \\
      --tokens-path .../tokens/owt.npy --seq-len 256 --out .../glp_compare/L1B-dit-B --wandb-project specdec-af

Outputs: ``glp_compare.json``, ``summary.txt``, ``resid_stats.pt`` (the standardization statistics; re-used when present).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from specdec_af.utils.precision import readout
from specdec_af.analysis.substitution import (
    SubstitutionHooks,
    _blocks,
    _d_model,
    _inner,
    _json_safe,
    open_loop,
    per_item_metrics,
)
from specdec_af.evaluate import AU_THRESHOLD, decode_traces, encode_traces, load_frozen_lm, to_raw
from specdec_af.ldm.metrics import frechet_from_stats, residual_stream
from specdec_af.models.chunk_index import D_CHUNK, SLOT_NAMES, SLOT_OFFSETS, pack_chunks
from specdec_af.models.chunk_norm import ChunkNorm, build_mask
from specdec_af.models.family import SPEC
from specdec_af.models.hooks import register_hooks

GLP_REFERENCE = {"arxiv": "2602.06964", "model": "Llama-3.2-1B", "layer": 7, "dim": 2048,
                 "fd_lower_bound": 0.22, "fd_sae": 1.99, "fd_glp": {"3": 0.68, "6": 0.61, "12": 0.55, "24": 0.53}}
CAVEATS = (
    "FD uses per-dim standardization by dataset mean/std as GLP states; our statistics come from our own real "
    "positions (resid_stats.pt), not GLP's pre-computed FineWeb statistics.",
    "Our positions are a few per sequence, sampled in [p_min, T-1] (BOS and early positions excluded) from our corpus; "
    "GLP's token set and position handling are not matched.",
    "Sample counts matter: FD is biased upward at small N (d = 2048); the real-vs-real lower bound is measured at the same N.",
    "ΔLM-loss splicing here replaces the residual after block L at every position with a VAE reconstruction made "
    "position by position from the decoded trace (no cross-position information); the SAE protocol it mirrors "
    "reconstructs the same activation, but GLP's sequence set (2,048 OWT sequences) is approximated by ours.",
    "The VAE was trained on positions >= p_min only: 'all positions' includes out-of-distribution early positions; "
    "'late' (>= late_from) is the in-distribution number.",
)


@dataclass
class GLPConfig:
    layer: int = 7                 # residual after block `layer` (0-based): output of layers[layer]
    n_fd: int = 50_000             # samples per Frechet set (real reference, real lower-bound split, recon source)
    positions_per_seq: int = 16
    p_min: int = 32                # sampled positions are in [p_min, T-1]
    batch: int = 8                 # sequences per forward in the position pass
    splice_seqs: int = 2048        # sequences for the all-position splice (GLP: 2,048 OWT sequences)
    splice_batch: int = 2
    late_from: int = 32            # second ΔCE summary over positions >= late_from
    n_per_position: int = 256      # items for the per-position substitution comparison (0 = skip)
    n_latent: int = 10_000         # positions encoded for the latent descriptors
    fd_batch: int = 256            # DiT samples per call
    micro_batch: int = 512         # VAE forward chunk
    free_bits: float = 0.0         # the VAE's free-bits floor (per-dim KL, nats) for the floor-dim fraction
    seed: int = 0
    keep_bos_variant: bool = True
    identity_check: bool = True
    compute_latent: bool = True    # (d); off only for huge d_latent stubs in tests (covariance is d x d)


DitFn = Callable[[str, Tensor, Tensor, int], Tensor]
"""``dit_fn(kind, tokens [B, T], pos [B], batch_index) -> raw decoded chunks [B, nb, D_CHUNK]`` with ``nb >= layer + 1``
(blocks 0..layer suffice for the layer residual); ``kind`` is ``"conditioned"`` (suffix m = W-1 prompt ``tokens[:pos+1]``)
or ``"unconditional"`` (all-[MASK] window; ``tokens`` / ``pos`` only carry the batch shape)."""


# ----------------------------------------------------------------------
# Frechet distance on standardized features
# ----------------------------------------------------------------------

def feature_stats(x: Tensor) -> tuple[Tensor, Tensor]:
    """fp64 mean and (unbiased) covariance of ``x [N, d]``."""
    x = x.double()
    mu = x.mean(0)
    xc = x - mu
    return mu, xc.T @ xc / max(x.shape[0] - 1, 1)


def frechet(x: Tensor, y: Tensor) -> float:
    """FD between Gaussian fits of ``x`` and ``y`` (``[N, d]``): ``|mu1-mu2|² + tr S1 + tr S2 - 2 tr sqrt(S1 S2)`` with the
    trace term from the eigenvalues of ``sqrt(S1) S2 sqrt(S1)`` (symmetric PSD, fp64 ``eigh``, negative round-off
    clamped to 0) — no ``scipy.linalg.sqrtm`` complex-part artifacts."""
    return frechet_from_stats(*feature_stats(x), *feature_stats(y))


def standardize(x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    return (x.double() - mean.double()) / std.double().clamp_min(1e-8)


# ----------------------------------------------------------------------
# Reconstruction statistics (SAE conventions)
# ----------------------------------------------------------------------

class ReconStats:
    """Streaming fp64 FVU / explained variance / cosine / NMSE of ``x_hat`` vs ``x`` (rows ``[B, d]``)."""

    def __init__(self, d: int) -> None:
        self.n = 0
        self.sx = torch.zeros(d, dtype=torch.float64)
        self.sxx = 0.0
        self.sse = 0.0
        self.cos = 0.0
        self.nmse_row = 0.0

    def add(self, x: Tensor, xh: Tensor) -> None:
        x, xh = x.double().cpu(), xh.double().cpu()
        err = (x - xh).pow(2).sum(-1)
        xx = x.pow(2).sum(-1)
        self.n += x.shape[0]
        self.sx += x.sum(0)
        self.sxx += float(xx.sum())
        self.sse += float(err.sum())
        self.cos += float(F.cosine_similarity(x, xh, dim=-1).sum())
        self.nmse_row += float((err / xx.clamp_min(1e-30)).sum())

    def result(self) -> dict:
        n = max(self.n, 1)
        var = self.sxx - float(self.sx.pow(2).sum()) / n  # total variance about the dataset mean (sum over dims)
        fvu = self.sse / var if var > 0 else float("nan")
        return {"n": self.n, "fvu": fvu, "explained_variance": 1.0 - fvu, "cosine": self.cos / n,
                "nmse": self.sse / self.sxx if self.sxx > 0 else float("nan"), "nmse_mean_row": self.nmse_row / n}


class TraceReconStats:
    """The same per (block, slot) over whole traces ``[B, J, D]`` (padded boundary slots -> NaN)."""

    def __init__(self, n_layers: int) -> None:
        self.J, self.S = n_layers, len(SLOT_NAMES)
        self.mask = build_mask(n_layers)
        self.n = 0
        self.sx = torch.zeros(n_layers, D_CHUNK, dtype=torch.float64)
        self.sxx = torch.zeros(n_layers, self.S, dtype=torch.float64)
        self.sse = torch.zeros(n_layers, self.S, dtype=torch.float64)
        self.cos = torch.zeros(n_layers, self.S, dtype=torch.float64)

    def add(self, x: Tensor, xh: Tensor) -> None:
        x, xh = x.double().cpu(), xh.double().cpu()
        self.n += x.shape[0]
        self.sx += x.sum(0)
        for k, name in enumerate(SLOT_NAMES):
            a, b = SLOT_OFFSETS[name]
            xs, hs = x[..., a:b], xh[..., a:b]
            self.sxx[:, k] += xs.pow(2).sum((0, 2))
            self.sse[:, k] += (xs - hs).pow(2).sum((0, 2))
            self.cos[:, k] += F.cosine_similarity(xs, hs, dim=-1).sum(0)

    def result(self) -> dict:
        n = max(self.n, 1)
        fvu = torch.full((self.J, self.S), float("nan"), dtype=torch.float64)
        nmse, cos = fvu.clone(), fvu.clone()
        for k, name in enumerate(SLOT_NAMES):
            a, b = SLOT_OFFSETS[name]
            live = self.mask[:, a]
            var = self.sxx[:, k] - self.sx[:, a:b].pow(2).sum(-1) / n
            fvu[live, k] = (self.sse[:, k] / var.clamp_min(1e-30))[live]
            nmse[live, k] = (self.sse[:, k] / self.sxx[:, k].clamp_min(1e-30))[live]
            cos[live, k] = (self.cos[:, k] / n)[live]
        f = lambda t: [[None if math.isnan(v) else v for v in row] for row in t.tolist()]  # noqa: E731
        live_any = self.mask.any(-1)
        blk = lambda t: [None if not live_any[j] else float(np.nanmean(t[j].numpy())) for j in range(self.J)]  # noqa: E731
        return {"slots": list(SLOT_NAMES), "n": self.n, "fvu": f(fvu), "nmse": f(nmse), "cosine": f(cos),
                "fvu_block_mean": blk(fvu), "nmse_block_mean": blk(nmse), "cosine_block_mean": blk(cos)}


# ----------------------------------------------------------------------
# Model taps
# ----------------------------------------------------------------------

class _Stop(Exception):
    pass


def _hs(out) -> Tensor:
    return out[0] if isinstance(out, tuple) else out


@contextmanager
def layer_tap(model, layer: int, *, capture: dict | None = None, replace: Callable[[Tensor], Tensor] | None = None,
              stop: bool = False):
    """Forward hook on ``blocks[layer]``: store its output hidden state (``capture["r"]``), optionally replace it
    (``replace(hs) -> new``; tuple or tensor outputs both handled) or abort the forward right after it (``stop``)."""
    def hook(_m, _i, out):
        hs = _hs(out)
        if capture is not None:
            capture["r"] = hs.detach()
        if replace is not None:
            new = replace(hs)
            return (new, *out[1:]) if isinstance(out, tuple) else new
        if stop:
            raise _Stop

    h = _blocks(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def run_inner(model, ids: Tensor) -> Tensor | None:
    """Final hidden state ``[B, T, d]`` (None if a ``stop`` tap aborted the forward)."""
    try:
        return _inner(model)(input_ids=ids, use_cache=False).last_hidden_state
    except _Stop:
        return None


@torch.no_grad()
def chunked_ce(model, hidden: Tensor, ids: Tensor, *, rows: int = 1024) -> Tensor:
    """Per-token CE ``[B, T-1]`` of next-token prediction from final hidden states, lm_head applied ``rows`` at a time
    (a ``[B, T, 128k]`` logits tensor would be GBs)."""
    B, T, d = hidden.shape
    h = hidden[:, :-1].reshape(-1, d)
    y = ids[:, 1:].reshape(-1)
    out = [F.cross_entropy(readout(model.lm_head, h[s:s + rows]), y[s:s + rows], reduction="none")
           for s in range(0, h.shape[0], rows)]
    return torch.cat(out).view(B, T - 1)


# ----------------------------------------------------------------------
# Traces: hooks -> chunks -> VAE round trip -> layer residual
# ----------------------------------------------------------------------

def block_chunk(buffer: dict[str, Tensor], b: int, n_layers: int) -> Tensor:
    """The chunk of block ``b`` for every row of ``buffer`` (hooks of shape ``[N, k, D_h]`` -> ``[N * k, D_CHUNK]``);
    same layout as :func:`specdec_af.models.chunk_index.pack_chunks` (boundary slots zero-padded)."""
    ref = buffer[f"{SPEC.hook_names[0]}_l{b}"]
    c = torch.zeros(ref.shape[0], ref.shape[1], D_CHUNK, device=ref.device, dtype=torch.float32)
    for slot in SLOT_NAMES:
        s, e = SLOT_OFFSETS[slot]
        if slot == "boundary_in":
            if b == 0:
                c[..., s:e] = buffer["embed_out"]
        elif slot == "boundary_out":
            if b == n_layers - 1 and "ln_f_out" in buffer:
                c[..., s:e] = buffer["ln_f_out"]
        else:
            srcs = SPEC.sources(slot)
            c[..., s:e] = (buffer[f"{srcs[0]}_l{b}"] if len(srcs) == 1
                           else torch.cat([buffer[f"{h}_l{b}"] for h in srcs], -1))
    return c.reshape(-1, D_CHUNK)


def roundtrip_block(vae, chunk_norm: ChunkNorm, space: str, chunk: Tensor, b: int, *, micro: int = 512) -> Tensor:
    """Raw chunks ``[M, D]`` of block ``b`` -> VAE reconstruction (mu, no sampling) in raw space."""
    outs = []
    for s in range(0, chunk.shape[0], micro):
        x = chunk[s:s + micro]
        bid = torch.full((x.shape[0],), b, dtype=torch.long, device=x.device)
        mu, _ = vae.encode(chunk_norm.forward_per_item(x, bid))
        rec = vae.decode(mu, bid)
        outs.append(chunk_norm.invert_per_item(rec, bid) if space == "option_4" else rec)
    return torch.cat(outs)


def resid_from_chunks(chunks: Tensor, layer: int) -> Tensor:
    """Residual after block ``layer`` from raw traces ``[N, >= layer + 1, D_CHUNK]``: ``[N, d_model]``."""
    return residual_stream(chunks[:, :layer + 1].float())[:, layer]


def sample_positions_for(n_seq: int, T: int, P: int, p_min: int, seed: int) -> np.ndarray:
    """``[n_seq, P]`` sorted distinct positions in ``[p_min, T-1]`` per sequence (deterministic in ``seed``)."""
    P = min(P, T - p_min)
    return np.stack([np.sort(np.random.default_rng([seed, i, 6]).choice(np.arange(p_min, T), size=P, replace=False))
                     for i in range(n_seq)])


# ----------------------------------------------------------------------
# (d) latent descriptors
# ----------------------------------------------------------------------

def participation_ratio(eig: Tensor) -> float:
    """``(sum lambda)² / sum lambda²`` of non-negative eigenvalues (the effective rank)."""
    eig = eig.double().clamp_min(0)
    s2 = float(eig.pow(2).sum())
    return float(eig.sum().pow(2) / s2) if s2 > 0 else 0.0


def latent_descriptors(mu: Tensor, logvar: Tensor, *, free_bits: float = 0.0, floor_tol: float = 1e-4,
                       dead_kl: float = 1e-3) -> dict:
    """From the posterior export ``mu, logvar [N, J, d]``:

      - ``active_units`` (per block, total, fraction): ``Var_x E[z|x] > 0.01`` (Burda et al. 2016);
      - ``effective_rank``: participation ratio of the covariance eigenvalues of mu, per block and for the joint
        ``J*d`` vector (and of the aggregate posterior covariance, mu-cov + mean posterior variance, per block);
      - ``floor_dim_fraction``: fraction of the ``J*d`` dims whose batch-mean KL is within ``floor_tol`` of the
        free-bits floor (``free_bits > 0``), else the fraction below ``dead_kl`` nats (collapsed dims).
    """
    mu, logvar = mu.double().cpu(), logvar.double().cpu()
    N, J, d = mu.shape
    kl_dim = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean(0)  # [J, d]
    var_mu = mu.var(0, unbiased=True) if N > 1 else torch.zeros(J, d, dtype=torch.float64)
    au = (var_mu > AU_THRESHOLD).sum(-1)
    pr_mu, pr_agg = [], []
    for b in range(J):
        c = torch.cov(mu[:, b].T) if N > 1 else torch.zeros(d, d, dtype=torch.float64)
        pr_mu.append(participation_ratio(torch.linalg.eigvalsh(c)))
        pr_agg.append(participation_ratio(torch.linalg.eigvalsh(c + torch.diag(logvar[:, b].exp().mean(0)))))
    flat = mu.reshape(N, J * d)
    sv = torch.linalg.svdvals(flat - flat.mean(0)) if N > 1 else torch.zeros(1, dtype=torch.float64)
    at_floor = (kl_dim <= free_bits + floor_tol) if free_bits > 0 else (kl_dim <= dead_kl)
    return {"n_positions": N, "n_blocks": J, "d_latent": d, "active_units_block": au.tolist(),
            "active_units_total": int(au.sum()), "active_units_fraction": float(au.sum() / (J * d)),
            "au_threshold": AU_THRESHOLD, "effective_rank_block": pr_mu, "effective_rank_agg_block": pr_agg,
            "effective_rank_joint": participation_ratio(sv.pow(2) / max(N - 1, 1)),
            "floor_dim_fraction": float(at_floor.double().mean()), "floor_dims": int(at_floor.sum()),
            "floor_definition": (f"batch-mean KL <= free_bits({free_bits}) + {floor_tol}" if free_bits > 0
                                 else f"batch-mean KL <= {dead_kl} nats (no free-bits floor given: collapsed dims)"),
            "kl_block": kl_dim.sum(-1).tolist()}


# ----------------------------------------------------------------------
# Passes
# ----------------------------------------------------------------------

@torch.no_grad()
def _position_pass(model, vae, cn, space, seqs: Tensor, pos: np.ndarray, n_take: int, *, cfg: GLPConfig, device,
                   recon: bool, trace_stats: TraceReconStats | None = None, resid_stats: ReconStats | None = None,
                   latents: dict | None = None, check: dict | None = None) -> dict[str, Tensor]:
    """Real layer residuals (and VAE reconstructions when ``recon``) at the first ``n_take`` positions of ``seqs`` (rows =
    sequence-major positions). Returns ``real [n, d]``, optionally ``vae [n, d]``, and ``seq_idx`` / ``pos`` per row."""
    nl = len(_blocks(model))
    gather: dict = {"positions": None}
    handles, buf = register_hooks(model, gather=gather)
    real, vae_r, sidx, pp = [], [], [], []
    taken = 0
    try:
        for s in range(0, seqs.shape[0], cfg.batch):
            if taken >= n_take:
                break
            ids = seqs[s:s + cfg.batch].to(device)
            p = torch.as_tensor(pos[s:s + cfg.batch], dtype=torch.long, device=device)
            cap: dict = {}
            gather["positions"] = p
            with layer_tap(model, cfg.layer, capture=cap):
                run_inner(model, ids)
            gather["positions"] = None
            chunks = pack_chunks(dict(buf), n_layers=nl).reshape(-1, nl, D_CHUNK)  # [B*P, J, D]
            r_true = resid_from_chunks(chunks, cfg.layer)
            if check is not None:  # chunk-derived residual == the layer's actual output
                tap = torch.gather(cap["r"], 1, p.unsqueeze(-1).expand(-1, -1, cap["r"].shape[-1])).reshape(-1, r_true.shape[-1])
                rel = ((r_true - tap.float()).norm(dim=-1) / tap.float().norm(dim=-1).clamp_min(1e-12)).max().item()
                check["max_rel"] = max(check.get("max_rel", 0.0), rel)
            keep = min(chunks.shape[0], n_take - taken)
            real.append(r_true[:keep].cpu())
            sidx.append((torch.arange(ids.shape[0]).repeat_interleave(p.shape[1]) + s)[:keep])
            pp.append(p.reshape(-1)[:keep].cpu())
            if recon:
                chunks = chunks[:keep]
                if latents is not None and cfg.compute_latent and latents["n"] < cfg.n_latent:
                    mu, lv = encode_traces(vae, cn, chunks, micro_batch_size=cfg.micro_batch)
                    latents["mu"].append(mu.cpu())
                    latents["logvar"].append(lv.cpu())
                    latents["n"] += mu.shape[0]
                    out = decode_traces(vae, mu, micro_batch_size=cfg.micro_batch)
                else:
                    mu, _ = encode_traces(vae, cn, chunks, micro_batch_size=cfg.micro_batch)
                    out = decode_traces(vae, mu, micro_batch_size=cfg.micro_batch)
                rec = to_raw(out, cn, space)
                rv = resid_from_chunks(rec, cfg.layer)
                vae_r.append(rv.cpu())
                if trace_stats is not None:
                    trace_stats.add(chunks, rec)
                if resid_stats is not None:
                    resid_stats.add(r_true[:keep], rv)
            taken += keep
    finally:
        for h in handles:
            h.remove()
    out = {"real": torch.cat(real), "seq_idx": torch.cat(sidx), "pos": torch.cat(pp)}
    if recon:
        out["vae"] = torch.cat(vae_r)
    return out


@torch.no_grad()
def _splice_pass(model, vae, cn, space, seqs: Tensor, *, cfg: GLPConfig, device, mean: Tensor | None, d: int) -> dict:
    """Whole-sequence splice at every position. ``mean=None`` -> only accumulate the residual mean (pass 1)."""
    nl = len(_blocks(model))
    layer = cfg.layer
    if mean is None:
        s1, n = torch.zeros(d, dtype=torch.float64), 0
        for s in range(0, seqs.shape[0], cfg.splice_batch):
            ids = seqs[s:s + cfg.splice_batch].to(device)
            cap: dict = {}
            with layer_tap(model, layer, capture=cap, stop=True):
                run_inner(model, ids)
            r = cap["r"].reshape(-1, d).double().cpu()
            s1 += r.sum(0)
            n += r.shape[0]
        return {"mean": (s1 / n).float(), "n_tokens": n}

    T = seqs.shape[1]
    names = ["clean", "vae", "zero", "mean"] + (["vae_keepbos"] if cfg.keep_bos_variant else [])
    if cfg.identity_check:
        names.append("identity")
    ce = {k: [] for k in names}
    st_all, st_late = ReconStats(d), ReconStats(d)
    for s in range(0, seqs.shape[0], cfg.splice_batch):
        ids = seqs[s:s + cfg.splice_batch].to(device)
        B = ids.shape[0]
        cap: dict = {}
        handles, buf = register_hooks(model)  # only around the early-exit forward (full-sequence hooks are large)
        try:
            with layer_tap(model, layer, capture=cap, stop=True):  # blocks <= layer only
                run_inner(model, ids)
        finally:
            for h in handles:
                h.remove()
        r_true = cap["r"].float()                                    # [B, T, d]
        # r^ = decoded boundary_in(0) + sum_{b <= layer} (attn^_b + mlp^_b), block by block (low memory)
        r_hat = torch.zeros_like(r_true).reshape(B * T, d)
        for b in range(layer + 1):
            rec = roundtrip_block(vae, cn, space, block_chunk(buf, b, nl), b, micro=cfg.micro_batch)
            (sa, ea), (sm, em) = SLOT_OFFSETS["attn_proj_out"], SLOT_OFFSETS["mlp_proj_out"]
            r_hat += rec[:, sa:ea] + rec[:, sm:em]
            if b == 0:
                r_hat += rec[:, SLOT_OFFSETS["boundary_in"][0]:SLOT_OFFSETS["boundary_in"][1]]
        buf.clear()
        r_hat = r_hat.view(B, T, d)
        rr, hh = r_true.reshape(-1, d), r_hat.reshape(-1, d)
        st_all.add(rr, hh)
        late = r_true[:, cfg.late_from:].reshape(-1, d)
        if late.shape[0]:
            st_late.add(late, r_hat[:, cfg.late_from:].reshape(-1, d))

        def run(new_fn):
            with layer_tap(model, layer, replace=new_fn):
                return chunked_ce(model, run_inner(model, ids), ids).cpu()

        ce["clean"].append(chunked_ce(model, run_inner(model, ids), ids).cpu())
        ce["vae"].append(run(lambda hs: r_hat.to(hs.dtype)))
        ce["zero"].append(run(lambda hs: torch.zeros_like(hs)))
        ce["mean"].append(run(lambda hs: mean.to(device=hs.device, dtype=hs.dtype).expand_as(hs).contiguous()))
        if cfg.keep_bos_variant:
            def keep_bos(hs):
                new = r_hat.to(hs.dtype).clone()
                new[:, 0] = hs[:, 0]
                return new
            ce["vae_keepbos"].append(run(keep_bos))
        if cfg.identity_check:
            ce["identity"].append(run(lambda hs: hs.clone()))
    ce = {k: torch.cat(v) for k, v in ce.items()}  # [N_seq, T-1]
    out: dict = {"n_seqs": int(seqs.shape[0]), "n_tokens": int(ce["clean"].numel()), "layer": layer,
                 "late_from": cfg.late_from, "recon_all_positions": st_all.result(), "recon_late": st_late.result()}
    for tag, sl in (("all", slice(None)), ("late", slice(max(cfg.late_from, 0), None))):
        # CE of token t+1 predicted at position t: column t of the [N, T-1] tensor
        m = {k: float(v[:, sl].double().mean()) for k, v in ce.items()}
        r = {"ce": m, "dce": {k: m[k] - m["clean"] for k in m if k != "clean"}}
        for ref in ("mean", "zero"):
            gap = m[ref] - m["clean"]
            r[f"pct_recovered_vs_{ref}"] = {k: (100.0 * (m[ref] - m[k]) / gap if gap > 1e-9 else float("nan"))
                                            for k in m if k not in ("clean", ref)}
        out[tag] = r
    return out


@torch.no_grad()
def _per_position(model, vae, cn, space, seqs: Tensor, pos: Tensor, *, cfg: GLPConfig, device) -> dict:
    """The existing per-position substitution (one position per item, the block's output at p replaced) on the same
    windows: ``vae_<layer>`` (only the layer's block), ``stack_closed`` (VAE at every block), ``stack_open`` (decoded
    trace only)."""
    hooks = SubstitutionHooks(model, vae, cn, space, seed=cfg.seed)
    nl = hooks.n_layers
    accs: dict[str, dict[str, list]] = {c: {} for c in ("clean", f"vae_{cfg.layer}", "stack_closed", "stack_open")}
    try:
        for s in range(0, seqs.shape[0], cfg.batch):
            tok, p = seqs[s:s + cfg.batch].to(device), pos[s:s + cfg.batch].to(device)
            has_next = p + 1 < tok.shape[1]
            nxt = tok[torch.arange(len(p), device=device), (p + 1).clamp_max(tok.shape[1] - 1)]
            clean = {k: v.clone() for k, v in hooks.run(tok, p, mode="passthrough", active=set()).items()}
            for c in accs:
                if c == "stack_open":
                    out = open_loop(hooks, clean["chunks"])
                elif c == "clean":
                    out = clean
                else:
                    out = hooks.run(tok, p, mode="vae", active={cfg.layer} if c.startswith("vae_") else set(range(nl)))
                m = per_item_metrics(model, out, clean, nxt, has_next)
                for k in ("ce", "dce", "final_kl", "final_top1", "acceptance"):
                    accs[c].setdefault(k, []).append(m[k].cpu())
    finally:
        hooks.remove()
    res = {}
    for c, d in accs.items():
        cat = {k: torch.cat(v) for k, v in d.items()}
        res[c] = {k: float(torch.nanmean(v.double())) for k, v in cat.items()}
        res[c]["n_positions"] = int(cat["ce"].numel())
    return res


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

def make_dit_fn(ldm_checkpoint: Path, vae, chunk_norm: ChunkNorm, space: str, device, *, n_blocks: int, steps: int = 50,
                cfg_w: float = 1.0, weights: str = "ema", seed: int = 0) -> tuple[DitFn, dict]:
    """:data:`DitFn` over a trained LDM checkpoint (blocks ``0..n_blocks-1`` decoded). Returns ``(fn, describe)``."""
    from specdec_af.analysis.substitution import _TAG_DIT_COND, _TAG_DIT_NOISE, DiTSampler
    from specdec_af.ldm.data import batch_generator

    ds = DiTSampler(ldm_checkpoint, device=device, steps=steps, cfg_w=cfg_w, weights=weights, seed=seed)
    W = ds.sampler.cfg.W

    @torch.no_grad()
    def fn(kind: str, tokens: Tensor, pos: Tensor, bi: int) -> Tensor:
        B = tokens.shape[0]
        if kind == "conditioned":
            cond = ds.sampler.sample(tokens, pos, generator=batch_generator(seed, _TAG_DIT_COND, bi), regime="suffix", m=W - 1)
        elif kind == "unconditional":
            cond = ds.sampler.sample(tokens, pos, generator=batch_generator(seed, _TAG_DIT_COND + 100, bi), regime="null")
        else:
            raise ValueError(kind)
        from specdec_af.analysis.substitution import J as n_lat
        noise = torch.randn(B, n_lat, vae.d_latent, generator=batch_generator(seed, _TAG_DIT_NOISE, bi, 7)).to(device)
        z = ds.ldm.sample(cond, noise, steps=steps, cfg_w=cfg_w, dit=ds.dit)
        out = []
        for b in range(n_blocks):
            bid = torch.full((B,), b, dtype=torch.long, device=device)
            rec = vae.decode(z[:, b], bid)
            out.append(chunk_norm.invert_per_item(rec, bid) if space == "option_4" else rec)
        return torch.stack(out, 1)

    return fn, ds.describe()


def _dit_residuals(dit_fn: DitFn, kind: str, seqs: Tensor, sidx: Tensor, pos: Tensor, n: int, cfg: GLPConfig, device) -> Tensor:
    outs = []
    T = seqs.shape[1]
    for bi, s in enumerate(range(0, n, cfg.fd_batch)):
        e = min(s + cfg.fd_batch, n)
        if kind == "conditioned":
            tok, p = seqs[sidx[s:e]].to(device), pos[s:e].to(device)
        else:
            tok, p = torch.zeros(e - s, T, dtype=torch.long, device=device), torch.zeros(e - s, dtype=torch.long, device=device)
        outs.append(resid_from_chunks(dit_fn(kind, tok, p, bi), cfg.layer).cpu())
    return torch.cat(outs)


def run_glp_compare(model, vae, chunk_norm: ChunkNorm, space: str, seqs: Tensor, *, cfg: GLPConfig | None = None,
                    splice_seqs: Tensor | None = None, positions: np.ndarray | None = None, dit_fn: DitFn | None = None,
                    stats: dict | None = None, device=None, out_dir: Path | None = None, verbose: bool = True) -> dict:
    """All E6 measures. ``seqs [Ns, T]`` token windows for the position sets (3 disjoint sets of ``cfg.n_fd``
    positions: real reference R, real lower-bound split B, VAE-recon / DiT-conditioning source A; sequence-disjoint,
    so ``Ns * positions_per_seq >= 3 * n_fd`` for the full size — fewer sequences just lower ``n_fd``, recorded).
    ``splice_seqs`` whole sequences for the all-position splice (default: none -> splice skipped).
    ``stats`` = ``{"mean", "std"}`` standardization statistics (default: computed from the three real sets and saved
    to ``out_dir/resid_stats.pt``). ``dit_fn`` adds the DiT sets."""
    cfg = cfg or GLPConfig()
    device = device or next(model.parameters()).device
    d, nl, t0 = _d_model(model), len(_blocks(model)), time.time()
    vae.eval()
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    P = cfg.positions_per_seq
    if positions is None:
        positions = sample_positions_for(seqs.shape[0], seqs.shape[1], P, cfg.p_min, cfg.seed)
    P = positions.shape[1]
    per_set = min(cfg.n_fd, (seqs.shape[0] // 3) * P)
    if per_set < 2:
        raise ValueError("need at least 3 token windows for the 3 Frechet sets")
    seq_per_set = -(-per_set // P)
    sets = {k: slice(i * seq_per_set, (i + 1) * seq_per_set) for i, k in enumerate(("R", "B", "A"))}
    res: dict = {"format": "glp_compare_v1", "family": SPEC.name, "layer": cfg.layer, "d_model": d, "n_blocks": nl,
                 "config": asdict(cfg), "n_fd": per_set, "glp_reference": GLP_REFERENCE, "caveats": list(CAVEATS)}

    # --- real sets + the VAE round trip on A (a: reconstruction, d: latents) -------------------------------------
    tstats, rstats = TraceReconStats(nl), ReconStats(d)
    lat = {"mu": [], "logvar": [], "n": 0}
    chk: dict = {}
    real = {}
    for k in ("R", "B"):
        real[k] = _position_pass(model, vae, chunk_norm, space, seqs[sets[k]], positions[sets[k]], per_set, cfg=cfg,
                                 device=device, recon=False, check=chk)
        log(f"  set {k}: {real[k]['real'].shape[0]} real positions  [{time.time() - t0:.0f}s]")
    A = _position_pass(model, vae, chunk_norm, space, seqs[sets["A"]], positions[sets["A"]], per_set, cfg=cfg, device=device,
                       recon=True, trace_stats=tstats, resid_stats=rstats, latents=lat, check=chk)
    log(f"  set A + VAE round trip  [{time.time() - t0:.0f}s]")
    res["resid_identity_max_rel_err"] = chk.get("max_rel")
    res["recon"] = {"resid": rstats.result(), "trace": tstats.result()}
    if lat["mu"]:
        res["latent"] = latent_descriptors(torch.cat(lat["mu"]), torch.cat(lat["logvar"]), free_bits=cfg.free_bits)

    # --- (c) Frechet distance --------------------------------------------------------------------------------
    if stats is None:
        allreal = torch.cat([real["R"]["real"], real["B"]["real"], A["real"]]).double()
        stats = {"mean": allreal.mean(0).float(), "std": allreal.std(0).float(), "n": int(allreal.shape[0])}
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            torch.save(stats, Path(out_dir) / "resid_stats.pt")
    z = lambda x: standardize(x, stats["mean"], stats["std"])  # noqa: E731
    ref = z(real["R"]["real"])
    sets_fd = {"real_vs_real": z(real["B"]["real"]), "vae_recon": z(A["vae"])}
    if dit_fn is not None:
        sidx, pos_t = A["seq_idx"], A["pos"]
        sets_fd["dit_unconditional"] = z(_dit_residuals(dit_fn, "unconditional", seqs[sets["A"]], sidx, pos_t, per_set, cfg, device))
        sets_fd["dit_conditioned"] = z(_dit_residuals(dit_fn, "conditioned", seqs[sets["A"]], sidx, pos_t, per_set, cfg, device))
        log(f"  DiT samples  [{time.time() - t0:.0f}s]")
    res["fd"] = {"dim": d, "n": per_set, "standardization": {"mean_std_source": "own real positions" if "n" in stats else "provided",
                                                              "n_stat_rows": stats.get("n")},
                 **{k: frechet(v, ref) for k, v in sets_fd.items()},
                 "vae_recon_vs_own_real": frechet(z(A["vae"]), z(A["real"]))}
    log(f"  FD  {res['fd']}")

    # --- (b) ΔLM loss, all positions -------------------------------------------------------------------------
    if splice_seqs is not None and splice_seqs.shape[0] > 0:
        pre = _splice_pass(model, vae, chunk_norm, space, splice_seqs, cfg=cfg, device=device, mean=None, d=d)
        res["splice"] = _splice_pass(model, vae, chunk_norm, space, splice_seqs, cfg=cfg, device=device, mean=pre["mean"], d=d)
        res["splice"]["mean_ablation_source"] = f"mean of the layer residual over all {pre['n_tokens']} positions of the splice sequences"
        log(f"  splice  {res['splice']['all']['dce']}  [{time.time() - t0:.0f}s]")
    if cfg.n_per_position > 0:
        n = min(cfg.n_per_position, seqs.shape[0] * P)
        rows = torch.arange(n)
        res["per_position"] = _per_position(model, vae, chunk_norm, space, seqs[rows // P], torch.from_numpy(positions.reshape(-1)[:n]),
                                            cfg=cfg, device=device)
    res["wall_seconds"] = time.time() - t0
    if out_dir is not None:
        write_outputs(res, Path(out_dir))
    return res


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------

def write_summary(res: dict, out_dir: Path) -> Path:
    r = res["recon"]["resid"]
    L = [f"E6 GLP-style comparison — family {res['family']}, layer-{res['layer']} residual (d={res['d_model']}), "
         f"n per FD set = {res['n_fd']}", "",
         "(a) layer residual reconstruction from the decoded VAE trace (set A, positions >= p_min):",
         f"   FVU {r['fvu']:.4g}   explained variance {r['explained_variance']:.4f}   cosine {r['cosine']:.4f}   "
         f"NMSE {r['nmse']:.4g}  (mean per-row {r['nmse_mean_row']:.4g})",
         f"   chunk-derived residual vs the layer's output: max rel err {res.get('resid_identity_max_rel_err')}"]
    tr = res["recon"]["trace"]
    L.append("   per block FVU (mean over slots): " + " ".join("-" if v is None else f"{v:.3g}" for v in tr["fvu_block_mean"]))
    if "splice" in res:
        s = res["splice"]
        L += ["", f"(b) ΔLM loss, layer-{res['layer']} residual spliced at ALL positions of {s['n_seqs']} sequences ({s['n_tokens']} tokens):"]
        for tag, name in (("all", "all positions"), ("late", f"positions >= {s['late_from']}")):
            t = s[tag]
            L.append(f"   [{name}]  CE clean {t['ce']['clean']:.4f} | " + "  ".join(
                f"{k}: ΔCE {v:+.4f}" for k, v in t["dce"].items()))
            L.append("      % gap recovered vs mean-abl: " + "  ".join(f"{k} {v:.1f}" for k, v in t["pct_recovered_vs_mean"].items())
                     + " | vs zero-abl: " + "  ".join(f"{k} {v:.1f}" for k, v in t["pct_recovered_vs_zero"].items()))
        L.append(f"   residual recon at all positions: FVU {s['recon_all_positions']['fvu']:.4g}; late: {s['recon_late']['fvu']:.4g}")
    if "per_position" in res:
        L += ["", "    existing per-position substitution (same windows):"] + [
            f"   {c:<14} ΔCE {m['dce']:+.4f}  final KL {m['final_kl']:.4g}  top1 {m['final_top1']:.4f}  (n={m['n_positions']})"
            for c, m in res["per_position"].items()]
    f = res["fd"]
    ref = GLP_REFERENCE
    L += ["", f"(c) Frechet distance, standardized layer residual (GLP refs: real-vs-real {ref['fd_lower_bound']}, SAE {ref['fd_sae']}, "
              f"GLP {ref['fd_glp']}):"] + [f"   {k:<22} {f[k]:.4f}" for k in f if k not in ("dim", "n", "standardization")]
    ld = res.get("latent")
    L += [] if ld is None else ["", f"(d) latent descriptors ({ld['n_positions']} positions, {ld['n_blocks']} blocks x {ld['d_latent']}): active units "
              f"{ld['active_units_total']} ({100 * ld['active_units_fraction']:.1f}%), effective rank joint {ld['effective_rank_joint']:.1f}, "
              f"floor dims {ld['floor_dims']} ({100 * ld['floor_dim_fraction']:.1f}%; {ld['floor_definition']})",
          ]
    L += ["", "Caveats:"] + [f" - {c}" for c in res["caveats"]]
    p = out_dir / "summary.txt"
    p.write_text("\n".join(L) + "\n")
    return p


def write_outputs(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "glp_compare.json").write_text(json.dumps(_json_safe(res), indent=2))
    write_summary(res, out_dir)


def log_glp_wandb(res: dict, out_dir: Path, project: str | None, name: str | None = None) -> str | None:
    from specdec_af.analysis.eval_results import log_eval_wandb
    scal = {"fd": {k: v for k, v in res["fd"].items() if isinstance(v, float)},
            "recon": {k: v for k, v in res["recon"]["resid"].items() if isinstance(v, (int, float))},
            "latent": {k: v for k, v in res.get("latent", {}).items() if isinstance(v, (int, float))}}
    if "splice" in res:
        for tag in ("all", "late"):
            scal[f"splice_{tag}"] = {"dce": res["splice"][tag]["dce"], "pct_vs_mean": res["splice"][tag]["pct_recovered_vs_mean"]}
    return log_eval_wandb(project, f"glp_compare/{name or Path(out_dir).name}", scal, out_dir=out_dir, job_type="glp_compare",
                          config={"family": res["family"], "layer": res["layer"], "n_fd": res["n_fd"], **res["config"]})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--vae-checkpoint", type=Path, default=None, help="default: the LDM's VAE")
    ap.add_argument("--ldm-checkpoint", type=Path, default=None, help="adds the DiT sets (unconditional / conditioned)")
    ap.add_argument("--tokens-path", type=Path, required=True, help="packed tokens.npy (TokenSequences view of --seq-len)")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--seq-offset", type=int, default=0, help="first sequence id used")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--layer", type=int, default=7)
    ap.add_argument("--n-fd", type=int, default=50_000)
    ap.add_argument("--positions-per-seq", type=int, default=16)
    ap.add_argument("--p-min", type=int, default=32)
    ap.add_argument("--splice-seqs", type=int, default=2048)
    ap.add_argument("--splice-batch", type=int, default=2)
    ap.add_argument("--n-per-position", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--free-bits", type=float, default=0.0)
    ap.add_argument("--stats-path", type=Path, default=None, help="resid_stats.pt to reuse (default: <out>/resid_stats.pt if present)")
    ap.add_argument("--ldm-steps", type=int, default=50)
    ap.add_argument("--ldm-cfg-w", type=float, default=1.0)
    ap.add_argument("--ldm-weights", choices=["ema", "raw"], default="ema")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb-project", default=None, help="log the summary metrics to W&B group 'eval' (off if unset)")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    from specdec_af.data.stream import TokenSequences
    from specdec_af.training.checkpoint import load_vae_checkpoint
    from specdec_af.utils.config import pick_device

    if SPEC.name != "llama32_1b":
        print(f"WARN: SPECDEC_FAMILY={SPEC.name}; the GLP comparison is defined for llama32_1b layer 7", flush=True)
    device = pick_device(force_cpu=a.cpu)
    cfg = GLPConfig(layer=a.layer, n_fd=a.n_fd, positions_per_seq=a.positions_per_seq, p_min=a.p_min, batch=a.batch,
                    splice_seqs=a.splice_seqs, splice_batch=a.splice_batch, n_per_position=a.n_per_position,
                    free_bits=a.free_bits, seed=a.seed)
    dit_ck = None
    vae_ck = a.vae_checkpoint
    if a.ldm_checkpoint is not None:
        from specdec_af.ldm.train_ldm import load_ldm_checkpoint
        dit_ck = a.ldm_checkpoint
        if vae_ck is None:
            vae_ck = Path(load_ldm_checkpoint(a.ldm_checkpoint, device="cpu")["config"].vae_checkpoint)
    if vae_ck is None:
        raise SystemExit("need --vae-checkpoint or --ldm-checkpoint")
    loaded = load_vae_checkpoint(vae_ck, device=device)
    vae, cn, space = loaded["vae"].eval(), loaded["chunk_norm"].to(device), loaded["mode"]
    model = load_frozen_lm(None, device, model_name=a.model_name)
    ts = TokenSequences(a.tokens_path, a.seq_len)
    n_pos_seq = -(-3 * cfg.n_fd // cfg.positions_per_seq)
    need = n_pos_seq + cfg.splice_seqs
    if a.seq_offset + need > len(ts):
        print(f"WARN: {len(ts) - a.seq_offset} sequences available, {need} wanted: n_fd / splice_seqs shrink", flush=True)
    seqs = torch.from_numpy(ts.seqs(np.arange(a.seq_offset, min(a.seq_offset + n_pos_seq, len(ts)))))
    s0 = a.seq_offset + seqs.shape[0]
    splice = torch.from_numpy(ts.seqs(np.arange(s0, min(s0 + cfg.splice_seqs, len(ts))))) if cfg.splice_seqs else None
    stats = None
    sp = a.stats_path or (a.out / "resid_stats.pt")
    if Path(sp).exists():
        stats = torch.load(sp, map_location="cpu")
        print(f"standardization statistics from {sp}", flush=True)
    dit_fn, desc = (None, None)
    if dit_ck is not None:
        dit_fn, desc = make_dit_fn(dit_ck, vae, cn, space, device, n_blocks=cfg.layer + 1, steps=a.ldm_steps,
                                   cfg_w=a.ldm_cfg_w, weights=a.ldm_weights, seed=a.seed)
    res = run_glp_compare(model, vae, cn, space, seqs, cfg=cfg, splice_seqs=splice, dit_fn=dit_fn, stats=stats, device=device,
                          out_dir=a.out)
    res["vae_checkpoint"], res["ldm"] = str(vae_ck), desc
    write_outputs(res, a.out)
    print((a.out / "summary.txt").read_text(), flush=True)
    log_glp_wandb(res, a.out, a.wandb_project)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
