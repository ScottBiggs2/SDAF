"""rev-8 LDM training loop (plan Stage 4): rectified flow over raw rev7B trace latents.

Each step: a raw latent batch (static export or live stream; :mod:`.data`) →
:func:`~specdec_af.ldm.data.condition_batch` (window + mask + z₀) → t ~
logit-normal (``p_token_t`` of batches per-token), ε ~ N(0, I) → x_t → the
DiT predicts v = ε − z₀ under the frozen MDLM block-0 prefix encoding → MSE.
EMA of the DiT weights (``ema_decay``) is kept and validated alongside the
raw weights.

**Exact ``--resume PATH|auto``** with no data-RNG state: the condition draws
are keyed by the data cursor ``(epoch, batch_in_epoch)`` and t / ε by the
optimizer step, so the checkpoint only needs the model, EMA, optimizer,
scheduler, cursor and step (global RNG states are captured as well, as in
:mod:`specdec_af.training.train`).

Validation (every ``val_every_steps``): the first ``val_max_positions`` rows
of the fixed 5k eval set (static val; the VAE report's positions), with
conditions, t and ε fixed once at start. Loss overall, by t-bucket
{[0, .1), [.1, .3), [.3, .7), [.7, 1]} and by regime / m-bucket, for EMA
and raw weights.

Outputs under ``${output_dir}/ldm/{run_name}/``:
  - ``training_log.csv`` — per-log-step rows (loss, per-regime loss, lr, grad norm)
  - ``val_history.json`` — every validation (rewritten each time)
  - ``checkpoints/step_NNNNNN.pt``, ``checkpoints/final.pt`` — format ``ldm_v1`` (resumable)
  - ``training_summary.json``

**Llama-3.2-1B family** (``SPECDEC_FAMILY=llama32_1b``; encoder ``type: llama_layers``): the conditioner is
:class:`~specdec_af.ldm.prefix_block.LlamaPrefixEncoder` (frozen Llama embeddings + a learned [MASK] vector + the
first two Llama layers, fine-tuned at ``encoder.lr_mult`` × the DiT lr, bidirectional). **Plain DiT** (the
Llama-1B recipe): ``objective: flow`` with ``loss_weights.terminal_logit_kl: 0`` needs no ``lm_head`` and no
teacher logits on the training path (only rank 0's in-flight eval holds a head, shared with the producer).

**DDP** (``torchrun --nproc_per_node=8 -m specdec_af.ldm.train_ldm``; helpers in :mod:`specdec_af.utils.dist`):
``batch_size`` is per rank, global batch = ``batch_size × world``; each rank owns its stream
(``rank`` / ``world``) and draws conditions / t / ε keyed by ``(cursor, rank)``. The DiT + trainable conditioner
are DDP-wrapped (fp32 params, bf16 autocast). **EMA**: every rank updates its own EMA copy from the (identical,
all-reduced) weights with the same fp32 ops, so the copies stay in sync without communication; rank 0 alone
writes checkpoints / W&B / validation / in-flight evals. Resume checks the geometry (world, per-rank batch);
``max_wall_seconds`` is agreed across ranks by an all-reduce(max) every 10 steps. ``world = 1`` is the
single-process path exactly.

Checkpoints (``checkpoint.policy: true``, :mod:`specdec_af.utils.ckpt_policy`): resume checkpoints every
``every_minutes`` of wall time rotating the last ``keep_last``, milestone model + EMA checkpoints
(``milestone_NNNpct.pt``) kept forever, ``final.pt`` and a manifest. Otherwise the legacy
``checkpoint_every_steps`` applies.

Usage::

    # Overfit smoke (Stage 4): 1,024 rows, suffix m = W-1 only
    python -m specdec_af.ldm.train_ldm --run-name rev8_overfit --data-source static \\
        --max-train-rows 1024 --condition-preset full --n-steps 5000 --ema-decay 0.999

    # Stage 6 (stream, chained jobs)
    python -m specdec_af.ldm.train_ldm --run-name rev8_mu --z-source mu --n-steps 50000 --resume auto
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from specdec_af.ldm.data import (
    HOLES,
    NULL,
    SPANS,
    SUFFIX,
    ConditionConfig,
    ConditionSampler,
    LatentTable,
    StaticLatentBatches,
    batch_generator,
    condition_batch,
    resolve_window,
)
from specdec_af.ldm.dit import DiTConfig, LatentDiT, LatentLDM, count_params
from specdec_af.ldm.flow import interpolate, logit_normal_t, mse_per_sample, rf_loss, velocity_target, x0_hat
from specdec_af.ldm.prefix_block import (
    LLAMA_BUCKET_CAPS,
    LLAMA_MASK_ID,
    LLAMA_REPO,
    MDLM_REPO,
    MDLM_REVISION,
    LlamaPrefixEncoder,
    MDLMBlock0Encoder,
)
from specdec_af.models.family import SPEC
from specdec_af.training.schedule import LR_SCHEDULES, lr_factor
from specdec_af.training.train import (
    CSVLogger,
    WandbLogger,
    _capture_rng,
    _restore_rng,
    find_resume_checkpoint,
)
from specdec_af.utils.config import expand_env, file_sha256, load_config, pick_device
from specdec_af.utils import dist as D
from specdec_af.utils.precision import PRECISIONS, autocast

try:
    from specdec_af.utils.ckpt_policy import CheckpointPolicy, sha256_file, write_manifest
except ImportError:   # fallback stub until the shared module (VAE-trainer package) merges; same API
    import hashlib

    class CheckpointPolicy:
        """Resume checkpoints every ``every_minutes`` of wall time (rotating the last ``keep_last``) +
        milestone fractions of ``total_steps`` (each reported once)."""

        def __init__(self, run_dir, keep_last: int = 3, every_minutes: float = 30.0,
                     milestone_fracs=(), total_steps: int = 0) -> None:
            self.dir, self.keep_last, self.every = Path(run_dir) / "checkpoints", keep_last, every_minutes * 60.0
            self.fracs, self.total, self._last, self._done = tuple(milestone_fracs), int(total_steps), time.time(), set()

        def should_save_resume(self, step: int, now: float) -> bool:
            if now - self._last >= self.every:
                self._last = now
                return True
            return False

        def milestones_due(self, step: int) -> list[float]:
            due = [f for f in self.fracs if f not in self._done and step >= max(1, int(np.ceil(f * self.total)))]
            self._done.update(due)
            return due

        def rotate(self) -> None:
            for old in sorted(self.dir.glob("step_*.pt"))[:-self.keep_last]:
                old.unlink()

    def sha256_file(path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    def write_manifest(run_dir, **info) -> Path:
        out = Path(run_dir) / "manifest.json"
        out.write_text(json.dumps(info, indent=2, default=str))
        return out

FORMAT = "ldm_v1"
_TAG_NOISE, _TAG_VAL = 20, 21
T_BUCKETS = ((0.0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 1.0001))
DIT_SIZES = {"S": {"depth": 12, "d_model": 384, "n_heads": 6}, "B": {"depth": 12, "d_model": 768, "n_heads": 12},
             "L": {"depth": 24, "d_model": 1024, "n_heads": 16}}
CONDITION_PRESETS = {
    "default": {},
    "full": {"p_null": 0.0, "p_suffix": 1.0, "p_holes": 0.0, "m_mixture": [[-1, -1, 1.0]]},  # overfit smoke
}


@dataclass
class LDMTrainConfig:
    latents_dir: str
    vae_checkpoint: str | None = None
    data_source: str = "stream"            # "stream" | "static"
    z_source: str = "mu"                   # D14: "mu" | "sample"
    train_half: str = "all"                # D15: "all" | "A" | "B"
    max_train_rows: int | None = None      # static only
    val_positions: int = 5000
    val_max_positions: int = 2048
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 0.0
    lr_warmup_steps: int = 1000
    grad_clip_norm: float | None = 1.0
    ema_decay: float = 0.9999
    n_steps: int = 50000
    val_every_steps: int = 2000
    checkpoint_every_steps: int = 5000
    log_every: int = 50
    seed: int = 0
    max_wall_seconds: float | None = None
    wandb_project: str | None = None
    wandb_entity: str | None = None
    condition: dict = field(default_factory=dict)
    encoder: dict = field(default_factory=dict)
    dit: dict = field(default_factory=dict)
    flow: dict = field(default_factory=dict)
    sampler: dict = field(default_factory=dict)
    stream: dict | None = None
    precision: str = "fp32"                # scale-1: "bf16" autocasts the train forward (val / eval stay fp32)
    inflight_every_steps: int = 0          # scale-1: LDMInflight cadence (0 = off) → inflight/* + inflight.jsonl
    inflight_positions: int = 512          # fixed val subset for the in-flight m-curve
    inflight_sampler_steps: int = 25       # Euler steps for in-flight samples (post-hoc suite uses sampler.steps)
    inflight_weights: str = "ema"          # "ema" (what the suite scores; lags early at decay 0.9999) | "raw"
    objective: str = "flow"                # scale-2: "flow" (rectified flow) | "regress" (deterministic μ baseline)
    latent_interface: dict = field(default_factory=dict)  # scale-2: {standardize, drop_dead, dead_kl, fit_rows}
    loss_weights: dict = field(default_factory=dict)      # scale-2: {block: {11: 4}, terminal_logit_kl: λ, head_t_power}
    lr_schedule: str = "constant"          # scale-2: "constant" | "cosine" (to lr_min_ratio · lr at n_steps)
    lr_min_ratio: float = 0.1
    checkpoint: dict = field(default_factory=dict)  # {policy, keep_last, every_minutes, milestone_fracs} (see docstring)

    @classmethod
    def from_raw(cls, raw_cfg: dict, **over) -> "LDMTrainConfig":
        """``ldm:`` section of the yaml (training keys flattened) + explicit overrides (None = keep)."""
        ldm = raw_cfg.get("ldm", {})
        kw = {k: ldm[k] for k in ("latents_dir", "vae_checkpoint", "data_source", "z_source", "train_half",
                                  "max_train_rows", "val_positions", "condition", "encoder", "dit", "flow",
                                  "sampler", "objective", "latent_interface", "loss_weights", "checkpoint") if k in ldm}
        kw.update({k: v for k, v in (ldm.get("training") or {}).items() if k in cls.__dataclass_fields__})
        for k in ("latents_dir", "vae_checkpoint"):
            if kw.get(k):
                kw[k] = expand_env(str(kw[k]))
        kw.update({k: v for k, v in over.items() if v is not None})
        return cls(**kw)


# ----------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------

def build_encoder(enc_cfg: dict, mask_id: int | None = None):
    """MDLM block encoder (default) or, ``type: llama_layers``, the Llama conditioner (``n_layers``, ``d_cond``,
    ``mask_id``, ``trainable``; ``init: pretrained`` reads embed + first layers from ``repo`` / ``path``)."""
    if enc_cfg.get("type", "mdlm") == "llama_layers":
        kw = dict(n_layers=int(enc_cfg.get("n_layers", 2)), d_cond=int(enc_cfg.get("d_cond", 1024)),
                  mask_id=int(enc_cfg.get("mask_id", mask_id if mask_id is not None else LLAMA_MASK_ID)),
                  trainable=bool(enc_cfg.get("trainable", True)))
        if enc_cfg.get("init", "pretrained") == "pretrained":
            return LlamaPrefixEncoder.from_pretrained(enc_cfg.get("repo", LLAMA_REPO), path=enc_cfg.get("path"),
                                                      seed=int(enc_cfg.get("seed", 0)), **kw)
        dims = {k: enc_cfg[k] for k in ("vocab_size", "d_model", "n_heads", "n_kv_heads", "head_dim", "d_ff",
                                        "rope_theta") if k in enc_cfg}
        return LlamaPrefixEncoder.random(seed=int(enc_cfg.get("seed", 0)), **dims, **kw)
    n_blocks = int(enc_cfg.get("n_blocks", 1))
    if enc_cfg.get("init", "pretrained") == "pretrained":
        return MDLMBlock0Encoder.from_pretrained(enc_cfg.get("repo", MDLM_REPO), enc_cfg.get("revision", MDLM_REVISION),
                                                 trainable=bool(enc_cfg.get("trainable", False)), n_blocks=n_blocks)
    dims = {k: enc_cfg[k] for k in ("vocab_size", "hidden_dim", "n_heads", "cond_dim") if k in enc_cfg}
    dims["n_blocks"] = n_blocks
    enc = MDLMBlock0Encoder.random(seed=int(enc_cfg.get("seed", 0)), **dims)
    if enc_cfg.get("trainable", False):
        enc.trainable = True
        enc._freeze()
    return enc


def build_ldm(cfg: LDMTrainConfig, *, d_latent: int, n_positions: int) -> LatentLDM:
    ccfg = ConditionConfig.from_dict(cfg.condition)
    enc = build_encoder(cfg.encoder, ccfg.mask_id)
    if isinstance(enc, LlamaPrefixEncoder) and enc.mask_id != ccfg.mask_id:
        raise ValueError(f"encoder.mask_id={enc.mask_id} != condition.mask_id={ccfg.mask_id}")
    llama = isinstance(enc, LlamaPrefixEncoder)   # Llama: also drop the hidden slots before the first visible one
    dit = LatentDiT(DiTConfig.from_dict(cfg.dit, d_latent=d_latent, d_cond=enc.hidden_dim, n_positions=n_positions,
                                        ctx_len=ccfg.W, **({} if "trim_hidden_prefix" in cfg.dit
                                                          else {"trim_hidden_prefix": llama,
                                                                "bucket_ctx_caps": LLAMA_BUCKET_CAPS if llama else None})))
    return LatentLDM(enc, dit, mask_id=ccfg.mask_id, objective=cfg.objective)


def flow_weights(cfg: LDMTrainConfig, ldm: LatentLDM) -> torch.Tensor | None:
    """``[12, d]`` per-element weights of the flow (or regression) loss: per-block multipliers
    (``loss_weights.block``, normalized to mean 1 over blocks) × the latent interface's live-dim mask.
    ``None`` when both are trivial (the plain mean)."""
    lat = ldm.latents
    n = lat.keep.shape[0]
    spec = (cfg.loss_weights or {}).get("block") or {}
    blk = torch.ones(n)
    for k, v in (spec.items() if isinstance(spec, dict) else enumerate(spec)):
        k = n - 1 if k == "terminal" else k   # "terminal" = TERMINAL_BLOCK (the last block)
        if not 0 <= int(k) < n:
            raise ValueError(f"loss_weights.block: block {k} outside [0, {n})")
        blk[int(k)] = float(v)
    blk = blk / blk.mean()
    if bool((blk == 1).all()) and bool(lat.keep.all()):
        return None
    return blk[:, None].to(lat.keep.device) * lat.keep.float()


def fit_latent_interface(cfg: LDMTrainConfig, ldm: LatentLDM, table: LatentTable) -> dict | None:
    """Fit :class:`LatentInterface` from the export's train rows (``latent_interface`` config); dead =
    mean KL ≤ the VAE's free-bits floor + 0.01 unless ``dead_kl`` is given."""
    li = cfg.latent_interface or {}
    if not (li.get("standardize") or li.get("drop_dead")):
        return None
    rows = table.train_rows()
    rng = np.random.default_rng(cfg.seed)
    n = min(int(li.get("fit_rows", 100_000)), len(rows))
    rows = np.sort(rng.choice(rows, size=n, replace=False))
    mu = torch.from_numpy(np.asarray(table.mu[rows], dtype=np.float32))
    lv = torch.from_numpy(np.asarray(table.logvar[rows], dtype=np.float32))
    dead_kl = li.get("dead_kl")
    if dead_kl is None:
        fb = 0.0
        if cfg.vae_checkpoint:
            from specdec_af.training.checkpoint import load_vae_checkpoint
            fb = float(load_vae_checkpoint(cfg.vae_checkpoint)["training_config"].get("free_bits", 0.0) or 0.0)
        dead_kl = fb + 0.01
    summ = ldm.latents.fit(mu, lv, standardize=bool(li.get("standardize", False)),
                           drop_dead=bool(li.get("drop_dead", False)), dead_kl=float(dead_kl))
    print(f"latent interface: {summ}", flush=True)
    return summ


class HeadLoss:
    """Scale-2 decode-through-head auxiliary loss on block 11: the x₀ estimate ``z_t − t·v`` (decoded to
    raw VAE coordinates) → frozen VAE decoder → ``lm_head`` on the terminal slot; KL against the VAE
    floor's readout ``lm_head(decode(μ₁₁))`` (the DiT's own ceiling), weighted per item by
    ``(1 − t)^head_t_power`` so near-pure-noise estimates count little."""

    def __init__(self, vae, chunk_norm, mode: str, lm_head, *, t_power: float = 2.0) -> None:
        self.vae, self.chunk_norm, self.mode, self.lm_head, self.t_power = vae, chunk_norm, mode, lm_head, t_power
        for m in (vae, lm_head):
            for p in m.parameters():
                p.requires_grad_(False)

    def _logits(self, z11: torch.Tensor) -> torch.Tensor:
        from specdec_af.models.chunk_index import SLOT_OFFSETS, TERMINAL_BLOCK
        bid = torch.full((z11.shape[0],), TERMINAL_BLOCK, dtype=torch.long, device=z11.device)
        rec = self.vae.decode(z11, bid)
        if self.mode == "option_4":
            rec = self.chunk_norm.invert_per_item(rec, bid)
        s, e = SLOT_OFFSETS["boundary_out"]
        return self.lm_head(rec[:, s:e]).float()

    def __call__(self, ldm: LatentLDM, z_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor,
                 z0_raw: torch.Tensor) -> torch.Tensor:
        from specdec_af.models.chunk_index import TERMINAL_BLOCK
        x0 = ldm.latents.decode(x0_hat(z_t, t, v.float()))[:, TERMINAL_BLOCK]
        lq = F.log_softmax(self._logits(x0), -1)
        with torch.no_grad():
            lp = F.log_softmax(self._logits(z0_raw[:, TERMINAL_BLOCK]), -1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        w = (1.0 - t[:, TERMINAL_BLOCK]).clamp(min=0.0).pow(self.t_power)
        return (w * kl).sum() / w.sum().clamp_min(1e-8)


def _bucket_m(m: torch.Tensor, regime: torch.Tensor, W: int) -> list[str]:
    out = []
    for r, mm in zip(regime.tolist(), m.tolist()):
        if r == NULL:
            out.append("null")
        elif r == HOLES:
            out.append("holes")
        elif r == SPANS:
            out.append("spans")
        elif mm == W - 1:
            out.append("mfull")
        elif mm == 0:
            out.append("m0")
        elif mm <= 8:
            out.append("m1-8")
        elif mm <= 64:
            out.append("m9-64")
        else:
            out.append("m65+")
    return out


class Validator:
    """Fixed val batches (conditions, t, ε drawn once) → loss by t-bucket, regime / m-bucket and block."""

    def __init__(self, table: LatentTable, rows: np.ndarray, sampler: ConditionSampler, cfg: LDMTrainConfig,
                 device) -> None:
        self.batches = []
        fl = cfg.flow
        for i, s in enumerate(range(0, len(rows), cfg.batch_size)):
            raw = table.raw_batch(rows[s:s + cfg.batch_size], device)
            b = condition_batch(raw, sampler, z_source="mu", seed=cfg.seed, epoch=0, batch_in_epoch=i, tag=_TAG_VAL)
            g = batch_generator(cfg.seed, _TAG_VAL, 1, i)
            n = b["z0"].shape[0]
            b["t"] = logit_normal_t(n, b["z0"].shape[1], generator=g, mean=fl.get("t_logit_mean", 0.0),
                                    std=fl.get("t_logit_std", 1.0), p_token_t=0.0).to(device)
            b["eps"] = torch.randn(b["z0"].shape, generator=g).to(device)
            b["bucket"] = _bucket_m(b["m"].cpu(), b["regime"].cpu(), sampler.cfg.W)
            self.batches.append(b)
        self.n = len(rows)

    @torch.no_grad()
    def __call__(self, ldm: LatentLDM, dit: LatentDiT, weights: torch.Tensor | None = None) -> dict:
        """Loss in DiT coordinates (through ``ldm.latents``); ``weights`` = :func:`flow_weights`. For
        ``objective="regress"`` the loss is the MSE of the t = 1 prediction (t buckets are then moot)."""
        losses, ts, buckets, per_block = [], [], [], []
        for b in self.batches:
            z0 = ldm.latents.encode(b["z0"])
            if ldm.objective == "regress":
                v = ldm(torch.zeros_like(z0), torch.ones_like(b["t"]), b, dit=dit)
                losses.append(mse_per_sample(v, z0, weights).cpu())
                per_block.append((v - z0).pow(2).mean(-1).cpu())
            else:
                v = ldm(interpolate(z0, b["eps"], b["t"]), b["t"], b, dit=dit)
                losses.append(rf_loss(v, z0, b["eps"], weights).cpu())
                per_block.append((v - velocity_target(z0, b["eps"])).pow(2).mean(-1).cpu())  # [B, 12]
            ts.append(b["t"][:, 0].cpu())
            buckets += b["bucket"]
        loss, t = torch.cat(losses), torch.cat(ts)
        out = {"loss": float(loss.mean())}
        out.update({f"loss_block/b{j:02d}": float(x) for j, x in enumerate(torch.cat(per_block).mean(0))})
        for lo, hi in T_BUCKETS:
            sel = (t >= lo) & (t < hi)
            out[f"loss_t{lo:.1f}-{min(hi, 1.0):.1f}"] = float(loss[sel].mean()) if sel.any() else float("nan")
        bk = np.array(buckets)
        for name in ("null", "m0", "m1-8", "m9-64", "m65+", "mfull", "holes", "spans"):
            sel = torch.from_numpy(bk == name)
            if sel.any():
                out[f"loss_{name}"] = float(loss[sel].mean())
        return out


def _ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def save_ldm_checkpoint(path: Path, *, ldm: LatentLDM, ema: LatentDiT, step: int, cfg: LDMTrainConfig,
                        meta: dict, train_state: dict | None) -> Path:
    state = {
        "format": FORMAT, "step": int(step), "config": asdict(cfg), "dit_config": asdict(ldm.dit.cfg),
        "dit": ldm.dit.state_dict(), "ema": ema.state_dict(),
        "encoder_source": ldm.encoder.source,
        "encoder": ((ldm.encoder.checkpoint_state() if hasattr(ldm.encoder, "checkpoint_state")
                     else ldm.encoder.state_dict()) if ldm.encoder.trainable else None),
        "latents": ldm.latents.state_dict(),
        **meta,
    }
    if train_state is not None:
        state["train_state"] = train_state
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return path


def load_ldm_checkpoint(path: Path | str, *, device="cpu") -> dict:
    """``{ldm, ema, step, config, train_state, raw}``; modules on ``device`` in eval mode."""
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError(f"{path}: format={state.get('format')!r}, expected {FORMAT!r}")
    cfg = LDMTrainConfig(**state["config"])
    enc = build_encoder(cfg.encoder, ConditionConfig.from_dict(cfg.condition).mask_id)
    if state.get("encoder") is not None:
        (enc.load_checkpoint_state if hasattr(enc, "load_checkpoint_state") else enc.load_state_dict)(state["encoder"])
    dcfg = DiTConfig(**{"mask_prestart": False, **state["dit_config"]})  # pre-D18 checkpoints
    dit, ema = LatentDiT(dcfg), LatentDiT(dcfg)
    dit.load_state_dict(state["dit"])
    ema.load_state_dict(state["ema"])
    ldm = LatentLDM(enc, dit, mask_id=ConditionConfig.from_dict(cfg.condition).mask_id, objective=cfg.objective)
    if state.get("latents") is not None:  # scale-2 latent interface; absent = identity (older checkpoints)
        ldm.latents.load_state_dict(state["latents"])
    ldm = ldm.to(device).eval()
    return {"ldm": ldm, "ema": ema.to(device).eval().requires_grad_(False), "step": int(state["step"]),
            "config": cfg, "train_state": state.get("train_state"), "raw": state}


def _p(*a, **k) -> None:
    """``print`` on rank 0 only."""
    if D.is_main():
        print(*a, **k)


def check_wandb_login(project: str | None, require: bool) -> None:
    """``logging.require_wandb``: an online run with no W&B login fails at startup, not hours in (a missing
    key would otherwise degrade silently to "wandb disabled"). ``WANDB_MODE=offline|disabled`` is exempt."""
    if not project or not require or os.environ.get("WANDB_MODE", "online") in ("offline", "disabled", "dryrun"):
        return
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        try:
            import netrc
            key = (netrc.netrc().authenticators("api.wandb.ai") or (None, None, None))[2]
        except (OSError, netrc.NetrcParseError):
            key = None
    if not key:
        raise SystemExit("logging.require_wandb is set but there is no W&B login (run `wandb login`, export "
                         "WANDB_API_KEY, or set WANDB_MODE=offline)")


def _alert(wb: WandbLogger, title: str, text: str) -> None:
    """``wandb.alert`` (e-mail / Slack per the user's W&B settings); never raises."""
    try:
        if wb.run is not None:
            wb.run.alert(title=title, text=text)
    except Exception as e:
        print(f"  WARN: wandb alert failed ({type(e).__name__}: {e})", flush=True)


def _load_lm_head(device) -> torch.nn.Module:
    """Frozen ``lm_head`` of the active family's LM (in-flight true-text top-1 / ppl; static data only, the
    stream path reuses the producer's model)."""
    if SPEC.name == "gpt2":
        from specdec_af.training.overfit_sweep import load_lm_head_only
        return load_lm_head_only(device=device)
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    path = Path(snapshot_download(SPEC.hf_name, allow_patterns=["*.json", "*.safetensors"]))
    idx = path / "model.safetensors.index.json"
    f = path / (json.loads(idx.read_text())["weight_map"]["model.embed_tokens.weight"] if idx.exists()
                else "model.safetensors")
    with safe_open(str(f), framework="pt") as sf:
        w = sf.get_tensor("model.embed_tokens.weight")      # tied with lm_head in Llama-3.2-1B
    head = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
    head.weight.data = w.float()
    return head.to(device).eval().requires_grad_(False)


@torch.no_grad()
def save_sample_image(ldm: LatentLDM, dit: LatentDiT, batch: dict, path: Path, *, n: int = 4, steps: int = 25,
                      seed: int = 0) -> Path | None:
    """Real vs sampled latents ``[n_tokens, d_latent]`` of the first ``n`` rows of a conditioned batch (raw VAE
    coordinates, shared colour scale per row), PNG at ``path``; None if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    B = batch["z0"].shape[0]
    sub = {k: v[:n] for k, v in batch.items() if torch.is_tensor(v) and v.shape[:1] == (B,)}
    noise = torch.randn(sub["z0"].shape, generator=torch.Generator().manual_seed(seed)).to(sub["z0"].device)
    x = ldm.sample(sub, noise, steps=steps, dit=dit).float().cpu()
    z0 = sub["z0"].float().cpu()
    n = z0.shape[0]
    fig, axes = plt.subplots(n, 2, figsize=(11, 1.7 * n), squeeze=False)
    for i in range(n):
        lim = float(3 * z0[i].std().clamp_min(1e-6))
        cos = F.cosine_similarity(x[i].flatten(), z0[i].flatten(), dim=0).item()
        for j, (img, name) in enumerate(((z0[i], "real μ"), (x[i], f"sample (cos {cos:.2f})"))):
            axes[i, j].imshow(img.numpy(), aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
            axes[i, j].set_title(f"{name}  m={int(sub['m'][i])} regime={int(sub['regime'][i])}", fontsize=7)
            axes[i, j].set_xticks([])
            axes[i, j].set_ylabel("block", fontsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def build_train_source(cfg: LDMTrainConfig, table: LatentTable, cache_dir: Path, *, device, gpt2=None,
                       rank: int = 0, world: int = 1):
    if cfg.data_source == "static":
        rows = table.train_rows(half=cfg.train_half, max_rows=cfg.max_train_rows)
        return StaticLatentBatches(table, rows, batch_size=cfg.batch_size, seed=cfg.seed, device=device,
                                   rank=rank, world=world), None
    if cfg.data_source == "stream":
        if cfg.max_train_rows is not None:
            raise ValueError("max_train_rows applies to data_source='static' only")
        from specdec_af.ldm.data import build_stream_batches
        want = table.index.get("checkpoint_sha256")
        if want is not None and file_sha256(cfg.vae_checkpoint) != want:
            raise ValueError(f"vae_checkpoint {cfg.vae_checkpoint} is not the VAE that wrote {cfg.latents_dir}")
        return build_stream_batches(cfg, cache_dir, device=device, gpt2=gpt2,
                                    expect_d_latent=int(table.mu.shape[-1]), rank=rank, world=world)
    raise ValueError(f"data_source={cfg.data_source!r}; expected 'stream' or 'static'")


def _any_rank(flag: bool, device) -> bool:
    """All-reduce(max) of a bool across ranks (identity when not distributed)."""
    if not D.is_distributed():
        return flag
    t = torch.tensor(float(flag), device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def train_ldm(cfg: LDMTrainConfig, cache_dir: Path, output_dir: Path, *, device: torch.device,
              resume_from: Path | str | None = None, gpt2=None) -> dict:
    rank, world = D.rank(), D.world_size()
    main = D.is_main()
    gbs = cfg.batch_size * world                     # global batch (positions per optimizer step)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    if resume_from == "auto":
        resume_from = find_resume_checkpoint(ckpt_dir)
        _p(f"resume=auto → {resume_from or '(none; fresh start)'}", flush=True)
    resume_path = Path(resume_from) if resume_from else None

    table = LatentTable(cfg.latents_dir, cache_dir, mmap=world > 1)   # ranks share the export through the page cache
    cfg.condition = resolve_window(cfg.condition, table.seq_len)  # D18: W = GPT-2 context (saved resolved)
    stream_len = (cfg.stream or {}).get("seq_len")
    if cfg.data_source == "stream" and stream_len is not None and int(stream_len) != table.seq_len:
        raise ValueError(f"stream seq_len={stream_len} != latent table seq_len={table.seq_len}")
    sampler = ConditionSampler(ConditionConfig.from_dict(cfg.condition))
    train_src, producer = build_train_source(cfg, table, cache_dir, device=device, gpt2=gpt2, rank=rank, world=world)
    val_rows = table.eval_rows(cfg.val_positions)[:cfg.val_max_positions]
    validator = Validator(table, val_rows, sampler, cfg, device) if main else None   # rank 0 validates
    steps_per_epoch = train_src.batches_per_epoch
    _p(f"data={cfg.data_source} z_source={cfg.z_source} half={cfg.train_half}  "
       f"train items/epoch={train_src.n_items} steps/epoch={steps_per_epoch}  val positions={len(val_rows)}  "
       f"world={world} per-rank batch={cfg.batch_size} global batch={gbs}", flush=True)

    torch.manual_seed(cfg.seed)
    ldm = build_ldm(cfg, d_latent=int(table.mu.shape[-1]), n_positions=table.seq_len).to(device)
    ema = copy.deepcopy(ldm.dit).requires_grad_(False).eval()
    params = [p for p in ldm.parameters() if p.requires_grad]
    n_params = count_params(ldm.dit)
    n_enc = count_params(ldm.encoder, trainable_only=True)
    _p(f"DiT params: {n_params:,}  encoder: {count_params(ldm.encoder):,} (trainable {n_enc:,}; "
       f"{ldm.encoder.source})  d_cond={ldm.encoder.hidden_dim}  n_tokens={ldm.dit.cfg.n_tokens}  "
       f"objective={cfg.objective}", flush=True)
    # A trainable encoder gets its own LR (encoder.lr_mult × lr, scale-2: 0.1); the schedule scales every group.
    # The Llama conditioner has two: its pretrained layers (lr_mult) and the new head + [MASK] vector (new_lr_mult).
    dit_params = [p for p in ldm.dit.parameters() if p.requires_grad]
    groups = [{"params": dit_params, "lr": cfg.lr}]
    if hasattr(ldm.encoder, "lr_groups"):
        g = ldm.encoder.lr_groups()
        if g["layers"]:
            groups.append({"params": g["layers"], "lr": cfg.lr * float(cfg.encoder.get("lr_mult", 1.0))})
        groups.append({"params": g["new"], "lr": cfg.lr * float(cfg.encoder.get("new_lr_mult", 1.0))})
    else:
        enc_params = [p for p in ldm.encoder.parameters() if p.requires_grad]
        if enc_params:
            groups.append({"params": enc_params, "lr": cfg.lr * float(cfg.encoder.get("lr_mult", 1.0))})
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    warm = max(1, cfg.lr_warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: lr_factor(s, warmup=warm, total=cfg.n_steps, schedule=cfg.lr_schedule,
                                           min_ratio=cfg.lr_min_ratio))

    step, epoch, batch_in_epoch = 0, 0, 0
    val_history: list[dict] = []
    prior_wall = 0.0
    geometry = {"world": world, "per_rank_batch": cfg.batch_size, "global_batch": gbs}
    meta = {"vae_checkpoint": cfg.vae_checkpoint, "latents_dir": cfg.latents_dir, "cache_dir": str(cache_dir),
            "geometry": geometry}
    if resume_path is not None:
        ck = load_ldm_checkpoint(resume_path, device=device)
        ts = ck["train_state"]
        if ts is None:
            raise ValueError(f"{resume_path} has no train_state; cannot resume from it")
        for k in ("data_source", "z_source", "train_half", "max_train_rows", "batch_size", "seed", "objective",
                  "latent_interface", "loss_weights", "lr_schedule"):
            if getattr(ck["config"], k) != getattr(cfg, k):
                raise ValueError(f"resume {k} mismatch: ckpt={getattr(ck['config'], k)} cfg={getattr(cfg, k)}")
        old = ck["raw"].get("geometry") or {"world": 1, "per_rank_batch": ck["config"].batch_size}
        if old["world"] != world or old["per_rank_batch"] != cfg.batch_size:   # the data cursor depends on it
            raise ValueError(f"resume geometry mismatch: ckpt world={old['world']} per-rank batch="
                             f"{old['per_rank_batch']}, now world={world} per-rank batch={cfg.batch_size}")
        ldm.dit.load_state_dict(ck["ldm"].dit.state_dict())
        ldm.latents.load_state_dict(ck["ldm"].latents.state_dict())
        if ldm.encoder.trainable:
            ldm.encoder.load_state_dict(ck["ldm"].encoder.state_dict())
        ema.load_state_dict(ck["ema"].state_dict())
        opt.load_state_dict(ts["optimizer"])
        scheduler.load_state_dict(ts["scheduler"])
        step, epoch, batch_in_epoch = ck["step"], int(ts["epoch"]), int(ts["batch_in_epoch"])
        val_history = list(ts.get("val_history", []))
        prior_wall = float(ts.get("wall_seconds", 0.0))
        meta["vae_sha256"] = ck["raw"].get("vae_sha256")
        _restore_rng(ts["rng"])
        del ck
        _p(f"resumed from {resume_path}: step={step} epoch={epoch} batch_in_epoch={batch_in_epoch}", flush=True)
    else:
        meta["vae_sha256"] = file_sha256(cfg.vae_checkpoint)
        # Rank 0 fits the latent interface; the (small) buffers are broadcast so every rank standardizes identically.
        fit = fit_latent_interface(cfg, ldm, table) if main else None
        if world > 1:
            sd, fit = D.broadcast_object(({k: v.cpu() for k, v in ldm.latents.state_dict().items()}, fit))
            ldm.latents.load_state_dict(sd)
        if fit is not None:
            meta["latent_interface_fit"] = fit
    fw = flow_weights(cfg, ldm)
    lam = float((cfg.loss_weights or {}).get("terminal_logit_kl", 0.0) or 0.0)
    head = None
    if lam > 0:
        if cfg.objective != "flow":
            raise ValueError("terminal_logit_kl needs objective='flow' (it uses the x₀ estimate)")
        from specdec_af.training.checkpoint import load_vae_checkpoint
        head_lm = producer.model.lm_head if producer is not None else _load_lm_head(device)
        hv = load_vae_checkpoint(cfg.vae_checkpoint, device=device)
        head = HeadLoss(hv["vae"].eval(), hv["chunk_norm"].to(device), hv["mode"], head_lm,
                        t_power=float(cfg.loss_weights.get("head_t_power", 2.0)))
    _p(f"loss: objective={cfg.objective}  block/dim weights={'on' if fw is not None else 'off'}  "
       f"terminal_logit_kl={lam}{'  (plain DiT: no lm_head / teacher logits on the training path)' if lam == 0 else ''}"
       f"  lr_schedule={cfg.lr_schedule}  precision={cfg.precision}", flush=True)
    ldm.dit.train()
    # Single-forward DDP over the DiT + trainable conditioner. Buffers (latent interface) are static and set
    # identically on every rank, so no per-step buffer broadcast.
    model = ldm
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            ldm, device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=False,
            broadcast_buffers=False)

    ck_cfg = cfg.checkpoint or {}
    policy = None
    if ck_cfg.get("policy"):
        policy = CheckpointPolicy(output_dir, keep_last=int(ck_cfg.get("keep_last", 3)),
                                  every_minutes=float(ck_cfg.get("every_minutes", 30)),
                                  milestone_fracs=tuple(ck_cfg.get("milestone_fracs", (0.01, 0.1, 0.2, 0.3, 0.4, 0.5,
                                                                                        0.6, 0.7, 0.8, 0.9))),
                                  total_steps=cfg.n_steps)

    t0 = time.time()
    win = {"dirty": False}   # a validation / checkpoint / in-flight eval ran inside the current throughput window

    def _train_state() -> dict:
        return {"optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch,
                "batch_in_epoch": batch_in_epoch, "rng": _capture_rng(), "val_history": val_history,
                "wall_seconds": prior_wall + (time.time() - t0)}

    def _save(path: Path, *, resume: bool = True) -> None:
        """Rank 0 only. ``resume=False`` = model + EMA only (milestones)."""
        if not main:
            return
        save_ldm_checkpoint(path, ldm=ldm, ema=ema, step=step, cfg=cfg, meta=meta,
                            train_state=_train_state() if resume else None)
        win["dirty"] = True

    wb = WandbLogger(cfg.wandb_project if main else None, entity=cfg.wandb_entity, run_dir=output_dir,
                     run_name=output_dir.name,
                     config={**asdict(cfg), "n_params": n_params, "n_params_encoder_trainable": n_enc,
                             "steps_per_epoch": steps_per_epoch, **geometry})

    def _validate() -> dict | None:
        if not main:
            return None
        ldm.dit.eval()
        v = {"step": step, **{f"ema_{k}": x for k, x in validator(ldm, ema, fw).items()},
             **{f"raw_{k}": x for k, x in validator(ldm, ldm.dit, fw).items()}}
        ldm.dit.train()
        val_history.append(v)
        (output_dir / "val_history.json").write_text(json.dumps(val_history, indent=2))
        wb.log({f"val/{k}": x for k, x in v.items() if k != "step"}, step=step - 1)
        _p(f"    [val @ step {step}] ema={v['ema_loss']:.4f}  raw={v['raw_loss']:.4f}  "
           + "  ".join(f"{k[4:]}={x:.3f}" for k, x in v.items() if k.startswith("ema_loss_") and "block" not in k), flush=True)
        win["dirty"] = True
        return v

    fields = ["step", "epoch", "lr", "loss", "loss_null", "loss_suffix", "loss_holes", "loss_spans", "grad_norm", "per_token_t"]
    if head is not None:
        fields.append("head_kl")
    csv_logger = (CSVLogger(output_dir / "training_log.csv", fields, resume_step=step if resume_path is not None else None)
                  if main else None)
    inflight = None
    if cfg.inflight_every_steps > 0 and main:   # only rank 0 holds an lm_head (shared with the producer if streaming)
        from specdec_af.inflight import LDMInflight
        from specdec_af.training.checkpoint import load_vae_checkpoint
        lm_head = producer.model.lm_head if producer is not None else _load_lm_head(device)
        vl = load_vae_checkpoint(cfg.vae_checkpoint, device=device)
        inflight = LDMInflight(table, sampler, vae=vl["vae"], chunk_norm=vl["chunk_norm"], mode=vl["mode"],
                               lm_head=lm_head, device=device, n_positions=cfg.inflight_positions,
                               steps=cfg.inflight_sampler_steps, seed=cfg.seed)

    def _inflight() -> None:
        from specdec_af.inflight import append_jsonl, mcurve
        t_e = time.time()
        m = inflight(ldm, ema if cfg.inflight_weights == "ema" else ldm.dit)
        m["seconds"] = time.time() - t_e
        append_jsonl(output_dir / "inflight.jsonl", {"step": step, **m})
        wb.log({f"inflight/{k}": v for k, v in m.items()}, step=step - 1)
        xs, ys = mcurve(m)
        xt, yt = mcurve(m, "true_")
        img = None
        try:
            img = save_sample_image(ldm, ema if cfg.inflight_weights == "ema" else ldm.dit, validator.batches[0],
                                    output_dir / "samples" / f"step_{step:07d}.png",
                                    steps=cfg.inflight_sampler_steps, seed=cfg.seed)
        except Exception as e:   # a plotting problem must not kill the run
            print(f"  WARN: sample image failed ({type(e).__name__}: {e})", flush=True)
        wb.log_media(step=step - 1, images={"inflight/samples": img} if img else None,
                     lines={"inflight/mcurve": (xs, ys, "condition", "top1"),
                            "inflight/mcurve_true": (xt, yt, "condition", "true_top1")})
        print(f"    [inflight @ step {step}] " + "  ".join(f"{x}={y:.3f}" for x, y in zip(xs, ys))
              + f"  shuf-full={m['shuffled_minus_full/top1']:+.3f}  true@mfull={m.get('true_top1/mfull', float('nan')):.3f}"
              + f" ppl@mfull={m.get('ppl/mfull', float('nan')):.1f} (teacher {m.get('teacher/ppl', float('nan')):.1f})"
              + f"  ({m['seconds']:.0f}s)", flush=True)
        win["dirty"] = True

    fl = cfg.flow
    out_of_time = False
    resumed_complete = step >= cfg.n_steps
    wall_every = 1 if world == 1 else 10     # ranks agree on the wall-budget stop every `wall_every` steps
    rank_key = (rank,) if rank else ()
    # throughput window (rank 0): clean windows (no val / save / in-flight inside) give the step-rate baseline
    t_win, i_win, n_win, rates, bad, last_alert = time.time(), step, 0, [], 0, 0.0
    seqs_per_pos = 1.0 / max(1, int((cfg.stream or {}).get("n_pos", 1)))

    while step < cfg.n_steps and not out_of_time:
        train_src.set_epoch(epoch, skip_batches=batch_in_epoch)
        for raw in train_src:
            idx = step
            b = condition_batch(raw, sampler, z_source=cfg.z_source, seed=cfg.seed, epoch=epoch,
                                batch_in_epoch=batch_in_epoch, rank=rank)
            z0 = ldm.latents.encode(b["z0"])  # DiT coordinates (identity unless latent_interface is fitted)
            g = batch_generator(cfg.seed, _TAG_NOISE, idx, *rank_key)
            t = logit_normal_t(z0.shape[0], z0.shape[1], generator=g, mean=fl.get("t_logit_mean", 0.0),
                               std=fl.get("t_logit_std", 1.0), p_token_t=fl.get("p_token_t", 0.0)).to(device)
            eps = torch.randn(z0.shape, generator=g).to(device)
            head_kl = None
            if cfg.objective == "regress":
                with autocast(cfg.precision, device):
                    v = model(torch.zeros_like(z0), torch.ones_like(t), b)
                per = mse_per_sample(v.float(), z0, fw)
            else:
                z_t = interpolate(z0, eps, t)
                with autocast(cfg.precision, device):
                    v = model(z_t, t, b)
                per = rf_loss(v.float(), z0, eps, fw)
            loss = per.mean()
            if head is not None:
                head_kl = head(ldm, z_t, t, v, b["z0"])
                loss = loss + lam * head_kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = (torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
                  if cfg.grad_clip_norm else None)
            opt.step()
            scheduler.step()
            _ema_update(ema, ldm.dit, cfg.ema_decay)
            step += 1
            batch_in_epoch += 1

            if idx % cfg.log_every == 0 or step == cfg.n_steps:
                loss_g = float(D.all_reduce_mean(loss.detach()))   # mean over ranks (a collective: same idx everywhere)
                if not np.isfinite(loss_g):
                    _alert(wb, "NaN loss", f"{output_dir.name}: loss={loss_g} at step {idx}")
                    raise FloatingPointError(f"non-finite loss {loss_g} at step {idx}")
                if main:
                    with torch.no_grad():
                        reg = b["regime"]
                        rl = {name: float(per[reg == code].mean()) if (reg == code).any() else float("nan")
                              for name, code in (("null", NULL), ("suffix", SUFFIX), ("holes", HOLES), ("spans", SPANS))}
                        tgt = z0 if cfg.objective == "regress" else velocity_target(z0, eps)
                        blk = (v.float() - tgt).pow(2).mean(-1).mean(0)   # [n_tokens] this rank's batch
                    row = {"step": idx, "epoch": epoch, "lr": opt.param_groups[0]["lr"], "loss": loss_g,
                           "loss_null": rl["null"], "loss_suffix": rl["suffix"], "loss_holes": rl["holes"],
                           "loss_spans": rl["spans"],
                           "grad_norm": float(gn) if gn is not None else float("nan"),
                           "per_token_t": int(bool((t != t[:, :1]).any()))}
                    if head_kl is not None:
                        row["head_kl"] = head_kl.item()
                    csv_logger.log(row)
                    extra = {f"train/loss_block/b{j:02d}": float(x) for j, x in enumerate(blk)}
                    now = time.time()
                    n_win = step - i_win
                    if n_win > 0 and idx > 0:
                        st = (now - t_win) / n_win                      # seconds per step over the window
                        extra.update({"train/step_time_s": st, "train/positions_per_s": gbs / st,
                                      "train/eta_h": (cfg.n_steps - step) * st / 3600})
                        if not win["dirty"] and len(rates) < 12:        # first clean windows → baseline
                            rates.append(gbs / st)
                        elif not win["dirty"]:
                            base = float(np.median(rates))
                            bad = bad + 1 if gbs / st < 0.5 * base else 0
                            if bad >= 3 and now - last_alert > 1800:
                                _alert(wb, "Step rate dropped >50%",
                                       f"{output_dir.name}: {gbs / st:.0f} positions/s vs baseline {base:.0f} at step {step}")
                                last_alert, bad = now, 0
                    t_win, i_win, win["dirty"] = now, step, False
                    extra.update({"train/ema_decay": cfg.ema_decay, "train/positions_seen": step * gbs,
                                  "train/sequences_seen_est": step * gbs * seqs_per_pos})
                    wb.log({**{f"train/{k}": x for k, x in row.items() if k != "step" and x == x}, **extra}, step=idx)
                    if idx % (cfg.log_every * 10) == 0:
                        print(f"  step {idx:>6}  epoch {epoch:>4}  loss={loss_g:.4f}  lr={row['lr']:.2e}"
                              + (f"  {gbs / st:,.0f} pos/s" if n_win > 0 and idx > 0 else ""), flush=True)

            if cfg.val_every_steps > 0 and step % cfg.val_every_steps == 0:
                _validate()
            if inflight is not None and (step % cfg.inflight_every_steps == 0 or step == cfg.n_steps):
                _inflight()
            if step >= cfg.n_steps:
                break
            if policy is not None:
                if main:
                    for f in policy.milestones_due(step):
                        mp = ckpt_dir / f"milestone_{int(round(f * 100)):03d}pct.pt"
                        if not mp.exists():
                            _save(mp, resume=False)
                    if policy.should_save_resume(step, time.time()):
                        _save(ckpt_dir / f"step_{step:06d}.pt")
                        policy.rotate()
            elif cfg.checkpoint_every_steps > 0 and step % cfg.checkpoint_every_steps == 0:
                _save(ckpt_dir / f"step_{step:06d}.pt")
            if cfg.max_wall_seconds is not None and step % wall_every == 0 and _any_rank(
                    time.time() - t0 > cfg.max_wall_seconds, device):
                out_of_time = True
                break
        else:
            epoch += 1
            batch_in_epoch = 0
            continue
        if batch_in_epoch >= steps_per_epoch:
            epoch += 1
            batch_in_epoch = 0

    if csv_logger is not None:
        csv_logger.close()
    if producer is not None:
        producer.close()
    complete = step >= cfg.n_steps
    final_path = None
    if out_of_time and not complete:
        _save(ckpt_dir / f"step_{step:06d}.pt")
        if policy is not None and main:
            policy.rotate()
        _p(f"\nWALL BUDGET HIT at step {step}/{cfg.n_steps}; resume with --resume auto", flush=True)
        final_val = None
    elif resumed_complete:
        _p(f"\nresumed checkpoint already at step {step} >= {cfg.n_steps}; nothing to do", flush=True)
        final_val = val_history[-1] if val_history else None
    else:
        if not (val_history and val_history[-1]["step"] == step):
            _validate()
        final_val = val_history[-1] if val_history else None
        final_path = ckpt_dir / "final.pt"
        _save(final_path)
    D.barrier()

    summary = {"complete": complete, "n_steps_completed": step, "n_steps_total": cfg.n_steps,
               "n_params_dit": n_params, "n_params_encoder_trainable": n_enc, "world": world,
               "global_batch": gbs, "wall_seconds": prior_wall + (time.time() - t0),
               "resumed_from": str(resume_path) if resume_path else None, "final_val": final_val,
               "val_history": val_history, "config": asdict(cfg), "checkpoint_dir": str(ckpt_dir),
               "training_log_csv": str(output_dir / "training_log.csv")}
    if main:
        if not resumed_complete:
            (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
        if final_path is not None:
            write_manifest(output_dir, kind="ldm", run=output_dir.name, step=step, final=str(final_path),
                           sha256=sha256_file(final_path), vae_sha256=meta.get("vae_sha256"),
                           vae_checkpoint=cfg.vae_checkpoint, latents_dir=cfg.latents_dir, world=world,
                           global_batch=gbs, n_params_dit=n_params, n_params_encoder_trainable=n_enc,
                           encoder_source=ldm.encoder.source, objective=cfg.objective,
                           terminal_logit_kl=lam, wall_seconds=summary["wall_seconds"])
    wb.summary({"complete": complete, "n_steps_completed": step})
    wb.finish()
    _p(f"\nDONE  step={step}/{cfg.n_steps}  complete={complete}  wall={summary['wall_seconds']:.1f}s", flush=True)
    return summary


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--run-name", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--latents-dir", default=None)
    p.add_argument("--vae-checkpoint", default=None)
    p.add_argument("--data-source", choices=["stream", "static"], default=None)
    p.add_argument("--z-source", choices=["mu", "sample"], default=None)
    p.add_argument("--train-half", choices=["all", "A", "B"], default=None)
    p.add_argument("--max-train-rows", type=int, default=None)
    p.add_argument("--condition-preset", choices=sorted(CONDITION_PRESETS), default="default")
    p.add_argument("--self-attn-mask", choices=["full", "diag"], default=None)
    p.add_argument("--n-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None, help="PER RANK (global = × world under torchrun)")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--val-max-positions", type=int, default=None)
    p.add_argument("--checkpoint-every-steps", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", default=None, help="checkpoint path, or 'auto' (latest in the run dir)")
    p.add_argument("--max-wall-minutes", type=float, default=None)
    p.add_argument("--wandb-project", default=None, help="'none' disables")
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--inflight-every-steps", type=int, default=None,
                   help="scale-1: in-flight m-curve eval cadence (default: ldm.training.inflight_every_steps, 0 = off)")
    p.add_argument("--precision", choices=PRECISIONS, default=None,
                   help="scale-1: train-forward precision (default: ldm.training.precision, else fp32)")
    p.add_argument("--objective", choices=["flow", "regress"], default=None,
                   help="scale-2: rectified flow, or the deterministic μ-regression baseline (default: ldm.objective)")
    p.add_argument("--lr-schedule", choices=LR_SCHEDULES, default=None,
                   help="scale-2: constant | cosine (default: ldm.training.lr_schedule)")
    p.add_argument("--dit-size", choices=sorted(DIT_SIZES), default=None,
                   help="scale-2: DiT preset (S = rev-8 default, B = 768-d / 12 heads, L = 24 layers / 1024-d / 16 heads); overrides ldm.dit dims")
    p.add_argument("--terminal-logit-kl", type=float, default=None,
                   help="scale-2: λ of the decode-through-head KL (overrides ldm.loss_weights; 0 = off, e.g. regress)")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    raw = load_config(args.config)
    wandb_project = args.wandb_project if args.wandb_project is not None else raw.get("logging", {}).get("wandb_project")
    cfg = LDMTrainConfig.from_raw(
        raw, latents_dir=args.latents_dir, vae_checkpoint=args.vae_checkpoint, data_source=args.data_source,
        z_source=args.z_source, train_half=args.train_half, max_train_rows=args.max_train_rows,
        n_steps=args.n_steps, batch_size=args.batch_size, lr=args.lr, ema_decay=args.ema_decay,
        val_every_steps=args.val_every_steps, val_max_positions=args.val_max_positions,
        checkpoint_every_steps=args.checkpoint_every_steps, log_every=args.log_every, seed=args.seed,
        max_wall_seconds=args.max_wall_minutes * 60 if args.max_wall_minutes else None,
        wandb_project=None if not wandb_project or str(wandb_project).lower() == "none" else wandb_project,
        wandb_entity=args.wandb_entity or raw.get("logging", {}).get("wandb_entity"), precision=args.precision,
        inflight_every_steps=args.inflight_every_steps, objective=args.objective, lr_schedule=args.lr_schedule,
    )
    if args.dit_size:
        cfg.dit = {**cfg.dit, **DIT_SIZES[args.dit_size]}
    if args.terminal_logit_kl is not None:
        cfg.loss_weights = {**(cfg.loss_weights or {}), "terminal_logit_kl": args.terminal_logit_kl}
    cfg.condition = {**cfg.condition, **CONDITION_PRESETS[args.condition_preset]}
    if args.self_attn_mask:
        cfg.dit = {**cfg.dit, "self_attn_mask": args.self_attn_mask}
    if cfg.data_source == "stream":
        from specdec_af.data.stream import stream_cfg_from
        cfg.stream = stream_cfg_from(raw)
    from specdec_af.models.family import assert_family
    assert_family(raw.get("model", {}).get("family"))
    check_wandb_login(cfg.wandb_project, bool(raw.get("logging", {}).get("require_wandb", False)))
    cache_dir = Path(args.cache_dir or expand_env(raw["paths"]["cache_dir"]))
    out_dir = Path(expand_env(raw["paths"]["output_dir"])) / "ldm" / args.run_name
    rank, world, local = D.init_distributed("nccl" if torch.cuda.is_available() and not args.cpu else "gloo")
    try:
        device = (torch.device("cuda", local) if world > 1 and torch.cuda.is_available() and not args.cpu
                  else pick_device(force_cpu=args.cpu))
        _p(f"device={device.type}  world={world}  run={args.run_name}  out={out_dir}\ncache_dir={cache_dir}\n"
           f"latents={cfg.latents_dir}\nvae={cfg.vae_checkpoint}", flush=True)
        summary = train_ldm(cfg, cache_dir, out_dir, device=device, resume_from=args.resume)
    finally:
        D.cleanup()
    return 0 if summary["complete"] or summary["n_steps_completed"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
