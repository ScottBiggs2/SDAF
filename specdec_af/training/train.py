"""Training loop for the trace VAE (``E(chunk) → z``, ``D(z, block_id) → chunk``).

Each item is one (position, block) chunk; the block index is the decoder's
only condition. Train data comes from cache v2 (memory-mapped shards via
:class:`TraceShardDataset`) or the live stream (below); the fixed val set is
the first ``val_positions`` positions of the pinned val shards. ``ChunkNorm``
stats are loaded frozen from the cache and stored in every checkpoint.

Loss = ``recon_loss(mode) + beta_t * KL`` where ``beta_t`` linearly anneals
0 → ``beta_max`` over ``beta_anneal_steps`` optimizer steps (rev-7) or, if
that is unset, ``beta_anneal_epochs`` epochs.

``--mode`` pins ``vae.decoder_output_space`` and the loss assembly (option_d
= raw output, the default; option_4 = normalized output). The mode is stamped
into every checkpoint so eval routes correctly without re-specifying.

rev-7 ``--resume PATH|auto``: periodic and final checkpoints carry the full
training state (optimizer, LR scheduler, epoch + position in epoch, RNG
states, val history). Data order is a pure function of ``(seed, epoch)``
(independent of ``num_workers``) so a resumed run continues exactly where the
interrupted run stopped. ``auto``
picks ``final.pt`` or the latest ``step_*.pt`` in the run's checkpoint dir
(fresh start if none) — use it for chained sbatch jobs under the 8h limit.

rev-8 ``--data-source stream``: train batches are generated on the fly by a
frozen GPT-2 on the training GPU (:mod:`specdec_af.data.stream`; fresh
positions every pass, val/ChunkNorm still from the cache). Requires
``--n-steps`` and ``--beta-anneal-steps``; ``epoch`` in logs/checkpoints is
then the producer chunk index.

Llama port (DDP / checkpoint policy / v3 VAE), all opt-in so the GPT-2 path is unchanged:

  - ``torchrun --nproc_per_node=8 -m specdec_af.training.train ...``: one DDP replica + one producer per rank
    (rank r takes chunks c ≡ r mod world); ``batch_size`` is **per rank**, global batch = × world; rank 0 alone
    writes checkpoints / W&B / in-flight evals; wall-budget and checkpoint decisions are made on rank 0 and
    broadcast; reparameterization noise comes from a per-rank generator re-seeded from ``(seed, rank, step)``
    (resume-exact). ``world == 1`` is the original single-process path.
  - ``training.checkpoint: {every_minutes, keep_last, milestone_fracs}`` switches to
    :class:`~specdec_af.utils.ckpt_policy.CheckpointPolicy` (rotating resume checkpoints, weights-only
    milestones, ``final.pt``, ``manifest.json``); resume refuses on world-size / stream-geometry mismatch.
  - ``--chunknorm-fit``: fit ChunkNorm from the live producer (no disk cache) and exit.

rev-7 ``--wandb-project``: optional Weights & Biases logging (train losses,
β, lr, grad norm, per-block diagnostics, val metrics, final summary). The
wandb run id is stored in ``wandb_run_id.txt`` in the run dir, so resumed /
chained jobs continue the *same* wandb run. wandb failures warn and never
stop training.

Outputs under ``${output_dir}/train/{run_name}/``:
  - ``training_log.csv``  — per-log-step row with per-block metrics
  - ``checkpoints/step_NNNNNN.pt`` — periodic checkpoints (resumable; 8 digits and rotated under the policy)
  - ``milestones/step_NNNNNNNN.pt`` — weights-only milestones (policy mode)
  - ``checkpoints/final.pt`` — final checkpoint (resumable)
  - ``training_summary.json`` — final-state summary

Usage::

    # Local smoke:
    python -m specdec_af.training.train --config configs/default.yaml \\
        --mode option_4 --run-name smoke --n-steps 100 --batch-size 64

    # HPC production (step-budgeted, resumable):
    python -m specdec_af.training.train --config configs/default.yaml \\
        --mode option_4 --run-name rev7A_opt4 --n-steps 60000 \\
        --beta-anneal-steps 24000 --resume auto
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import random
import time
import uuid
import contextlib
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from specdec_af.data.dataset import make_trace_split
from specdec_af.models.chunk_index import D_CHUNK, N_LAYERS_DEFAULT, TERMINAL_BLOCK
from specdec_af.models.chunk_norm import ChunkNorm
from specdec_af.models.family import SPEC, assert_family
from specdec_af.models.vae import TraceVAE
from specdec_af.training.checkpoint import load_vae_checkpoint, save_vae_checkpoint
from specdec_af.training.elastic import normalized_cursor, resolve_batches, resume_cursor
from specdec_af.training.schedule import make_anytime, LR_SCHEDULES, make_scheduler
from specdec_af.utils import dist as dist_utils
from specdec_af.utils.ckpt_policy import (
    CheckpointPolicy, ResumeMismatchError, list_step_files, validate_resume, write_manifest,
)
from specdec_af.utils.config import expand_env, git_info, load_config, pick_device  # noqa: F401 (re-exported)
from specdec_af.utils.precision import PRECISIONS, autocast
from specdec_af.training.losses import (
    Mode,
    chunk_recon_loss,
    kl_divergence,
    resolve_loss_weights,
    terminal_logit_kl,
    per_block_diagnostics,
    per_slot_recon,
    unnormalized_terminal_mse,
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def beta_schedule(step: int, beta_max: float, anneal_steps: int) -> float:
    """Linear anneal 0 → beta_max over ``anneal_steps`` optimizer steps."""
    if anneal_steps <= 0:
        return float(beta_max)
    progress = step / anneal_steps
    return float(min(beta_max, beta_max * progress))


def _capture_rng() -> dict:
    """RNG states in a ``weights_only``-loadable form (tensors / lists / ints)."""
    np_state = np.random.get_state()
    out = {
        "torch": torch.get_rng_state(),
        "numpy": {
            "keys": torch.from_numpy(np_state[1].astype(np.int64)),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "python": list(random.getstate()[1]),
    }
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _restore_rng(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    n = state["numpy"]
    np.random.set_state((
        "MT19937", n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["cached_gaussian"],
    ))
    random.setstate((3, tuple(state["python"]), None))
    if "cuda" in state and torch.cuda.is_available():
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            print(f"  WARN: cuda RNG device-count mismatch ({len(state['cuda'])} saved vs "
                  f"{torch.cuda.device_count()} now); cuda RNG not restored", flush=True)


def find_resume_checkpoint(ckpt_dir: Path) -> Path | None:
    """``final.pt`` if present, else the highest ``step_*.pt`` (by step number: 6- and 8-digit names
    mix across the policy switch), else None."""
    final = ckpt_dir / "final.pt"
    if final.exists():
        return final
    steps = list_step_files(ckpt_dir)
    return steps[-1] if steps else None


# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------

def _csv_fields(n_layers: int) -> list[str]:
    base = ["step", "epoch", "beta", "lr", "recon_loss", "kl_loss", "total_loss"]
    per_block = []
    for prefix in ("recon", "kl", "mu_norm", "logvar_mean"):
        per_block += [f"{prefix}_b{b}" for b in range(n_layers)]
    return base + per_block


def _row_from(step: int, epoch: int, beta: float, lr: float,
              recon: float, kl: float, total: float,
              diag: dict[str, torch.Tensor], n_layers: int) -> dict:
    row = {
        "step": step, "epoch": epoch, "beta": beta, "lr": lr,
        "recon_loss": recon, "kl_loss": kl, "total_loss": total,
    }
    for prefix in ("recon", "kl", "mu_norm", "logvar_mean"):
        for b in range(n_layers):
            v = diag[prefix][b].item()
            row[f"{prefix}_b{b}"] = v
    return row


class CSVLogger:
    """Streaming CSV writer; appends rows; flushes after each.

    rev-7: with ``resume_step`` set, keeps existing rows with ``step <
    resume_step`` (drops rows an interrupted job logged past its last
    checkpoint) and appends from there.
    """

    def __init__(self, path: Path, fieldnames: list[str], resume_step: int | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        kept: list[dict] = []
        if resume_step is not None and self.path.exists():
            with open(self.path, newline="") as fh:
                kept = [r for r in csv.DictReader(fh) if int(r["step"]) < resume_step]
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=fieldnames)
        self._writer.writeheader()
        for r in kept:
            self._writer.writerow(r)
        self._fh.flush()

    def log(self, row: dict) -> None:
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


class WandbLogger:
    """Thin optional wrapper around ``wandb``; every call is a no-op when disabled.

    Resume-aware: the run id lives in ``<run_dir>/wandb_run_id.txt`` and is
    reused with ``resume="allow"``, so a resumed job appends to the same run.
    (Steps an interrupted job logged past its last checkpoint are re-logged
    after resume; wandb drops the duplicates with a warning.)
    """

    def __init__(self, project: str | None, *, run_dir: Path, run_name: str,
                 config: dict, entity: str | None = None, group: str | None = None,
                 job_type: str | None = None, tags: list[str] | None = None, require: bool = False) -> None:
        """Scale-1: ``group`` / ``job_type`` / ``tags`` default to ``WANDB_RUN_GROUP`` /
        ``WANDB_JOB_TYPE`` / ``WANDB_TAGS`` (comma-separated), which the sbatch scripts set;
        the git commit and dirty state are added to the config.

        ``require`` (config ``logging.require_wandb``): a missing project, a missing login in online mode
        (``WANDB_MODE`` not offline/disabled, no ``WANDB_API_KEY`` / netrc entry) or any init failure raises
        at startup instead of silently disabling logging (the scale-1 failure mode)."""
        self.run = None
        self._wandb = None
        self._last_alert: dict[str, float] = {}
        if require:
            self._check_required(project)
        if not project:
            return
        try:
            import wandb  # lazy: optional dependency
            self._wandb = wandb
            id_path = run_dir / "wandb_run_id.txt"
            # Own id generation: wandb.util.generate_id was removed in wandb 0.30.
            run_id = id_path.read_text().strip() if id_path.exists() else uuid.uuid4().hex[:12]
            env_tags = [t for t in os.environ.get("WANDB_TAGS", "").split(",") if t]
            self.run = wandb.init(
                project=project, entity=entity or None, name=run_name, id=run_id,
                resume="allow", config={**config, **git_info()}, dir=os.environ.get("WANDB_DIR") or str(run_dir),
                group=group or os.environ.get("WANDB_RUN_GROUP") or None,
                job_type=job_type or os.environ.get("WANDB_JOB_TYPE") or None,
                tags=tags if tags is not None else (env_tags or None),
            )
            id_path.write_text(run_id)
            if getattr(self.run, "url", None):
                (run_dir / "wandb_url.txt").write_text(self.run.url)  # scale-1: the dossier links runs
            print(f"wandb: logging to {getattr(self.run, 'url', None) or project} (id={run_id})", flush=True)
        except Exception as e:  # never let logging kill a multi-hour job (unless the run requires it)
            if require:
                raise RuntimeError(f"logging.require_wandb is set but wandb init failed: {type(e).__name__}: {e}") from e
            print(f"  WARN: wandb disabled ({type(e).__name__}: {e})", flush=True)
            self.run = None

    @staticmethod
    def _check_required(project: str | None) -> None:
        if not project:
            raise RuntimeError("logging.require_wandb is set but no W&B project is configured")
        mode = os.environ.get("WANDB_MODE", "online").lower()
        if mode in ("offline", "dryrun"):
            return
        if mode == "disabled":
            raise RuntimeError("logging.require_wandb is set but WANDB_MODE=disabled")
        from specdec_af.utils.wandb_auth import has_wandb_login
        if has_wandb_login():
            return
        raise RuntimeError("logging.require_wandb is set, WANDB_MODE is not offline and no W&B login was found "
                           "(WANDB_API_KEY or a W&B host in ~/.netrc): run `wandb login` or set WANDB_MODE=offline")

    def alert(self, title: str, text: str, *, min_interval_s: float = 1800.0) -> None:
        """``wandb.alert`` (guarded; at most one per ``title`` per ``min_interval_s``). Never raises."""
        if self.run is None:
            return
        now = time.time()
        if now - self._last_alert.get(title, -1e18) < min_interval_s:
            return
        self._last_alert[title] = now
        try:
            self._wandb.alert(title=title, text=text)
        except Exception as e:
            print(f"  WARN: wandb.alert failed ({type(e).__name__}: {e})", flush=True)

    @classmethod
    def attach(cls, project: str | None, run_dir: Path, *, entity: str | None = None) -> "WandbLogger":
        """Scale-1 post-hoc evals: reopen the training run recorded in ``run_dir/wandb_run_id.txt``
        (no-op logger if there is none), so ``post/*`` lands next to the training curves."""
        run_dir = Path(run_dir)
        if not (run_dir / "wandb_run_id.txt").exists():
            print(f"  WARN: no wandb_run_id.txt in {run_dir}; post-hoc metrics not sent to W&B", flush=True)
            project = None
        return cls(project, run_dir=run_dir, run_name=run_dir.name, config={}, entity=entity)

    @property
    def url(self) -> str | None:
        return getattr(self.run, "url", None) if self.run is not None else None

    def log_media(self, *, step: int | None = None, images: dict[str, Path] | None = None,
                  tables: dict[str, tuple[list[str], list[list]]] | None = None,
                  lines: dict[str, tuple[list, list, str, str]] | None = None) -> None:
        """Images ``{key: png}``, tables ``{key: (columns, rows)}``, line plots
        ``{key: (xs, ys, x_label, y_label)}``; one ``log`` call."""
        if self.run is None:
            return
        try:
            wb = self._wandb
            data = {k: wb.Image(str(p)) for k, p in (images or {}).items() if Path(p).exists()}
            data.update({k: wb.Table(columns=list(c), data=[list(r) for r in rows]) for k, (c, rows) in (tables or {}).items()})
            for k, (xs, ys, xl, yl) in (lines or {}).items():
                t = wb.Table(columns=[xl, yl], data=[[x, y] for x, y in zip(xs, ys)])
                data[k] = wb.plot.line(t, xl, yl, title=k)
            if data:
                self.run.log(data, step=step) if step is not None else self.run.log(data)
        except Exception as e:
            print(f"  WARN: wandb media log failed ({type(e).__name__}: {e})", flush=True)

    def log(self, data: dict, step: int) -> None:
        if self.run is None:
            return
        try:
            self.run.log(data, step=step)
        except Exception as e:
            print(f"  WARN: wandb.log failed ({type(e).__name__}: {e})", flush=True)

    def summary(self, data: dict) -> None:
        if self.run is None:
            return
        try:
            for k, v in data.items():
                self.run.summary[k] = v
        except Exception as e:
            print(f"  WARN: wandb summary failed ({type(e).__name__}: {e})", flush=True)

    def finish(self) -> None:
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:
                pass


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------

@torch.no_grad()
def run_validation(
    vae: TraceVAE,
    chunk_norm: ChunkNorm,
    val_loader: DataLoader,
    *,
    mode: Mode,
    device: torch.device,
    max_batches: int | None = None,
    weights: Tensor | None = None,
    lm_head=None,
) -> dict:
    """Mean recon + KL + unnormalized terminal MSE across val_loader (z = mu). ``val_recon`` is always
    the unweighted loss (comparable across loss-weight configs); with ``weights`` also
    ``val_recon_weighted``, with ``lm_head`` also ``val_logit_kl`` (terminal readout KL)."""
    was_training = vae.training
    vae.eval()

    sums = {"recon": 0.0, "kl": 0.0, "terminal_mse": 0.0, "n_batches": 0, "recon_weighted": 0.0,
            "logit_kl": 0.0, "n_logit": 0}
    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        chunk_raw = batch["chunk_raw"].to(device)
        block_ids = batch["block_id"].to(device)

        chunk_norm_input = chunk_norm.forward_per_item(chunk_raw, block_ids)
        mu, logvar = vae.encode(chunk_norm_input)
        recon = vae.decode(mu, block_ids)  # deterministic for eval
        sums["recon"] += chunk_recon_loss(recon, chunk_raw, block_ids, chunk_norm, mode=mode).item()
        if weights is not None:
            sums["recon_weighted"] += chunk_recon_loss(recon, chunk_raw, block_ids, chunk_norm, mode=mode,
                                                       weights=weights).item()
        if lm_head is not None and (block_ids == TERMINAL_BLOCK).any():
            sums["logit_kl"] += terminal_logit_kl(recon, chunk_raw, block_ids, chunk_norm, lm_head, mode=mode).item()
            sums["n_logit"] += 1
        sums["kl"] += kl_divergence(mu, logvar).item()
        tmse = unnormalized_terminal_mse(recon, chunk_raw, block_ids, chunk_norm, mode=mode).item()
        if tmse == tmse:  # not NaN
            sums["terminal_mse"] += tmse
        sums["n_batches"] += 1

    if was_training:
        vae.train()

    n = max(1, sums["n_batches"])
    out = {
        "val_recon": sums["recon"] / n,
        "val_kl": sums["kl"] / n,
        "val_terminal_mse_unnorm": sums["terminal_mse"] / n,
        "val_n_batches": sums["n_batches"],
    }
    if weights is not None:
        out["val_recon_weighted"] = sums["recon_weighted"] / n
    if lm_head is not None:
        out["val_logit_kl"] = sums["logit_kl"] / max(1, sums["n_logit"])
    return out


# ----------------------------------------------------------------------
# Training core
# ----------------------------------------------------------------------

@dataclass
class TrainConfig:
    mode: Mode
    batch_size: int
    lr: float
    n_epochs: int
    beta_max: float
    beta_anneal_epochs: int
    free_bits: float
    log_every: int
    val_every_steps: int
    checkpoint_every_steps: int
    val_max_batches: int
    n_steps_override: int | None
    seed: int
    num_workers: int
    pin_memory: bool
    grad_clip_norm: float | None  # None or 0 = disabled
    lr_warmup_steps: int  # 0 = no warmup
    beta_anneal_steps: int | None = None  # overrides beta_anneal_epochs when set
    max_wall_seconds: float | None = None  # checkpoint + exit cleanly past this budget
    wandb_project: str | None = None       # None = no wandb logging
    wandb_entity: str | None = None
    shard_buffer: int = 4                  # shards shuffled together per buffer
    val_positions: int | None = 5000       # fixed val set size (positions; × 12 items)
    d_latent: int = 128                    # per-block latent width (vae.d_latent)
    data_source: str = "cache"             # "cache" (cache-v2 shards) | "stream" (live GPT-2, data/stream.py)
    stream: dict | None = None             # stream config (see stream.STREAM_DEFAULTS); data_source="stream"
    precision: str = "fp32"                # scale-1: "bf16" autocasts the train forward (val stays fp32)
    inflight_every_steps: int = 0          # scale-1: VAEInflight cadence (0 = off) → inflight/* + inflight.jsonl
    inflight_positions: int = 2000         # fixed val positions for the in-flight teacher metrics
    ood_cache_dir: str | None = None       # optional OOD cache (e.g. rev-7 WikiText cache_v2) for inflight/ood/*
    loss_weights: dict | None = None       # scale-2: vae.loss_weights {block, slot, normalize, terminal_logit_kl}
    lr_schedule: str = "constant"          # scale-2: "constant" | "cosine" (decay to lr_min_ratio·lr at the last step)
    lr_min_ratio: float = 0.1
    hidden: int = 4096                     # VAE v3: residual-tower width (used when n_res_blocks > 0)
    n_res_blocks: int = 0                  # VAE v3: 0 = legacy 3-layer towers; k > 0 = k residual MLP blocks per tower
    ckpt_policy: dict | None = None        # {every_minutes, keep_last, milestone_fracs}: CheckpointPolicy (None = legacy)
    abort_on_nan: bool = False             # raise (before the optimizer step) on a non-finite gradient norm
    require_wandb: bool = False            # logging.require_wandb: hard-fail at startup if W&B cannot log
    sync_every: int = 10                   # DDP: steps between rank-0 → all broadcasts of wall-clock decisions
    global_batch: int | None = None        # elastic: items per optimizer step over ALL ranks (batch_size is then derived per rank)
    micro_batch: int | None = None         # elastic: items per forward/backward (gradient accumulation unit; default per-rank batch)
    wsd_decay_frac: float = 0.15           # lr_schedule="wsd": decay length as a fraction of n_steps (and of steps-so-far on a trigger)
    wsd_min_decay_steps: int = 1000        # lr_schedule="wsd": minimum decay length when triggered early
    decay_at_step: int | None = None       # lr_schedule="wsd": start the decay at this step (else: file <run_dir>/DECAY_NOW or the nominal end)


def _parse_kv(text: str) -> dict[str, float]:
    """``'0=4,11=4'`` → ``{'0': 4.0, '11': 4.0}``."""
    out = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        k, _, v = part.partition("=")
        if not v:
            raise ValueError(f"expected key=value, got {part!r}")
        out[k.strip()] = float(v)
    return out


def loss_weights_from(base: dict | None, *, block: str | None = None, slot: str | None = None,
                      terminal_logit_kl: float | None = None, normalize: bool | None = None) -> dict | None:
    """``vae.loss_weights`` from the config with CLI overrides (each replaces its key). ``None`` if empty."""
    lw = dict(base or {})
    if block is not None:
        lw["block"] = _parse_kv(block)
    if slot is not None:
        lw["slot"] = _parse_kv(slot)
    if terminal_logit_kl is not None:
        lw["terminal_logit_kl"] = terminal_logit_kl
    if normalize is not None:
        lw["normalize"] = normalize
    return lw or None


def build_vae(mode: Mode, chunk_norm: ChunkNorm, *, device: torch.device, d_latent: int = 128,
              hidden: int = 4096, n_res_blocks: int = 0) -> TraceVAE:
    """Build the trainable VAE; option_d scales the output layer to the raw target σ.
    ``n_res_blocks == 0`` is the legacy tower (``hidden`` unused); ``> 0`` the VAE-v3 residual towers."""
    decoder_output_space = "raw" if mode == "option_d" else "normalized"
    vae = TraceVAE(decoder_output_space=decoder_output_space, d_latent=d_latent,
                   n_blocks=chunk_norm.n_layers, hidden=hidden, n_res_blocks=n_res_blocks).to(device)
    if mode == "option_d":
        vae.init_decoder_out_for_raw_space(chunk_norm.std.to(device))
    return vae


# ----------------------------------------------------------------------
# DDP data path
# ----------------------------------------------------------------------

class _RankStride:
    """Rank shim over a stream consumer that predates ``rank=`` / ``world=``: this rank's "epoch" ``e`` (its own
    chunk counter) is global chunk ``e * world + rank``."""

    def __init__(self, inner, rank: int, world: int) -> None:
        self.inner, self.rank, self.world = inner, int(rank), int(world)

    def set_epoch(self, epoch: int, skip_batches: int = 0) -> None:
        self.inner.set_epoch(int(epoch) * self.world + self.rank, skip_batches)

    def __iter__(self):
        return iter(self.inner)

    def __len__(self) -> int:
        return len(self.inner)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def make_train_stream(producer, *, batch_size: int, seed: int, rank: int = 0, world: int = 1):
    """This rank's ``StreamingTraceBatches``: rank ``r`` of ``w`` takes chunks ``c ≡ r (mod w)``.

    Contract used by the trainer: ``set_epoch(e, skip_batches)`` takes the rank-local chunk counter ``e`` (the
    resume cursor, identical on every rank) and the stream maps it to global chunk ``e * world + rank``. If
    the stream class does not accept ``rank=`` / ``world=`` yet, :class:`_RankStride` does that mapping."""
    from specdec_af.data.stream import StreamingTraceBatches
    params = inspect.signature(StreamingTraceBatches.__init__).parameters
    if "rank" in params and "world" in params:
        return StreamingTraceBatches(producer, batch_size=batch_size, seed=seed, rank=rank, world=world)
    ds = StreamingTraceBatches(producer, batch_size=batch_size, seed=seed)
    return ds if world == 1 else _RankStride(ds, rank, world)


@torch.no_grad()
def fit_chunk_norm_from_producer(producer, *, n_seq: int = 1000, seed: int = 1235, eps: float = 1e-6,
                                 std_floor_rel: float | None = None, batch_seqs: int = 64,
                                 device: torch.device | str = "cpu") -> ChunkNorm:
    """ChunkNorm stats from the live producer (no disk cache): ``n_seq`` train sequences drawn with
    ``rng([seed, 99])`` and positions from the calibration stream (1, as collect_v2's calibration set), traced
    by the frozen teacher and fed to the fp64 parallel-Welford ``ChunkNorm.fit`` in ``batch_seqs`` groups."""
    from specdec_af.data.collect_v2 import sample_positions
    ids = np.random.default_rng([seed, 99]).permutation(producer.plan.train_ids)[:n_seq]
    cn = ChunkNorm(n_layers=N_LAYERS_DEFAULT, eps=eps).to(device)

    def batches():
        for a in range(0, len(ids), batch_seqs):
            sid = ids[a:a + batch_seqs]
            tokens = producer.seqs.seqs(sid)
            pos = np.stack([sample_positions(int(i), seq_len=producer.seqs.seq_len, n_pos=producer.n_pos,
                                             p_min=producer.p_min, seed=seed, stream=1) for i in sid])
            yield producer.traces_for(tokens, pos).float()

    cn.fit(batches(), std_floor_rel=std_floor_rel)
    return cn


def chunk_norm_summary(cn: ChunkNorm) -> dict:
    """Per-block / per-slot std range of a fitted ChunkNorm (the massive-activation audit's first look)."""
    from specdec_af.models.chunk_index import SLOT_OFFSETS
    out: dict = {"eps": cn.eps, "per_slot": {}}
    for name, (s, e) in SLOT_OFFSETS.items():
        act = cn.mask[:, s:e]
        if not act.any():
            continue
        sd = cn.std[:, s:e][act]
        out["per_slot"][name] = {"std_min": float(sd.min()), "std_median": float(sd.median()),
                                 "std_max": float(sd.max()), "n_at_eps_clamp": int((sd <= cn.eps * 1.0001).sum())}
    return out


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def _noise_generator(device: torch.device) -> torch.Generator:
    return torch.Generator(device=device.type if device.type in ("cuda", "cpu") else "cpu")


def _fmt_eta(seconds: float) -> str:
    h, m = divmod(int(seconds) // 60, 60)
    return f"{h}h{m:02d}m"


def train(
    cache_dir: Path,
    output_dir: Path,
    cfg: TrainConfig,
    *,
    device: torch.device,
    val_shards: int | None = None,
    resume_from: Path | str | None = None,
    gpt2=None,
) -> dict:
    """Run the Phase-6 training loop. Returns the final summary dict.

    ``resume_from``: a checkpoint path, ``"auto"`` (latest in this run's
    checkpoint dir, fresh start if none), or None.

    rev-8 ``cfg.data_source == "stream"``: train batches come from
    :class:`~specdec_af.data.stream.StreamingTraceBatches` (live teacher on
    ``device``; ``gpt2`` optionally injects the frozen model). One "epoch" is
    then one producer chunk, so the ``(epoch, batch_in_epoch)`` resume state is
    the stream cursor; ``n_steps_override`` and ``beta_anneal_steps`` are
    required. Val set and ChunkNorm stats still come from ``cache_dir``.

    Distributed (``torchrun``; process group already initialised by the caller, see
    :func:`specdec_af.utils.dist.init_distributed`): ``cfg.batch_size`` is per rank, ``n_steps`` counts
    global optimizer steps, and only rank 0 logs / evaluates / writes files. ``world == 1`` is the
    original path (global RNG for the reparameterization noise, no policy unless ``cfg.ckpt_policy``).
    """
    if cfg.data_source not in ("cache", "stream"):
        raise ValueError(f"data_source={cfg.data_source!r}; expected 'cache' or 'stream'")
    streaming = cfg.data_source == "stream"
    if streaming and (cfg.n_steps_override is None or cfg.beta_anneal_steps is None):
        raise ValueError("data_source='stream' has no epochs: set n_steps and beta_anneal_steps")
    rank, world = dist_utils.rank(), dist_utils.world_size()
    is_main = rank == 0
    if world > 1 and not streaming:
        raise ValueError("DDP training needs data_source='stream' (rank-strided chunks)")
    say = (lambda *a, **k: print(*a, **k)) if is_main else (lambda *a, **k: None)  # noqa: E731
    # Elastic batch plan: with cfg.global_batch the per-rank batch is global / world and the step accumulates
    # per_rank / micro_batch micro-batches; without it cfg.batch_size is per rank exactly as before.
    plan = resolve_batches(batch_size=cfg.batch_size, world=world, global_batch=cfg.global_batch,
                           micro_batch=cfg.micro_batch)
    cfg = dataclasses.replace(cfg, batch_size=plan.per_rank)
    say(f"batch plan: global={plan.global_batch}  world={world}  per-rank={plan.per_rank}  micro={plan.micro}  "
        f"accumulate x{plan.n_micro}  elastic={plan.elastic}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    if resume_from == "auto":
        resume_from = find_resume_checkpoint(ckpt_dir)
        say(f"resume=auto → {resume_from or '(none; fresh start)'}", flush=True)
    resume_path = Path(resume_from) if resume_from else None

    torch.manual_seed(cfg.seed)

    # Data. The dataset's per-epoch batch plan is a pure function of
    # (seed, epoch); the loaders' generators are isolated from the global RNG
    # so iterator creation never perturbs the model's RNG stream.
    train_ds, val_ds = make_trace_split(
        cache_dir, batch_size=cfg.batch_size, seed=cfg.seed, val_shards=val_shards,
        val_positions=cfg.val_positions, shard_buffer=cfg.shard_buffer,
    )
    if streaming:
        from specdec_af.data.stream import build_producer
        producer = build_producer(cfg.stream or {}, cache_dir, device=device, val_shards=val_shards,
                                  gpt2=gpt2)
        train_ds = make_train_stream(producer, batch_size=cfg.batch_size,
                                     seed=int((cfg.stream or {}).get("seed", 1236)), rank=rank, world=world)
        train_loader = train_ds  # batches are built on `device`; no DataLoader
        torch.manual_seed(cfg.seed)  # teacher loading may draw from the RNG; keep VAE init as in cache mode
        say(f"stream: {len(producer.plan.train_ids)} train sequences "
            f"(excluding val {producer.plan.exclude}), {producer.plan.chunks_per_pass} chunks/pass "
            f"of {producer.plan.seqs_per_chunk} sequences × {producer.n_pos} positions"
            + (f"; world={world} (rank r takes chunks c ≡ r mod {world})" if world > 1 else ""), flush=True)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=None, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
            generator=torch.Generator().manual_seed(cfg.seed),
        )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    steps_per_epoch = train_ds.batches_per_epoch
    global_batch = cfg.batch_size * world
    say(f"train shards: {len(train_ds.shards_loaded)}  val shards: {val_ds.shards_loaded}", flush=True)
    say(f"steps/epoch={steps_per_epoch}  train items={train_ds.n_items}  "
        f"val positions={val_ds.n_positions}  per-rank batch={cfg.batch_size}  global batch={global_batch}", flush=True)

    # ChunkNorm (frozen — loaded from Phase-3 stats)
    stats_path = cache_dir / "chunk_norm_stats.pt"
    chunk_norm = ChunkNorm(n_layers=N_LAYERS_DEFAULT)
    chunk_norm.load_state_dict(torch.load(stats_path, map_location="cpu", weights_only=True))
    chunk_norm = chunk_norm.to(device)

    vae = build_vae(cfg.mode, chunk_norm, device=device, d_latent=cfg.d_latent, hidden=cfg.hidden,
                    n_res_blocks=cfg.n_res_blocks)
    trainable = [p for p in vae.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    n_dec = sum(p.numel() for p in vae.decoder.parameters())
    say(f"trainable params: {n_params:,}  (decoder {n_dec:,})  arch={vae.arch}  "
        f"fwd+bwd ≈ {vae.flops_per_item()['fwd_bwd'] / 1e9:.2f} GFLOP/item", flush=True)

    model = vae  # what the loop calls; the DDP wrapper when world > 1 (``vae`` stays the raw module)
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(vae, device_ids=[device.index if device.index is not None else torch.cuda.current_device()]
                    if device.type == "cuda" else None)
    noise_gen = _noise_generator(device) if world > 1 else None

    opt = torch.optim.Adam(trainable, lr=cfg.lr)

    # Loss weights (scale-2): None = the unweighted rev-7 loss.
    loss_w, loss_w_summary = resolve_loss_weights(cfg.loss_weights, N_LAYERS_DEFAULT)
    if loss_w is not None:
        loss_w = loss_w.to(device)
    lam = loss_w_summary["terminal_logit_kl"]
    say(f"loss weights: block={loss_w_summary['block']}  slot={loss_w_summary['slot']}  "
        f"norm_factor={loss_w_summary['norm_factor']:.4g}  terminal_logit_kl={lam}", flush=True)

    # Step budget + β ramp length (rev-7: in optimizer steps).
    total_steps_uncapped = steps_per_epoch * cfg.n_epochs
    total_steps = min(total_steps_uncapped, cfg.n_steps_override) if cfg.n_steps_override else total_steps_uncapped
    if streaming:
        total_steps = int(cfg.n_steps_override)
    anneal_steps = (cfg.beta_anneal_steps if cfg.beta_anneal_steps is not None
                    else steps_per_epoch * cfg.beta_anneal_epochs)
    say(f"total steps: {total_steps}  ({cfg.n_epochs} epochs × {steps_per_epoch} steps; "
        f"override={cfg.n_steps_override})  beta_anneal_steps={anneal_steps}", flush=True)
    # Linear warmup, then constant or cosine decay (scale-2) over the step budget.
    wsd = None
    if cfg.lr_schedule == "wsd":
        scheduler, wsd = make_anytime(opt, warmup=cfg.lr_warmup_steps, total=total_steps, min_ratio=cfg.lr_min_ratio,
                                      decay_frac=cfg.wsd_decay_frac, min_decay_steps=cfg.wsd_min_decay_steps)
        say(f"lr schedule: warmup-stable-decay, decay starts at step {wsd.decay_start} "
            f"(length {wsd.decay_steps}) unless triggered earlier (file {output_dir / 'DECAY_NOW'} or decay_at_step)", flush=True)
    else:
        scheduler = make_scheduler(opt, warmup=cfg.lr_warmup_steps, total=total_steps, schedule=cfg.lr_schedule,
                                   min_ratio=cfg.lr_min_ratio)
    nominal_total_steps = total_steps   # the checkpoint policy's milestone fractions are keyed to the nominal budget

    # Checkpoint policy (opt-in): rotating resume checkpoints, weights-only milestones, manifest.
    policy = None
    if cfg.ckpt_policy is not None:
        pc = dict(cfg.ckpt_policy)
        policy = CheckpointPolicy(output_dir, total_steps=total_steps, keep_last=int(pc.get("keep_last", 3)),
                                  every_minutes=float(pc.get("every_minutes", 30)),
                                  milestone_fracs=tuple(pc.get("milestone_fracs", (0.01, 0.1, 0.2, 0.3, 0.4, 0.5,
                                                                                    0.6, 0.7, 0.8, 0.9, 1.0))))
    geometry = {"world": world, "family": SPEC.name, "per_rank_batch": cfg.batch_size, "d_chunk": D_CHUNK,
                "n_pos": producer.n_pos if streaming else None,
                "seqs_per_chunk": producer.plan.seqs_per_chunk if streaming else None,
                "global_batch": plan.global_batch if plan.elastic else None,
                "micro_batch": plan.micro if plan.elastic else None,
                "steps_per_epoch": steps_per_epoch, "chunks_per_epoch_per_rank": 1, "chunk_offset": 0}
    chunk_offset = 0

    # State (fresh or resumed). ``step`` counts completed (global) optimizer steps.
    step = 0
    epoch = 0
    batch_in_epoch = 0
    val_history: list[dict] = []
    prior_wall = 0.0
    if resume_path is not None:
        loaded = load_vae_checkpoint(resume_path, device=device)
        ts = loaded["train_state"]
        if ts is None:
            raise ValueError(f"{resume_path} has no train_state; cannot resume from it")
        if loaded["mode"] != cfg.mode:
            raise ValueError(f"resume mode mismatch: ckpt={loaded['mode']} cfg={cfg.mode}")
        ck_src = loaded["training_config"].get("data_source", "cache")
        if ck_src != cfg.data_source:
            raise ValueError(f"resume data_source mismatch: ckpt={ck_src} cfg={cfg.data_source}")
        ck_lw = loaded["training_config"].get("loss_weights")
        if ck_lw != cfg.loss_weights:
            raise ValueError(f"resume loss_weights mismatch: ckpt={ck_lw} cfg={cfg.loss_weights}")
        elastic_keys = ("n_pos", "seqs_per_chunk", "family", "global_batch", "micro_batch")
        validate_resume(ts.get("geometry"), geometry, **({"keys": elastic_keys} if plan.elastic else {}))
        if loaded["vae"].arch != vae.arch or loaded["vae"].d_latent != vae.d_latent:
            raise ValueError(f"resume architecture mismatch: ckpt={loaded['vae'].arch} cfg={vae.arch}")
        vae.load_state_dict(loaded["vae"].state_dict())
        opt.load_state_dict(ts["optimizer"])
        if scheduler is not None and ts.get("scheduler") is not None:
            scheduler.load_state_dict(ts["scheduler"])
        step = loaded["step"]
        cur = resume_cursor(ts.get("geometry"), saved_epoch=int(ts["epoch"]), saved_batch_in_epoch=int(ts["batch_in_epoch"]),
                            cur_world=world, cur_per_rank=cfg.batch_size, cur_steps_per_epoch=steps_per_epoch)
        epoch, batch_in_epoch, chunk_offset = cur["epoch"], cur["batch_in_epoch"], cur["chunk_offset"]
        if not cur["exact"]:
            sg = ts.get("geometry") or {}
            say(f"ELASTIC resume: checkpoint world={sg.get('world')} per-rank={sg.get('per_rank_batch')} -> world={world} "
                f"per-rank={cfg.batch_size}; data stream continues at global chunk {chunk_offset} (none repeated or skipped)",
                flush=True)
        geometry["chunk_offset"] = chunk_offset
        if wsd is not None and ts.get("wsd") is not None:
            wsd.load_state_dict(ts["wsd"])
            total_steps = wsd.total
        val_history = list(ts.get("val_history", []))
        prior_wall = float(ts.get("wall_seconds", 0.0))
        _restore_rng(ts["rng"])
        say(f"resumed from {resume_path}: step={step} epoch={epoch} "
            f"batch_in_epoch={batch_in_epoch}", flush=True)
    vae.train()
    if chunk_offset:
        if not hasattr(train_ds, "chunk_offset") or isinstance(train_ds, _RankStride):
            raise ValueError("elastic resume with a data offset needs the rank-aware StreamingTraceBatches")
        train_ds.chunk_offset = chunk_offset
    want_save = want_stop = False   # sticky wall-clock requests, acted on at the next round boundary

    def _train_state() -> dict:
        ep_s, bi_s = normalized_cursor(epoch, batch_in_epoch, steps_per_epoch)   # a just-finished round counts as the next epoch
        return {
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "wsd": wsd.state_dict() if wsd is not None else None,
            "epoch": ep_s,
            "batch_in_epoch": bi_s,
            "rng": _capture_rng(),
            "val_history": val_history,
            "wall_seconds": prior_wall + (time.time() - t0),
            "geometry": geometry,
        }

    def _save(path: Path, *, weights_only: bool = False) -> None:
        if not is_main:
            return
        save_vae_checkpoint(
            path, vae=vae, chunk_norm=chunk_norm, mode=cfg.mode, step=step,
            training_config=cfg.__dict__, train_state=None if weights_only else _train_state(),
        )

    def _save_resume() -> Path:
        path = policy.resume_path(step) if policy is not None else ckpt_dir / f"step_{step:06d}.pt"
        _save(path)
        if policy is not None and is_main:
            policy.mark_saved(step, time.time())
            policy.rotate()
        return path

    def _milestones() -> None:
        if policy is None or not is_main:
            return
        for frac, path in policy.milestones_due(step):
            _save(path, weights_only=True)
            say(f"    [milestone {frac:g} @ step {step}] → {path}", flush=True)

    def _decay_request(at_step: int):
        """None = no request; else the decay length (0 = default). Source: cfg.decay_at_step, or file <run_dir>/DECAY_NOW
        (optionally containing the decay length in steps). Evaluated on rank 0 and broadcast."""
        if cfg.decay_at_step is not None and at_step >= cfg.decay_at_step:
            return 0
        f = output_dir / "DECAY_NOW"
        if f.exists():
            try:
                return max(0, int(f.read_text().strip() or 0))
            except ValueError:
                return 0
        return None

    class _NullCSV:
        def log(self, row): pass
        def close(self): pass

    csv_fields = _csv_fields(N_LAYERS_DEFAULT)
    csv_logger = (CSVLogger(output_dir / "training_log.csv", csv_fields,
                            resume_step=step if resume_path is not None else None) if is_main else _NullCSV())

    wb = WandbLogger(cfg.wandb_project if is_main else None, entity=cfg.wandb_entity, run_dir=output_dir,
                     run_name=output_dir.name, require=cfg.require_wandb and is_main,
                     config={**cfg.__dict__, "steps_per_epoch": steps_per_epoch,
                             "total_steps": total_steps, "beta_anneal_steps_eff": anneal_steps,
                             "n_params": n_params, "train_items": train_ds.n_items,
                             "val_positions": val_ds.n_positions, "cache_dir": str(cache_dir),
                             "loss_weights_resolved": loss_w_summary, "world": world,
                             "global_batch": global_batch, "family": SPEC.name, "vae_arch": vae.arch})

    lm_head = None
    if (cfg.inflight_every_steps > 0 and is_main) or lam > 0:
        if streaming:
            lm_head = producer.model.lm_head
        else:
            from specdec_af.training.overfit_sweep import load_lm_head_only
            lm_head = load_lm_head_only(device=device)
        for p in lm_head.parameters():
            p.requires_grad_(False)
    inflight = None
    if cfg.inflight_every_steps > 0 and is_main:
        from specdec_af.inflight import VAEInflight
        inflight = VAEInflight(cache_dir, lm_head=lm_head, mode=cfg.mode, device=device, free_bits=cfg.free_bits,
                               n_positions=cfg.inflight_positions, val_shards=val_shards,
                               ood_cache_dir=cfg.ood_cache_dir)

    def _inflight() -> None:
        from specdec_af.inflight import append_jsonl, save_inflight_figure
        t_e = time.time()
        m = inflight(vae, chunk_norm)
        m["seconds"] = time.time() - t_e
        append_jsonl(output_dir / "inflight.jsonl", {"step": step, **m})
        wb.log({f"inflight/{k}": v for k, v in m.items()}, step=step - 1)
        fig = save_inflight_figure(m, output_dir / "inflight_figs" / f"step_{step:08d}.png", step=step)
        if fig is not None:
            wb.log_media(step=step - 1, images={"inflight/figure": fig})
        say(f"    [inflight @ step {step}] top1={m['val/top1_agreement']:.4f}  kl_total={m['latent/kl_total']:.1f}  "
            f"floor_dims={m['latent/dims_at_free_bits_floor']}  ({m['seconds']:.0f}s)", flush=True)

    t0 = time.time()
    out_of_time = False
    resumed_complete = step >= total_steps
    pos_per_step = global_batch / N_LAYERS_DEFAULT
    # throughput window (reset after anything that is not a plain train step) + step-rate history
    win_t, win_step, win_disturbed = time.perf_counter(), step, True
    rate_hist: list[float] = []
    nan_seen = False

    while step < total_steps and not out_of_time:
        train_ds.set_epoch(epoch, skip_batches=batch_in_epoch)
        for batch in train_loader:
            idx = step  # 0-based index of this optimizer step (CSV "step" column)

            chunk_raw_full = batch["chunk_raw"].to(device, non_blocking=cfg.pin_memory)
            block_ids_full = batch["block_id"].to(device, non_blocking=cfg.pin_memory)
            beta = beta_schedule(idx, cfg.beta_max, anneal_steps)
            opt.zero_grad(set_to_none=True)
            acc_recon = acc_kl = acc_loss = acc_lkl = None
            for mb in range(plan.n_micro):
                if plan.n_micro > 1:
                    sl = slice(mb * plan.micro, (mb + 1) * plan.micro)
                    chunk_raw, block_ids = chunk_raw_full[sl], block_ids_full[sl]
                else:
                    chunk_raw, block_ids = chunk_raw_full, block_ids_full
                if noise_gen is not None:  # per-rank noise, a pure function of (seed, rank, step[, micro]): resume-exact
                    noise_gen.manual_seed((cfg.seed * 1_000_003 + rank) * 1_000_000_007 + idx * plan.n_micro + mb)
                # DDP: all-reduce only on the last micro-batch (no_sync accumulates local grads)
                sync_ctx = model.no_sync() if (world > 1 and mb < plan.n_micro - 1) else contextlib.nullcontext()
                with sync_ctx:
                    with autocast(cfg.precision, device):
                        chunk_norm_input = chunk_norm.forward_per_item(chunk_raw, block_ids)
                        out = model(chunk_norm_input, block_ids) if noise_gen is None else \
                            model(chunk_norm_input, block_ids, generator=noise_gen)
                    out = {k: v.float() for k, v in out.items()}

                    recon_loss = chunk_recon_loss(out["recon"], chunk_raw, block_ids, chunk_norm, mode=cfg.mode,
                                                  weights=loss_w)
                    kl = kl_divergence(out["mu"], out["logvar"], free_bits=cfg.free_bits)
                    loss = recon_loss + beta * kl
                    logit_kl = None
                    if lam > 0:
                        logit_kl = terminal_logit_kl(out["recon"], chunk_raw, block_ids, chunk_norm, lm_head, mode=cfg.mode)
                        loss = loss + lam * logit_kl
                    (loss / plan.n_micro if plan.n_micro > 1 else loss).backward()  # DDP: gradients are all-reduced here
                if plan.n_micro > 1:   # running means for logging
                    acc_recon = recon_loss.detach() if acc_recon is None else acc_recon + recon_loss.detach()
                    acc_kl = kl.detach() if acc_kl is None else acc_kl + kl.detach()
                    acc_loss = loss.detach() if acc_loss is None else acc_loss + loss.detach()
                    if logit_kl is not None:
                        acc_lkl = logit_kl.detach() if acc_lkl is None else acc_lkl + logit_kl.detach()
            if plan.n_micro > 1:
                recon_loss, kl, loss = acc_recon / plan.n_micro, acc_kl / plan.n_micro, acc_loss / plan.n_micro
                logit_kl = acc_lkl / plan.n_micro if acc_lkl is not None else None
            grad_norm = None
            if cfg.grad_clip_norm is not None and cfg.grad_clip_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=cfg.grad_clip_norm)
            logging_now = idx % cfg.log_every == 0 or step + 1 == total_steps
            if grad_norm is not None and (cfg.abort_on_nan or logging_now) and not bool(torch.isfinite(grad_norm)):
                # grad_norm is post-all-reduce, so every rank takes this branch together.
                wb.alert("NaN/inf gradient", f"{output_dir.name}: non-finite grad norm at step {idx}")
                if cfg.abort_on_nan:
                    wb.finish()
                    raise FloatingPointError(f"non-finite gradient norm at step {idx}; "
                                             f"weights untouched, resume from the last checkpoint")
                nan_seen = True
            opt.step()
            if scheduler is not None:
                scheduler.step()
            step += 1
            batch_in_epoch += 1

            if logging_now:
                with torch.no_grad():
                    diag = per_block_diagnostics(
                        out["recon"], chunk_raw, block_ids, chunk_norm,
                        out["mu"], out["logvar"], mode=cfg.mode,
                    )
                    red = [recon_loss.detach(), kl.detach(), loss.detach()] + ([logit_kl.detach()] if logit_kl is not None else [])
                    red = dist_utils.all_reduce_mean(torch.stack(red).float()).tolist()  # mean over ranks
                recon_m, kl_m, loss_m = red[0], red[1], red[2]
                if not nan_seen and not all(v == v and abs(v) != float("inf") for v in red):
                    nan_seen = True
                    wb.alert("NaN loss", f"{output_dir.name}: non-finite loss at step {idx}")
                # throughput over the window since the last log point
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now_p = time.perf_counter()
                n_win = step - win_step
                step_time = (now_p - win_t) / max(1, n_win)
                rate = n_win * pos_per_step / max(1e-9, now_p - win_t)
                if not win_disturbed and n_win > 0:
                    if len(rate_hist) >= 5 and rate < 0.5 * float(np.median(rate_hist[-20:])):
                        wb.alert("step-rate drop", f"{output_dir.name}: {rate:.0f} positions/s at step {idx} "
                                 f"(recent median {float(np.median(rate_hist[-20:])):.0f})")
                    rate_hist.append(rate)
                ref_rate = float(np.median(rate_hist[-20:])) if rate_hist else rate
                eta_s = (total_steps - step) * pos_per_step / max(1e-9, ref_rate)
                win_t, win_step, win_disturbed = now_p, step, False
                # Effective lr — reflects warmup ramp via the scheduler.
                effective_lr = opt.param_groups[0]["lr"]
                row = _row_from(idx, epoch, beta, effective_lr, recon_m, kl_m, loss_m, diag, N_LAYERS_DEFAULT)
                csv_logger.log(row)
                if is_main:
                    wb_row = {"train/recon": row["recon_loss"], "train/kl": row["kl_loss"],
                              "train/total": row["total_loss"], "train/beta": beta,
                              "train/lr": effective_lr, "train/epoch": epoch,
                              "perf/positions_per_s": rate, "perf/step_time_s": step_time,
                              "perf/eta_hours": eta_s / 3600.0,
                              "progress/positions_seen": step * pos_per_step,
                              "progress/sequences_seen": step * pos_per_step / geometry["n_pos"]
                              if geometry["n_pos"] else float("nan"),
                              "progress/frac": step / total_steps}
                    if device.type == "cuda":
                        wb_row["perf/gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                    if loss_w is not None:  # the CSV's recon_loss is the weighted training loss
                        with torch.no_grad():
                            wb_row["train/recon_unweighted"] = chunk_recon_loss(
                                out["recon"], chunk_raw, block_ids, chunk_norm, mode=cfg.mode).item()
                    with torch.no_grad():
                        for sname, v in per_slot_recon(out["recon"], chunk_raw, block_ids, chunk_norm,
                                                       mode=cfg.mode).items():
                            wb_row[f"recon_slot/{sname}"] = v
                    if logit_kl is not None:
                        wb_row["train/logit_kl"] = red[3]
                    if grad_norm is not None:
                        wb_row["train/grad_norm_preclip"] = float(grad_norm)
                    for pfx in ("recon", "kl", "mu_norm", "logvar_mean"):
                        for b in range(N_LAYERS_DEFAULT):
                            v = row[f"{pfx}_b{b}"]
                            if v == v:  # skip NaN (block absent from batch)
                                wb_row[f"block_{pfx}/b{b:02d}"] = v
                    wb.log(wb_row, step=idx)
                    if idx % (cfg.log_every * 10) == 0:
                        print(
                            f"  step {idx:>6}  epoch {epoch:>3}  beta={beta:.3f}  "
                            f"recon={recon_m:.4g}  kl={kl_m:.4g}"
                            + (f"  {rate:,.0f} pos/s  eta {_fmt_eta(eta_s)}" if world > 1 or policy is not None else ""),
                            flush=True,
                        )

            if is_main and cfg.val_every_steps > 0 and step % cfg.val_every_steps == 0:
                win_disturbed = True
                vmetrics = run_validation(
                    vae, chunk_norm, val_loader,
                    mode=cfg.mode, device=device, max_batches=cfg.val_max_batches,
                    weights=loss_w, lm_head=lm_head if lam > 0 else None,
                )
                vmetrics["step"] = step
                val_history.append(vmetrics)
                wb.log({f"val/{k[4:]}": v for k, v in vmetrics.items() if k.startswith("val_")}, step=step - 1)
                say(
                    f"    [val @ step {step}] recon={vmetrics['val_recon']:.4g}  "
                    f"kl={vmetrics['val_kl']:.4g}  "
                    f"terminal_mse={vmetrics['val_terminal_mse_unnorm']:.4g}",
                    flush=True,
                )
            if inflight is not None and (step % cfg.inflight_every_steps == 0 or step == total_steps):
                win_disturbed = True
                _inflight()

            _milestones()
            if step >= total_steps:
                break
            if cfg.checkpoint_every_steps > 0 and step % cfg.checkpoint_every_steps == 0:
                win_disturbed = True
                _save_resume()

            # Wall-clock decisions (resume-checkpoint cadence, wall budget, decay trigger) are rank 0's; broadcast so
            # every rank leaves the loop on the same step. Saves / stops are DEFERRED to the next round boundary (every
            # rank has just finished its chunk-epoch), which is what makes a resume on a different world size exact.
            if world == 1 or step % cfg.sync_every == 0:
                flags = None
                if is_main:
                    now = time.time()
                    flags = {"save": policy is not None and policy.should_save_resume(step, now),
                             "stop": cfg.max_wall_seconds is not None and now - t0 > cfg.max_wall_seconds,
                             "decay": _decay_request(step) if wsd is not None else None}
                flags = dist_utils.broadcast_object(flags)
                if flags["decay"] is not None and wsd.trigger(step, int(flags["decay"]) or None):
                    total_steps = wsd.total
                    say(f"    [wsd] decay triggered at step {step}: linear to lr x{cfg.lr_min_ratio:g} over "
                        f"{wsd.decay_steps} steps, run ends at step {total_steps}", flush=True)
                want_save = want_save or bool(flags["save"])
                want_stop = want_stop or bool(flags["stop"])
            if (want_save or want_stop) and batch_in_epoch >= steps_per_epoch:   # round boundary
                if want_save:
                    win_disturbed = True
                    _save_resume()
                    want_save = False
                if want_stop:
                    out_of_time = True
                    break
        else:
            # Epoch exhausted (loop not broken) → next epoch from its start.
            epoch += 1
            batch_in_epoch = 0
            continue
        if batch_in_epoch >= steps_per_epoch:
            epoch += 1
            batch_in_epoch = 0

    csv_logger.close()
    if streaming:
        producer.close()  # remove the teacher hooks

    complete = step >= total_steps
    if out_of_time and not complete:
        last = _save_resume()
        say(f"\nWALL BUDGET HIT at step {step}/{total_steps}; checkpointed "
            f"{last} — resume with --resume auto", flush=True)
        final_val = None
    elif resumed_complete:
        say(f"\nresumed checkpoint already at step {step} >= total {total_steps}; nothing to do", flush=True)
        final_val = val_history[-1] if val_history else None
    else:
        _save(ckpt_dir / "final.pt")
        final_val = None
        if is_main:
            final_val = run_validation(
                vae, chunk_norm, val_loader,
                mode=cfg.mode, device=device, max_batches=cfg.val_max_batches,
                weights=loss_w, lm_head=lm_head if lam > 0 else None,
            )
            final_val["step"] = step

    summary = {
        "mode": cfg.mode,
        "loss_weights_resolved": loss_w_summary,
        "complete": complete,
        "n_steps_completed": step,
        "n_steps_total": total_steps,
        "n_params": n_params,
        "n_params_decoder": n_dec,
        "world": world,
        "global_batch": global_batch,
        "positions_seen": step * pos_per_step,
        "vae_arch": vae.arch,
        "wall_seconds": prior_wall + (time.time() - t0),
        "resumed_from": str(resume_path) if resume_path else None,
        "grad_clip_norm": cfg.grad_clip_norm,
        "beta_anneal_steps": anneal_steps,
        "final_val": final_val,
        "val_history": val_history,
        "training_config": cfg.__dict__,
        "training_log_csv": str(output_dir / "training_log.csv"),
        "checkpoint_dir": str(ckpt_dir),
    }
    if is_main and not resumed_complete:
        (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    if is_main and policy is not None:
        write_manifest(output_dir, config=cfg.__dict__, loss_weights_resolved=loss_w_summary, world=world,
                       global_batch=global_batch, step=step, positions_seen=step * pos_per_step,
                       complete=complete, geometry=geometry, vae_arch=vae.arch,
                       extra_files=[stats_path, (cfg.stream or {}).get("tokens_path")])
    wb.summary({"complete": complete, "n_steps_completed": step,
                "wall_seconds": summary["wall_seconds"],
                **({f"final_val/{k[4:]}": v for k, v in final_val.items() if k.startswith("val_")}
                   if final_val else {})})
    wb.finish()
    dist_utils.barrier()
    say(f"\nDONE  step={step}/{total_steps}  complete={complete}  "
        f"wall={summary['wall_seconds']:.1f}s", flush=True)
    if final_val is not None:
        say(f"final val: recon={final_val['val_recon']:.4g}  kl={final_val['val_kl']:.4g}  "
            f"terminal_mse={final_val['val_terminal_mse_unnorm']:.4g}", flush=True)
    say(f"summary: {output_dir / 'training_summary.json'}", flush=True)
    return summary


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def _wandb_project(cli: str | None, raw_cfg: dict) -> str | None:
    proj = cli if cli is not None else raw_cfg.get("logging", {}).get("wandb_project")
    return None if not proj or str(proj).lower() == "none" else str(proj)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--mode", choices=["option_4", "option_d"], default=None,
                   help="default: from vae.decoder_output_space in config (raw → option_d, "
                        "normalized → option_4)")
    p.add_argument("--run-name", type=str, default="rev7_default")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--n-epochs", type=int, default=None)
    p.add_argument("--n-steps", type=int, default=None,
                   help="cap on total optimizer steps regardless of epochs")
    p.add_argument("--beta-max", type=float, default=None)
    p.add_argument("--beta-anneal-epochs", type=int, default=None)
    p.add_argument("--beta-anneal-steps", type=int, default=None,
                   help="rev-7: β ramp length in optimizer steps; overrides --beta-anneal-epochs")
    p.add_argument("--d-latent", type=int, default=None,
                   help="latent width per block (default: vae.d_latent in config)")
    p.add_argument("--free-bits", type=float, default=None,
                   help="per-dim KL floor in nats (Kingma+ 2016). 0 = disabled")
    p.add_argument("--log-every", type=int, default=None, help="default: training.log_every in config, else 25")
    p.add_argument("--hidden", type=int, default=None, help="VAE v3 tower width (default: vae.hidden)")
    p.add_argument("--n-res-blocks", type=int, default=None,
                   help="VAE v3: residual blocks per tower, 0 = legacy towers (default: vae.n_res_blocks)")
    p.add_argument("--chunknorm-fit", action="store_true",
                   help="fit ChunkNorm from the live producer (stream config; single process), write "
                        "<cache_dir>/chunk_norm_stats.pt + chunk_norm_summary.json, and exit")
    p.add_argument("--chunknorm-n-seq", type=int, default=1000)
    p.add_argument("--std-floor-rel", type=float, default=None,
                   help="optional robust ChunkNorm clamp: floor each (block, slot) std at this × the slot median "
                        "(default: chunk_norm.std_floor_rel in config; off if unset)")
    p.add_argument("--abort-on-nan", action="store_true", help="raise on a non-finite gradient norm "
                   "(default: training.abort_on_nan)")
    p.add_argument("--val-every-steps", type=int, default=None,
                   help="0 = only final val; otherwise eval every N steps (default: training.val_every_steps, else 0)")
    p.add_argument("--checkpoint-every-steps", type=int, default=0,
                   help="0 = only final checkpoint; otherwise save every N steps")
    p.add_argument("--val-max-batches", type=int, default=None,
                   help="cap on val batches per evaluation (full val pass takes time)")
    p.add_argument("--val-shards", type=int, default=None,
                   help="fallback when the cache has no split.json (default: cache_v2.val_shards)")
    p.add_argument("--val-positions", type=int, default=None)
    p.add_argument("--shard-buffer", type=int, default=None)
    p.add_argument("--grad-clip-norm", type=float, default=None,
                   help="max L2 norm for grad clip; None or 0 = disabled")
    p.add_argument("--lr-warmup-steps", type=int, default=None,
                   help="linear LR warmup over the first N steps; 0 = no warmup")
    p.add_argument("--resume", type=str, default=None,
                   help="rev-7: checkpoint path to resume from, or 'auto' (latest in run dir)")
    p.add_argument("--wandb-project", type=str, default=None,
                   help="rev-7: log to this W&B project (default: logging.wandb_project in config; "
                        "'none' disables)")
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--max-wall-minutes", type=float, default=None,
                   help="rev-7: checkpoint and exit cleanly after this many minutes")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-pin-memory", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--data-source", choices=["cache", "stream"], default=None,
                   help="rev-8: train on cache-v2 shards or live GPT-2 traces "
                        "(default: training.data_source in config, else cache)")
    p.add_argument("--precision", choices=PRECISIONS, default=None,
                   help="scale-1: train-forward precision (default: training.precision in config, else fp32)")
    p.add_argument("--inflight-every-steps", type=int, default=None,
                   help="scale-1: in-flight teacher/latent eval cadence (default: training.inflight_every_steps, 0 = off)")
    p.add_argument("--inflight-positions", type=int, default=None)
    p.add_argument("--ood-cache-dir", type=str, default=None,
                   help="scale-1: OOD val cache for inflight/ood/* (default: training.ood_cache_dir)")
    p.add_argument("--block-weight", type=str, default=None,
                   help="scale-2: per-block recon multipliers, e.g. '0=4,11=4' (overrides vae.loss_weights.block)")
    p.add_argument("--slot-weight", type=str, default=None,
                   help="scale-2: per-slot multipliers, e.g. 'c_attn_out=0.5,c_fc_out=0.5'")
    p.add_argument("--terminal-logit-kl", type=float, default=None,
                   help="scale-2: λ on the terminal-readout KL (overrides vae.loss_weights.terminal_logit_kl)")
    p.add_argument("--no-normalize-weights", action="store_true",
                   help="scale-2: do not rescale the weight grid to mean 1 over active elements")
    p.add_argument("--lr-schedule", choices=LR_SCHEDULES, default=None,
                   help="scale-2: constant | cosine (default: training.lr_schedule, else constant)")
    p.add_argument("--lr-min-ratio", type=float, default=None)
    p.add_argument("--global-batch", type=int, default=None,
                   help="elastic: items per optimizer step over ALL ranks (per-rank batch = global / world; enables "
                        "resuming on a different number of GPUs). Default: --batch-size is per rank.")
    p.add_argument("--micro-batch", type=int, default=None,
                   help="elastic: items per forward/backward (gradient accumulation unit; use the per-rank batch of the "
                        "reference 8-GPU run, e.g. 1024)")
    p.add_argument("--wsd-decay-frac", type=float, default=None, help="lr_schedule=wsd: decay length / n_steps (default 0.15)")
    p.add_argument("--wsd-min-decay-steps", type=int, default=None)
    p.add_argument("--decay-at-step", type=int, default=None,
                   help="lr_schedule=wsd: start the decay at this step (default: touch <run_dir>/DECAY_NOW, or the nominal end)")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    raw_cfg = load_config(args.config)
    assert_family(raw_cfg.get("model", {}).get("family"))
    tr = raw_cfg["training"]
    if args.mode is None:
        space = raw_cfg["vae"].get("decoder_output_space", "normalized")
        args.mode = {"raw": "option_d", "normalized": "option_4"}[space]
    cache_dir = Path(expand_env(raw_cfg["paths"]["cache_dir"]))
    output_dir = Path(expand_env(raw_cfg["paths"]["output_dir"])) / "train" / args.run_name

    tcfg = TrainConfig(
        mode=args.mode,
        batch_size=args.batch_size or tr["batch_size"],
        lr=args.lr or tr["lr"],
        n_epochs=args.n_epochs or tr["epochs"],
        beta_max=args.beta_max if args.beta_max is not None else tr["beta_max"],
        beta_anneal_epochs=args.beta_anneal_epochs if args.beta_anneal_epochs is not None
                            else tr["beta_anneal_epochs"],
        free_bits=args.free_bits if args.free_bits is not None else tr.get("free_bits", 0.0),
        log_every=args.log_every if args.log_every is not None else int(tr.get("log_every", 25)),
        val_every_steps=args.val_every_steps if args.val_every_steps is not None else int(tr.get("val_every_steps", 0)),
        checkpoint_every_steps=args.checkpoint_every_steps,
        val_max_batches=args.val_max_batches if args.val_max_batches is not None else int(tr.get("val_max_batches", 50)),
        n_steps_override=args.n_steps if args.n_steps is not None else tr.get("n_steps"),
        seed=args.seed if args.seed is not None else tr["seed"],
        num_workers=args.num_workers,
        pin_memory=not args.no_pin_memory,
        grad_clip_norm=args.grad_clip_norm if args.grad_clip_norm is not None
                        else tr.get("grad_clip_norm", None),
        lr_warmup_steps=args.lr_warmup_steps if args.lr_warmup_steps is not None
                         else tr.get("lr_warmup_steps", 0),
        beta_anneal_steps=args.beta_anneal_steps if args.beta_anneal_steps is not None
                           else tr.get("beta_anneal_steps"),
        max_wall_seconds=args.max_wall_minutes * 60 if args.max_wall_minutes is not None else None,
        wandb_project=_wandb_project(args.wandb_project, raw_cfg),
        wandb_entity=args.wandb_entity or raw_cfg.get("logging", {}).get("wandb_entity"),
        shard_buffer=args.shard_buffer or raw_cfg["cache_v2"].get("shard_buffer", 4),
        val_positions=args.val_positions or raw_cfg["cache_v2"].get("val_positions", 5000),
        data_source=args.data_source or tr.get("data_source", "cache"),
        d_latent=args.d_latent or int(raw_cfg["vae"].get("d_latent", 128)),
        hidden=args.hidden or int(raw_cfg["vae"].get("hidden", 4096)),
        n_res_blocks=(args.n_res_blocks if args.n_res_blocks is not None
                      else int(raw_cfg["vae"].get("n_res_blocks", 0))),
        ckpt_policy=tr.get("checkpoint"),
        abort_on_nan=bool(args.abort_on_nan or tr.get("abort_on_nan", False)),
        # an explicit `--wandb-project none` opts out (smokes / devel gates); real runs keep the hard requirement
        require_wandb=bool(raw_cfg.get("logging", {}).get("require_wandb", False)) and _wandb_project(args.wandb_project, raw_cfg) is not None,
        precision=args.precision or tr.get("precision", "fp32"),
        inflight_every_steps=(args.inflight_every_steps if args.inflight_every_steps is not None
                              else int(tr.get("inflight_every_steps", 0))),
        inflight_positions=args.inflight_positions or int(tr.get("inflight_positions", 2000)),
        ood_cache_dir=(expand_env(args.ood_cache_dir or tr["ood_cache_dir"])
                       if (args.ood_cache_dir or tr.get("ood_cache_dir")) else None),
    )
    if tcfg.data_source == "stream":
        from specdec_af.data.stream import stream_cfg_from
        tcfg.stream = stream_cfg_from(raw_cfg, stage="vae")
    tcfg.loss_weights = loss_weights_from(raw_cfg["vae"].get("loss_weights"), block=args.block_weight,
                                          slot=args.slot_weight, terminal_logit_kl=args.terminal_logit_kl,
                                          normalize=False if args.no_normalize_weights else None)
    tcfg.lr_schedule = args.lr_schedule or tr.get("lr_schedule", "constant")
    tcfg.lr_min_ratio = args.lr_min_ratio if args.lr_min_ratio is not None else float(tr.get("lr_min_ratio", 0.1))
    tcfg.global_batch = args.global_batch if args.global_batch is not None else tr.get("global_batch")
    tcfg.micro_batch = args.micro_batch if args.micro_batch is not None else tr.get("micro_batch")
    tcfg.wsd_decay_frac = args.wsd_decay_frac if args.wsd_decay_frac is not None else float(tr.get("wsd_decay_frac", 0.15))
    tcfg.wsd_min_decay_steps = (args.wsd_min_decay_steps if args.wsd_min_decay_steps is not None
                                else int(tr.get("wsd_min_decay_steps", 1000)))
    tcfg.decay_at_step = args.decay_at_step if args.decay_at_step is not None else tr.get("decay_at_step")

    rank, world, local = dist_utils.init_distributed()
    device = pick_device(force_cpu=args.cpu)
    if device.type == "cuda" and world > 1:
        device = torch.device("cuda", local)
    say = print if rank == 0 else (lambda *a, **k: None)
    say(f"device={device.type}  mode={tcfg.mode}  run={args.run_name}  family={SPEC.name}  "
        f"rank={rank}/{world}", flush=True)
    say(f"beta_max={tcfg.beta_max}  beta_anneal_epochs={tcfg.beta_anneal_epochs}  "
        f"beta_anneal_steps={tcfg.beta_anneal_steps}  free_bits={tcfg.free_bits}", flush=True)
    say(f"grad_clip_norm={tcfg.grad_clip_norm}  lr={tcfg.lr}  lr_schedule={tcfg.lr_schedule}  "
        f"lr_warmup_steps={tcfg.lr_warmup_steps}  n_steps={tcfg.n_steps_override}  "
        f"loss_weights={tcfg.loss_weights}", flush=True)
    say(f"vae: d_latent={tcfg.d_latent} hidden={tcfg.hidden} n_res_blocks={tcfg.n_res_blocks}  "
        f"per-rank batch={tcfg.batch_size} × world {world} = global {tcfg.batch_size * world}", flush=True)
    say(f"cache_dir={cache_dir}  data_source={tcfg.data_source}", flush=True)
    if tcfg.stream:
        say(f"stream={tcfg.stream}", flush=True)
    say(f"output_dir={output_dir}", flush=True)

    val_shards = args.val_shards or raw_cfg["cache_v2"].get("val_shards")
    if args.chunknorm_fit:
        if world > 1:
            raise SystemExit("--chunknorm-fit runs as a single process")
        from specdec_af.data.stream import build_producer
        floor = args.std_floor_rel if args.std_floor_rel is not None else (
            raw_cfg.get("chunk_norm", {}).get("std_floor_rel"))
        producer = build_producer(tcfg.stream or {}, cache_dir, device=device, val_shards=val_shards)
        cn = fit_chunk_norm_from_producer(producer, n_seq=args.chunknorm_n_seq, device=device,
                                          seed=int((tcfg.stream or {}).get("seed", 1236)) - 1,
                                          std_floor_rel=floor)
        producer.close()
        from specdec_af.utils.ckpt_policy import atomic_torch_save
        cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_torch_save({k: v.cpu() for k, v in cn.state_dict().items()}, cache_dir / "chunk_norm_stats.pt")
        summ = {**chunk_norm_summary(cn), "n_seq": args.chunknorm_n_seq, "std_floor_rel": floor,
                "family": SPEC.name, "n_layers": cn.n_layers, "d_chunk": cn.d_chunk}
        (cache_dir / "chunk_norm_summary.json").write_text(json.dumps(summ, indent=2))
        print(f"chunknorm fit on {args.chunknorm_n_seq} sequences → {cache_dir / 'chunk_norm_stats.pt'}\n"
              f"{json.dumps(summ['per_slot'], indent=1)}", flush=True)
        return 0
    try:
        train(cache_dir, output_dir, tcfg, device=device, val_shards=val_shards, resume_from=args.resume)
    finally:
        dist_utils.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
