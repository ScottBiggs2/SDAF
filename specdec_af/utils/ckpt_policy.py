"""Checkpoint policy shared by the VAE and LDM trainers (Llama plan §5).

Three kinds of file under one run directory ``run_dir``::

    checkpoints/step_XXXXXXXX.pt   resume checkpoints: FULL state (model, optimizer, scheduler, RNG,
                                   cursor, ...). Written at most every ``every_minutes`` wall minutes
                                   and at every wall-budget exit; the newest ``keep_last`` are kept.
    milestones/step_XXXXXXXX.pt    model (+EMA) weights only, no optimizer; written when training
                                   crosses ``frac × total_steps`` for each ``milestone_fracs``; kept forever.
    checkpoints/final.pt           the finished run (resumable full state, like the GPT-2 trainers').
    manifest.json                  :func:`write_manifest`.

The policy object only decides *when* and *where*; the trainer writes the file with its own save
function (use :func:`atomic_torch_save` so a kill mid-write never corrupts the newest checkpoint)::

    pol = CheckpointPolicy(run_dir, total_steps=N)
    if pol.should_save_resume(step, time.time()):
        save(pol.resume_path(step)); pol.mark_saved(step, time.time()); pol.rotate()
    for frac, path in pol.milestones_due(step):
        save_weights_only(path)

Rank 0 calls it and writes; other ranks must not. Resume refuses on geometry mismatch
(:func:`validate_resume`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import torch

DEFAULT_MILESTONE_FRACS: tuple[float, ...] = (0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
_STEP_RE = re.compile(r"step_(\d+)\.pt$")


class ResumeMismatchError(RuntimeError):
    """Raised when a checkpoint's world size / stream geometry differs from the current run."""


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def atomic_torch_save(obj, path: str | Path) -> Path:
    """``torch.save`` to ``path.tmp``, fsync, rename. A job killed mid-write leaves the old file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)
    return path


def step_of(path: str | Path) -> int | None:
    m = _STEP_RE.search(Path(path).name)
    return int(m.group(1)) if m else None


def list_step_files(d: Path) -> list[Path]:
    """``step_*.pt`` in ``d`` sorted by step number (not lexicographically: 6- and 8-digit names mix)."""
    return sorted((p for p in Path(d).glob("step_*.pt") if step_of(p) is not None), key=step_of)


class CheckpointPolicy:
    def __init__(self, run_dir: str | Path, *, total_steps: int, keep_last: int = 3, every_minutes: float = 30.0,
                 milestone_fracs: tuple[float, ...] | list[float] = DEFAULT_MILESTONE_FRACS,
                 start_time: float | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.resume_dir = self.run_dir / "checkpoints"
        self.milestone_dir = self.run_dir / "milestones"
        self.total_steps = int(total_steps)
        self.keep_last = int(keep_last)
        self.every_seconds = float(every_minutes) * 60.0
        self.milestone_fracs = tuple(sorted({float(f) for f in milestone_fracs}))
        self._last_save = time.time() if start_time is None else float(start_time)
        self.resume_dir.mkdir(parents=True, exist_ok=True)

    # -- paths ----------------------------------------------------------
    def resume_path(self, step: int) -> Path:
        return self.resume_dir / f"step_{int(step):08d}.pt"

    def milestone_path(self, step: int) -> Path:
        return self.milestone_dir / f"step_{int(step):08d}.pt"

    @property
    def final_path(self) -> Path:
        return self.resume_dir / "final.pt"

    def latest_resume(self) -> Path | None:
        """``final.pt`` if present, else the highest-step resume checkpoint, else None."""
        if self.final_path.exists():
            return self.final_path
        files = list_step_files(self.resume_dir)
        return files[-1] if files else None

    # -- resume checkpoints ---------------------------------------------
    def should_save_resume(self, step: int, now: float) -> bool:
        """True when ``every_minutes`` of wall time passed since the last resume save (or since the
        policy was created). ``step`` is accepted for symmetry/logging; the trigger is wall time."""
        return (now - self._last_save) >= self.every_seconds

    def mark_saved(self, step: int, now: float) -> None:
        self._last_save = float(now)

    def rotate(self) -> list[Path]:
        """Delete all but the newest ``keep_last`` ``step_*.pt`` resume checkpoints; returns the removed."""
        files = list_step_files(self.resume_dir)
        old = files[:-self.keep_last] if self.keep_last > 0 else files
        for p in old:
            p.unlink(missing_ok=True)
        return old

    # -- milestones -----------------------------------------------------
    def milestone_step(self, frac: float) -> int:
        return max(1, min(self.total_steps, math.ceil(frac * self.total_steps)))

    def milestones_due(self, step: int) -> list[tuple[float, Path]]:
        """``[(frac, path)]`` for every milestone whose step threshold is ≤ ``step`` and whose file does
        not exist yet. Files are named by the *threshold* step (``ceil(frac × total)``), so a resumed or
        coarse-stepped run writes the same names. Call again after a resume to catch up on missed ones."""
        out = []
        for f in self.milestone_fracs:
            ms = self.milestone_step(f)
            p = self.milestone_path(ms)
            if step >= ms and not p.exists():
                out.append((f, p))
        return out


# -- cursor / geometry guard ----------------------------------------------
def validate_resume(saved: dict | None, current: dict, *, keys: tuple[str, ...] = (
        "world", "n_pos", "seqs_per_chunk", "family", "per_rank_batch")) -> None:
    """Refuse (``ResumeMismatchError``) if the checkpoint's geometry differs from the run's.

    ``saved`` is the ``geometry`` dict stored in the checkpoint (``None`` for pre-policy checkpoints:
    accepted only for a single-process run, ``current['world'] == 1``)."""
    if saved is None:
        if int(current.get("world", 1)) != 1:
            raise ResumeMismatchError("checkpoint has no geometry record (pre-DDP) but this run has world > 1")
        return
    bad = {k: (saved.get(k), current.get(k)) for k in keys if k in saved and saved.get(k) != current.get(k)}
    if bad:
        raise ResumeMismatchError(
            "refusing to resume: checkpoint vs current geometry differs: "
            + ", ".join(f"{k}: ckpt={a!r} now={b!r}" for k, (a, b) in bad.items())
            + " (the stream cursor is only meaningful for the geometry that produced it)")


# -- manifest -------------------------------------------------------------
def write_manifest(run_dir: str | Path, *, extra_files: list | tuple = (), **info) -> Path:
    """Write ``run_dir/manifest.json``: git sha/dirty state (``utils.config.git_info``), timestamp, family,
    ``info`` (pass: config=resolved dict, world, step, positions_seen, ...), and the sha256 of every
    checkpoint file (``checkpoints/final.pt``, ``milestones/*.pt``, newest resume checkpoint) plus
    ``extra_files`` (ChunkNorm stats, LatentInterface, token-array meta, ...). Hashes of files whose size
    and mtime did not change since the previous manifest are reused (multi-GB files are not re-read)."""
    from specdec_af.models.family import SPEC
    from specdec_af.utils.config import git_info
    run_dir = Path(run_dir)
    path = run_dir / "manifest.json"
    prev: dict = {}
    if path.exists():
        try:
            prev = json.loads(path.read_text()).get("files", {})
        except Exception:
            prev = {}
    cands: list[Path] = []
    fin = run_dir / "checkpoints" / "final.pt"
    if fin.exists():
        cands.append(fin)
    cands += list_step_files(run_dir / "checkpoints")[-1:]
    if (run_dir / "milestones").exists():
        cands += sorted((run_dir / "milestones").glob("step_*.pt"))
    cands += [Path(p) for p in extra_files if p and Path(p).exists()]
    files = {}
    for p in cands:
        st = p.stat()
        key = str(p.relative_to(run_dir)) if run_dir in p.parents else str(p)
        old = prev.get(key)
        if old and old.get("size") == st.st_size and old.get("mtime_ns") == st.st_mtime_ns:
            files[key] = old
        else:
            files[key] = {"sha256": sha256_file(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    doc = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "family": SPEC.name,
           **git_info(), **info, "files": files}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=str))
    tmp.replace(path)
    return path
