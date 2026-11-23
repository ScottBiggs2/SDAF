"""Config / device / file-hash helpers shared by the CLIs.

Lives outside :mod:`specdec_af.training.train` so data modules
(:mod:`specdec_af.data.collect_v2`, :mod:`specdec_af.data.stream`) can use
them without importing the training loop (which itself imports the stream).
``train.py`` re-exports all three for backwards compatibility.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import torch
import yaml

_ENV_RE = re.compile(r"\$\{([^}]+)\}")


def expand_env(s: str) -> str:
    def _sub(m: re.Match) -> str:
        var = m.group(1)
        if ":-" in var:
            name, default = var.split(":-", 1)
            return os.environ.get(name, default)
        return os.environ.get(var, "")
    return _ENV_RE.sub(_sub, s)


def pick_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path | str) -> dict:
    """YAML config; a top-level ``base: <file>`` (relative to this file) is loaded first and
    deep-merged under it (mappings merge, everything else replaces)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("base", None)
    return _deep_merge(load_config(path.parent / base), cfg) if base else cfg


def git_info() -> dict:
    """``{git_commit, git_dirty, git_diff_sha}`` of the repo this module lives in (empty if not a checkout)."""
    import subprocess
    root = Path(__file__).resolve().parents[2]
    try:
        run = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True,  # noqa: E731
                                        timeout=10, check=True).stdout
        diff = run("diff", "HEAD")
        return {"git_commit": run("rev-parse", "HEAD").strip(), "git_dirty": bool(diff.strip()),
                "git_diff_sha": hashlib.sha256(diff.encode()).hexdigest()[:12] if diff.strip() else None}
    except Exception:
        # no .git on the cluster: the sync step writes the commit into $root/COMMIT (see scripts/aicr/README.md)
        c = os.environ.get("SDAF_GIT_SHA") or (root / "COMMIT").read_text().strip() if (root / "COMMIT").exists() else None
        return {"git_commit": c, "git_dirty": None, "git_diff_sha": None} if c else {}


def file_sha256(path: str | Path | None) -> str | None:
    if not path or not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()
