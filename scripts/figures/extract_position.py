"""ΔCE vs token position from a fidelity run's ``arrays.npz`` (too large to copy off the cluster) -> small JSON.

Per position bin: the sequence-clustered mean of (CE_treated - CE_clean) and its standard error (per-sequence bin means,
then mean / sd / sqrt(n_seq) over sequences that have tokens in the bin).

    python scripts/figures/extract_position.py --run <out>/main/owt_glp --conds vae.B7 dit.B7 dit.P15 --out pos.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def curve(seq: np.ndarray, pos: np.ndarray, dce: np.ndarray, edges: np.ndarray) -> dict:
    b = np.digitize(pos, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    seq, b, dce = seq[ok], b[ok], dce[ok]
    useq, si = np.unique(seq, return_inverse=True)
    nb = len(edges) - 1
    s = np.zeros((len(useq), nb))
    n = np.zeros((len(useq), nb))
    np.add.at(s, (si, b), dce)
    np.add.at(n, (si, b), 1)
    with np.errstate(invalid="ignore"):
        per = s / n                                 # per-sequence bin means (nan where empty)
    mean = np.nanmean(per, 0)
    cnt = np.isfinite(per).sum(0)
    se = np.nanstd(per, 0, ddof=1) / np.sqrt(np.maximum(cnt, 1))
    return {"mean": mean.tolist(), "se": se.tolist(), "n_seq": cnt.tolist()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="directory holding arrays.npz")
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--bin", type=int, default=8)
    ap.add_argument("--p-min", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    A = np.load(a.run / "arrays.npz")
    seq, pos = A["index/seq"], A["index/pos"]
    edges = np.arange(a.p_min, int(pos.max()) + a.bin + 1, a.bin)
    clean = A["tok/clean/ce"]
    out = {"run": str(a.run), "edges": edges.tolist(), "curves": {}}
    for c in a.conds:
        k = f"tok/{c}/ce"
        if k not in A:
            print(f"missing {k}")
            continue
        out["curves"][c] = curve(seq, pos, A[k].astype(np.float64) - clean, edges)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    print(f"wrote {a.out} ({len(out['curves'])} curves)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
