"""X3 (push 2): label-free concept discovery from the generator's K_t. g* SDE sampling only.

Studies (``--study``):
* ``d1``: vocabulary dendrogram. The ``--n-cells`` most frequent tokens at column T0 (m = 0 cells at T0).
* ``d2``: sense discovery under partial evidence. For each polysemous token w, cells (a, w) at T0 for its top
  preceding tokens a (m = 1), plus the bare (w) cell (m = 0).
* ``d3``: cyclic geometry. Weekday and month m = 0 cells at T0, plus a sanity cell (Monday at T0 + 1).

For every cell, ``--n`` SDE endpoint samples; the Girsanov integrand E_{κ_i^u}‖v_i − v_j‖² per block on a u grid
(``concepts/divergence.kt_integrand``), from two disjoint sample halves (stability); K_t by the tail quadrature.
Headline K uses blocks ≥ 1 (block 0 is mostly the token embedding); all blocks are kept.

**Gaussian null, like for like.** For cells with ≥ ``--min-real`` real rows (|T − T0| ≤ band), per-cell Ledoit–Wolf
Gaussians (``concepts/nulls.EigenNull``). The *same* integrand and quadrature are run with the null's exact
velocities on samples from the null's own cells. This gives the same per-block attribution for generator and null,
and the null's total also checks the quadrature against its closed-form KL. The shared-covariance (mean-only)
null is reported too.

Readouts on [t_lo, 1] (``--t-lo``, from X0b / X4): split times t^δ, single-linkage dendrograms, the cophenetic
correlation between the two halves' dendrograms (stability) and between generator and null. For d3: the
circulant fit, its permutation p, and MDS order of √K^sym against the LM's own residual-stream cell means (R0).

Output ``<out>/x3_<study>/``: metrics.json, kt.pt (all matrices + labels, for the analysis notebook / figures).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from specdec_af.concepts import divergence as dv
from specdec_af.concepts import edits
from specdec_af.concepts import patterns as pt
from specdec_af.concepts.empirical import u_grid_two_sided
from specdec_af.concepts.gauss import SharedCovNull
from specdec_af.concepts.nulls import EigenNull
from specdec_af.concepts.push2 import SEQ_LEN, System, real_cells
from specdec_af.concepts.system import (DEFAULT_LDM, DEFAULT_OUT, DEFAULT_TOKENS, MONTHS, POLYSEMOUS, WEEKDAYS, expand,
                                        write_json)
from specdec_af.data.corpus import load_tokenizer
from specdec_af.models.family import SPEC

DELTAS = (0.1, 1.0, 10.0)


def cophenetic_corr(U1: np.ndarray, U2: np.ndarray) -> float:
    iu = np.triu_indices_from(U1, 1)
    a, b = U1[iu], U2[iu]
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def build_cells(args, tok) -> tuple[list[list[int]], list[int], list[str]]:
    T0 = args.T0
    if args.study == "d3":
        ids = pt.single_token_ids(tok, WEEKDAYS + MONTHS)
        return [[i] for i in ids] + [[ids[0]]], [T0] * len(ids) + [T0 + 1], [w.strip() for w in WEEKDAYS + MONTHS] + ["Monday@T+1"]
    path = expand(args.tokens_dir) / "val.npy"
    stride, bos, n_seq = pt.window_layout(path, SEQ_LEN)
    n_seq = n_seq if args.max_seqs is None else min(n_seq, args.max_seqs)
    if args.study == "d1":
        arr = np.load(path, mmap_mode="r")
        off = T0 - (1 if bos is not None else 0)         # flat offset of window column T0 (T0 ≥ 1)
        col = np.asarray(arr[off:n_seq * stride:stride][:n_seq])
        vals, cnt = np.unique(col, return_counts=True)
        order = np.argsort(cnt)[::-1]
        keep = [int(v) for v in vals[order] if v < getattr(tok, "vocab_size", 1 << 30)][:args.n_cells]
        return [[v] for v in keep], [T0] * len(keep), [tok.decode([v]) for v in keep]
    words = []
    for w in POLYSEMOUS:
        try:
            words.append((w, pt.single_token_ids(tok, [w])[0]))
        except ValueError:
            continue
    words = words[:args.n_words]
    cols = list(range(max(0, T0 - args.band), min(SEQ_LEN - 1, T0 + args.band) + 1))
    m = pt.scan(str(expand(args.tokens_dir) / "val.npy"), [i for _, i in words], cols, max_seqs=args.max_seqs)
    cells, Ts, labels = [], [], []
    for k, (w, i) in enumerate(words):
        cells.append([i])
        Ts.append(T0)
        labels.append(f"∅|{w.strip()}")
        if not (m.w == k).any():
            continue
        prev, _, _ = pt.prev_token_dist(m, k, mass=0.95, max_k=args.n_contexts)
        for a in prev:
            cells.append([int(a), i])
            Ts.append(T0)
            labels.append(f"{tok.decode([int(a)])!r}|{w.strip()}")
    return cells, Ts, labels


def rank_corr(A: np.ndarray, B: np.ndarray) -> list:
    """Spearman correlation of the symmetrized pair divergences (upper triangle, positive pairs) at each t."""
    iu = np.triu_indices(A.shape[-1], 1)
    out = []
    for a, b in zip(A, B):
        x, y = dv.symmetrize(a[None])[0][iu], dv.symmetrize(b[None])[0][iu]
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if ok.sum() < 3:
            out.append(None)
            continue
        rx, ry = np.argsort(np.argsort(x[ok])), np.argsort(np.argsort(y[ok]))
        out.append(float(np.corrcoef(rx, ry)[0, 1]))
    return out


def readouts(K: np.ndarray, ts: np.ndarray, t_lo: float) -> dict:
    """Split times and dendrograms on [t_lo, 1] for one ``[n_t, C, C]`` stack."""
    k0 = int(np.searchsorted(ts, t_lo - 1e-9))
    Ks = dv.symmetrize(K)
    out = {}
    for delta in DELTAS:
        tau = dv.split_times(ts[k0:], Ks[k0:], delta)
        Z, U = dv.single_linkage(tau)
        out[str(delta)] = {"tau": tau.tolist(), "Z": Z.tolist(), "U": U.tolist()}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--study", choices=("d1", "d2", "d3"), required=True)
    p.add_argument("--ldm-checkpoint", default=DEFAULT_LDM)
    p.add_argument("--tokens-dir", default=DEFAULT_TOKENS)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--T0", type=int, default=128)
    p.add_argument("--band", type=int, default=8)
    p.add_argument("--n", type=int, default=128, help="SDE samples per cell")
    p.add_argument("--n-u", type=int, default=24, help="levels on [0.5, 0.999], log-spaced in 1 − u")
    p.add_argument("--n-u-lo", type=int, default=6, help="levels on [u_min, 0.5), log-spaced")
    p.add_argument("--u-min", type=float, default=0.02, help="bottom of the u grid (K is also kept below t_lo)")
    p.add_argument("--t-lo", type=float, default=0.3, help="trusted range for split times (set from X0b / X4)")
    p.add_argument("--n-cells", type=int, default=128, help="d1")
    p.add_argument("--n-words", type=int, default=6, help="d2")
    p.add_argument("--n-contexts", type=int, default=8, help="d2: preceding tokens per word")
    p.add_argument("--n-real", type=int, default=2000)
    p.add_argument("--min-real", type=int, default=200)
    p.add_argument("--max-seqs", type=int, default=None)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--max-batch", type=int, default=4096)
    p.add_argument("--null-dtype", choices=("float32", "float64"), default="float32",
                   help="EigenNull eigendecomposition precision (fp64 is ~50x slower on RTX Pro 6000)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n, args.n_u, args.n_u_lo, args.n_cells, args.n_words, args.n_contexts = 8, 4, 2, 4, 2, 2
        args.n_real, args.min_real, args.steps = 40, 8, 20
    t0 = time.time()
    log = lambda s: print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = System(args.ldm_checkpoint, dev)
    nb, d = S.n_blocks, S.d
    tok = load_tokenizer(SPEC.hf_name)
    cells, Ts, labels = build_cells(args, tok)
    if args.smoke and args.study == "d3":
        cells, Ts, labels = cells[:4] + cells[-1:], Ts[:4] + Ts[-1:], labels[:4] + labels[-1:]
    C = len(cells)
    out = expand(args.out) / (f"x3_{args.study}_smoke" if args.smoke else f"x3_{args.study}")
    out.mkdir(parents=True, exist_ok=True)
    log(f"{args.study}: {C} cells")
    cv = S.cv(cells, Ts)
    live = S.live

    # -- generator ---------------------------------------------------------------------------------------------
    samples = [live.to_live(edits.sde_sample(cv, torch.full((args.n,), i), steps=args.steps, seed=args.seed + i))
               for i in range(C)]
    log(f"sampled {C} × {args.n}")
    us = u_grid_two_sided(args.u_min, args.n_u_lo, args.n_u, extra=[args.t_lo])
    gv = torch.Generator().manual_seed(args.seed + 2000)
    vall = lambda x, u: cv.live_all(x, u, generator=gv, max_batch=args.max_batch)
    halves = []
    for h, hsel in enumerate((slice(0, args.n // 2), slice(args.n // 2, args.n))):
        halves.append(dv.kt_integrand([s[hsel] for s in samples], vall, us, block_of=live.block_of,
                                      generator=torch.Generator().manual_seed(args.seed + 1000 + h), batch=args.n // 2))
        log(f"integrand half {h} done")
    ts = us.numpy()
    Kb = [dv.k_from_integrand(us, hh).numpy() for hh in halves]                 # [n_t, C, C, nb] each
    K_b = 0.5 * (Kb[0] + Kb[1])
    gen = {"all": K_b.sum(-1), "ge1": K_b[..., 1:].sum(-1)}
    res = {"args": vars(args), **S.provenance(steps=args.steps, T0=args.T0), "labels": labels, "cell_T": Ts,
           "cells": cells, "t": ts.tolist(), "t_lo": args.t_lo, "readouts": {}, "stability": {}}
    for key, K in gen.items():
        res["readouts"][f"gen_{key}"] = readouts(K, ts, args.t_lo)
        r0 = readouts(Kb[0].sum(-1) if key == "all" else Kb[0][..., 1:].sum(-1), ts, args.t_lo)
        r1 = readouts(Kb[1].sum(-1) if key == "all" else Kb[1][..., 1:].sum(-1), ts, args.t_lo)
        res["stability"][f"gen_{key}"] = {dl: cophenetic_corr(np.asarray(r0[dl]["U"]), np.asarray(r1[dl]["U"]))
                                          for dl in r0}
    res["stability_logK_spearman_ge1_by_t"] = rank_corr(Kb[0][..., 1:].sum(-1), Kb[1][..., 1:].sum(-1))
    off = ~np.eye(C, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):   # K = 0 at the top of the grid
        res["block_share_by_t"] = np.nan_to_num(K_b[:, off].sum(1) / K_b[:, off].sum((1, 2))[:, None]).tolist()
    res["mc_rel_err_median_by_t"] = np.median((np.abs(Kb[0] - Kb[1]).sum(-1) / np.maximum(gen["all"], 1e-12))[:, off], 1).tolist()

    # -- Gaussian nulls on data-supported cells ---------------------------------------------------------------
    psis, resids, counts = real_cells(S, args.tokens_dir, cells, T0=args.T0, band=args.band, n_max=args.n_real,
                                      seed=args.seed, max_seqs=args.max_seqs, with_resid=args.study == "d3")
    sup = [i for i in range(C) if counts[i] >= args.min_real and Ts[i] == args.T0]
    res["real_counts"], res["null_cells"] = counts, sup
    log(f"null: {len(sup)}/{C} cells have ≥ {args.min_real} real rows")
    K_null = {}
    if len(sup) >= 2:
        null = EigenNull([psis[i].flatten(1) for i in sup], device=dev, dtype=getattr(torch, args.null_dtype))
        # same estimator as the generator: integrand with the null's exact velocities on null samples
        g = torch.Generator().manual_seed(args.seed + 3000)
        nsamp = []
        for k in range(len(sup)):
            e = torch.randn(args.n, null.d, generator=g, dtype=torch.float64).to(null.dev, null.dtype)
            nsamp.append((null.mu[k] + (e * null.lam[k].sqrt()) @ null.U[k].T).float())
        vnull = lambda x, u: torch.stack([null.velocity(j, x, u) for j in range(len(sup))]).float()
        integ_n = dv.kt_integrand(nsamp, vnull, us, block_of=live.block_of.to(null.dev),
                                  generator=torch.Generator().manual_seed(args.seed + 4000), batch=args.n)
        Kn_b = dv.k_from_integrand(us, integ_n).numpy()
        K_null = {"all": Kn_b.sum(-1), "ge1": Kn_b[..., 1:].sum(-1)}
        K_closed = null.kl(ts).numpy()
        sub_off = ~np.eye(len(sup), dtype=bool)
        res["null_quadrature_check_median_rel_err_by_t"] = np.median(
            (np.abs(K_null["all"] - K_closed) / np.maximum(K_closed, 1e-9))[:, sub_off], 1).tolist()
        shared = SharedCovNull.fit([psis[i].flatten(1).double() for i in sup])
        K_shared = np.stack([shared.kl(float(t)).cpu().numpy() for t in ts])
        gsub = {k: v[:, sup][:, :, sup] for k, v in gen.items()}
        res["null"] = {"labels": [labels[i] for i in sup], "excess": {}, "gen_vs_null_cophenetic": {}}
        for key in ("all", "ge1"):
            res["readouts"][f"null_{key}"] = readouts(K_null[key], ts, args.t_lo)
            res["readouts"][f"gensub_{key}"] = readouts(gsub[key], ts, args.t_lo)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.log10(dv.symmetrize(gsub[key]) / dv.symmetrize(K_null[key]))[:, sub_off]
                r = np.where(np.isfinite(r), r, np.nan)
                med = [float(np.nanmedian(row)) if np.isfinite(row).any() else None for row in r]
            res["null"]["excess"][key] = {"median_log10_gen_over_null_by_t": med}
            res["null"]["gen_vs_null_cophenetic"][key] = {
                dl: cophenetic_corr(np.asarray(res["readouts"][f"gensub_{key}"][dl]["U"]),
                                    np.asarray(res["readouts"][f"null_{key}"][dl]["U"])) for dl in map(str, DELTAS)}
        res["readouts"]["shared_all"] = readouts(K_shared, ts, args.t_lo)
        # split-time-free agreement: rank correlation of the pair divergences (log K^sym) at each t, and the
        # generator's excess over the shared-covariance (mean-only, DiffMeans-geometry) null
        res["null"]["logK_spearman_by_t"] = {"gen_vs_cell_null_all": rank_corr(gsub["all"], K_null["all"]),
                                             "gen_vs_cell_null_ge1": rank_corr(gsub["ge1"], K_null["ge1"]),
                                             "gen_vs_shared_all": rank_corr(gsub["all"], K_shared)}
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.log10(dv.symmetrize(gsub["all"]) / dv.symmetrize(K_shared))[:, sub_off]
            r = np.where(np.isfinite(r), r, np.nan)
        res["null"]["excess_over_shared_all"] = [float(np.nanmedian(row)) if np.isfinite(row).any() else None for row in r]
        log("nulls done")

    # -- d3: circles -------------------------------------------------------------------------------------------
    if args.study == "d3":
        groups = {"weekday": list(range(7)), "month": list(range(7, 19))}
        if args.smoke:
            groups = {"weekday": [0, 1, 2, 3]}
        circ = {}
        picks = [float(t) for t in ts if t >= args.t_lo][:: max(1, len(ts) // 8)] + [float(ts[0])]
        for gname, idx in groups.items():
            idx = [i for i in idx if i < C]
            circ[gname] = {"gen": {}, "null": {}, "R0": {}}
            for key in ("all", "ge1"):
                for t in picks:
                    k = int(np.argmin(np.abs(ts - t)))
                    D = np.sqrt(np.maximum(dv.symmetrize(gen[key][k])[np.ix_(idx, idx)], 0))
                    fit, nul = dv.circulant_fit(D), dv.circulant_null(D, n_perm=200 if args.smoke else 2000, seed=args.seed)
                    X, _ = dv.classical_mds(D)
                    order = np.argsort(np.arctan2(X[:, 1], X[:, 0])).tolist()
                    circ[gname]["gen"][f"{key}@{ts[k]:.3f}"] = {"fit": fit, "null": nul, "mds_order": order}
            if all(resids[i] is not None and len(resids[i]) for i in idx):
                for b in range(nb + 1):
                    M = torch.stack([resids[i][:, b].mean(0) for i in idx]).double()
                    D = torch.cdist(M, M).numpy()
                    circ[gname]["R0"][str(b)] = {"fit": dv.circulant_fit(D),
                                                 "null": dv.circulant_null(D, n_perm=200 if args.smoke else 2000, seed=args.seed)}
        res["circles"] = circ
        res["sanity_T_plus_1_ge1_by_t"] = dv.symmetrize(gen["ge1"])[:, 0, C - 1].tolist()
        res["median_offdiag_ge1_by_t"] = np.median(dv.symmetrize(gen["ge1"])[:, off], 1).tolist()

    res["wall_seconds"] = time.time() - t0
    write_json(out / "metrics.json", res)
    torch.save({"t": ts, "labels": labels, "cells": cells, "K_gen_block": K_b, "K_gen_halves_block": Kb,
                "K_null": K_null, "null_cells": sup, "real_counts": counts}, out / "kt.pt")
    log(f"X3 {args.study} done → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
