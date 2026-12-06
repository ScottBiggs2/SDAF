"""X2 (push 2): the DiffMeans slice and contrast-field linearity. g* SDE sampling only.

Cells: m = 0 token cells at T0 (swap families: weekdays, months, pronouns, numbers). Real rows: |T − T0| ≤ band.

1. **t = 1 identity.** G's conditional mean E_G[Z|c] = z − v_c(z, 1) (``edits.cond_mean``) vs the data cell mean of Ψ,
   per block: the per-dim squared error, and for every within-family pair the cosine and norm ratio of G's two-call
   DiffMeans vs the data DiffMeans (in DiT coordinates).
2. **Residual level.** Mean decoded r̂_b over SDE samples of each cell vs the LM's own cell-mean r_b: cosine of the
   pair DiffMeans per block b = 0..n_blocks (the vectors a residual-stream steering method would use).
3. **Linearity.** For each pair (c, c′) and level t, the contrast field Δ(z, t) = v_c − v_c′ at forward-noised
   real points of both cells: spread ρ(t) = E‖Δ − Δ̄‖² / ‖Δ̄‖², next to the same readout for the per-cell
   full-covariance Gaussian null (``concepts/nulls.py``; the shared-covariance null has ρ ≡ 0). Reported on
   blocks ≥ 1 and all blocks.
4. **Paired-SDE edit spread.** Δ_k = G(c′; ε_k, η_k) − G(c; ε_k, η_k) over K shared-noise seeds:
   ρ_pair = E‖Δ_k − Δ̄‖² / ‖Δ̄‖² per block (a second linearity test).

Output ``<out>/x2/``: metrics.json.
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import torch

from specdec_af.concepts import edits
from specdec_af.concepts import patterns as pt
from specdec_af.concepts.lm import resid_from_record
from specdec_af.concepts.nulls import EigenNull
from specdec_af.concepts.push2 import System, real_cells
from specdec_af.concepts.system import DEFAULT_LDM, DEFAULT_OUT, DEFAULT_TOKENS, SWAP_FAMILIES, expand, write_json
from specdec_af.data.corpus import load_tokenizer
from specdec_af.models.family import SPEC


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ldm-checkpoint", default=DEFAULT_LDM)
    p.add_argument("--tokens-dir", default=DEFAULT_TOKENS)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--families", nargs="*", default=list(SWAP_FAMILIES))
    p.add_argument("--T0", type=int, default=128)
    p.add_argument("--band", type=int, default=8)
    p.add_argument("--n-real", type=int, default=2000)
    p.add_argument("--n-gen", type=int, default=256, help="SDE samples per cell (residual-level means)")
    p.add_argument("--n-field", type=int, default=128, help="noised points per cell for ρ(t)")
    p.add_argument("--pair-seeds", type=int, default=32)
    p.add_argument("--tgrid", nargs="*", type=float, default=[0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0])
    p.add_argument("--max-seqs", type=int, default=None)
    p.add_argument("--min-real", type=int, default=50)
    p.add_argument("--null-dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.families, args.n_real, args.n_gen, args.n_field, args.pair_seeds = ["weekday"], 40, 8, 8, 4
        args.tgrid, args.steps, args.min_real = [0.3, 1.0], 20, 4
    t0 = time.time()
    log = lambda s: print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = System(args.ldm_checkpoint, dev)
    nb, d = S.n_blocks, S.d
    tok = load_tokenizer(SPEC.hf_name)
    out = expand(args.out) / ("x2_smoke" if args.smoke else "x2")
    out.mkdir(parents=True, exist_ok=True)
    res = {"args": vars(args), **S.provenance(steps=args.steps), "families": {}}

    for fam in args.families:
        words = SWAP_FAMILIES[fam]
        ids = pt.single_token_ids(tok, words)
        psis, resids, counts = real_cells(S, args.tokens_dir, [[i] for i in ids], T0=args.T0, band=args.band,
                                          n_max=args.n_real, seed=args.seed, max_seqs=args.max_seqs, with_resid=True)
        ok = [k for k in range(len(words)) if counts[k] >= args.min_real]
        log(f"{fam}: real rows {dict(zip(words, counts))}; cells used {[words[k] for k in ok]}")
        if len(ok) < 2:
            continue
        cv = S.cv([[ids[k]] for k in ok], args.T0)
        C = len(ok)
        ci = torch.arange(C)
        g_mean = edits.cond_mean(cv, ci, n_z=8, seed=args.seed).cpu()             # [C, nb, d]
        d_mean = torch.stack([psis[k].mean(0) for k in ok])
        err_block = ((g_mean - d_mean).pow(2).sum(-1) / d).mean(0)              # per-dim squared error per block
        # sampling-noise floor of the data cell mean (per dim, per block): tr Cov / (n · d)
        noise_block = torch.stack([psis[k].var(0).sum(-1) / (len(psis[k]) * d) for k in ok]).mean(0)
        # split-half data DiffMeans: the reliability ceiling for cos(G, data); Spearman–Brown √(2c / (1 + c)) is the
        # expected cosine between the true direction and the full-n data estimate
        gs = torch.Generator().manual_seed(args.seed + 77)
        halves = []
        for k in ok:
            pr = torch.randperm(len(psis[k]), generator=gs)
            h = len(pr) // 2
            halves.append((psis[k][pr[:h]].mean(0), psis[k][pr[h:]].mean(0)))
        pairs = list(itertools.combinations(range(C), 2))
        dm = {"cos_block": [], "norm_ratio_block": [], "cos_ge1": [], "cos_all": [], "split_half_cos_ge1": [],
              "ceiling_cos_ge1": [], "split_half_cos_block": []}
        for a, b in pairs:
            gd, dd = g_mean[a] - g_mean[b], d_mean[a] - d_mean[b]
            dm["cos_block"].append([cos(gd[l], dd[l]) for l in range(nb)])
            dm["norm_ratio_block"].append([float(gd[l].norm() / dd[l].norm().clamp_min(1e-12)) for l in range(nb)])
            dm["cos_ge1"].append(cos(gd[1:], dd[1:]))
            dm["cos_all"].append(cos(gd, dd))
            h1, h2 = halves[a][0] - halves[b][0], halves[a][1] - halves[b][1]
            c = cos(h1[1:], h2[1:])
            dm["split_half_cos_ge1"].append(c)
            dm["ceiling_cos_ge1"].append(float(np.sqrt(max(0.0, 2 * c / (1 + c)))) if c > -1 else float("nan"))
            dm["split_half_cos_block"].append([cos(h1[l], h2[l]) for l in range(nb)])
        # residual level: decoded SDE samples vs the LM's own residual means
        r_gen = []
        for k in range(C):
            x = edits.sde_sample(cv, torch.full((args.n_gen,), k), steps=args.steps, seed=args.seed + 3)
            rec = S.records(x)
            r_gen.append(torch.stack([resid_from_record(rec, b) for b in range(nb + 1)], 1).mean(0).cpu())
        r_gen = torch.stack(r_gen)
        r_dat = torch.stack([resids[k].mean(0) for k in ok])                     # [C, nb + 1, d_model]
        rdm = [[cos(r_gen[a, b] - r_gen[bb, b], r_dat[a, b] - r_dat[bb, b]) for b in range(nb + 1)] for a, bb in pairs]
        log(f"{fam}: t=1 DiffMeans cos (blocks ≥ 1), median over pairs = "
            f"{float(torch.tensor(dm['cos_ge1']).median()):.3f} (data reliability ceiling "
            f"{float(np.nanmedian(dm['ceiling_cos_ge1'])):.3f})")

        # linearity ρ(t) for the generator and the per-cell Gaussian null
        null = EigenNull([psis[k].flatten(1) for k in ok], device=dev, dtype=getattr(torch, args.null_dtype))
        g = torch.Generator().manual_seed(args.seed + 5)
        rho = {"gen_all": [], "gen_ge1": [], "null_all": [], "null_ge1": []}
        for a, b in pairs:
            pts = torch.cat([psis[ok[a]][torch.randperm(len(psis[ok[a]]), generator=g)[:args.n_field]],
                             psis[ok[b]][torch.randperm(len(psis[ok[b]]), generator=g)[:args.n_field]]])
            ra, rg1, na, ng1 = [], [], [], []
            for t in args.tgrid:
                x = (1 - t) * pts + t * torch.randn(pts.shape, generator=g)
                xd = x.to(dev)
                tt = torch.full((len(x), nb), float(t), device=dev)
                fa = cv.sampler_fn(torch.full((len(x),), a, device=dev))(xd, tt)
                fb = cv.sampler_fn(torch.full((len(x),), b, device=dev))(xd, tt)
                D = (fa - fb).double().cpu()
                Dn = (null.velocity(a, xd.flatten(1), t) - null.velocity(b, xd.flatten(1), t)).view_as(D).double().cpu()
                for M, lst_all, lst_g1 in ((D, ra, rg1), (Dn, na, ng1)):
                    for sl, lst in ((slice(0, nb), lst_all), (slice(1, nb), lst_g1)):
                        v = M[:, sl].flatten(1)
                        lst.append(float((v - v.mean(0)).pow(2).sum(1).mean() / v.mean(0).pow(2).sum().clamp_min(1e-12)))
            rho["gen_all"].append(ra)
            rho["gen_ge1"].append(rg1)
            rho["null_all"].append(na)
            rho["null_ge1"].append(ng1)
        # paired-SDE edit spread across shared-noise seeds, first pair of the family
        a, b = pairs[0]
        deltas = []
        for k in range(args.pair_seeds):
            sd = args.seed + 500 + k
            deltas.append((edits.sde_sample(cv, torch.tensor([a]), steps=args.steps, seed=sd)
                           - edits.sde_sample(cv, torch.tensor([b]), steps=args.steps, seed=sd)).cpu()[0])
        Dp = torch.stack(deltas)                                                  # [K, nb, d]
        rho_pair = ((Dp - Dp.mean(0)).pow(2).sum(-1).mean(0) / Dp.mean(0).pow(2).sum(-1).clamp_min(1e-12)).tolist()
        res["families"][fam] = {
            "cells": [words[k] for k in ok], "counts": [counts[k] for k in ok], "pairs": [[words[ok[a]], words[ok[b]]] for a, b in pairs],
            "cond_mean_err_per_dim_block": err_block.tolist(), "cond_mean_noise_per_dim_block": noise_block.tolist(), "diffmeans_latent": dm, "diffmeans_resid_cos": rdm,
            "t": args.tgrid, "rho": rho, "rho_pair_sde_block": rho_pair, "rho_pair_cells": [words[ok[a]], words[ok[b]]]}
        log(f"{fam}: ρ(t) gen/null (blocks ≥ 1, first pair) = "
            f"{[(round(x, 3), round(y, 3)) for x, y in zip(rho['gen_ge1'][0], rho['null_ge1'][0])]}")

    res["wall_seconds"] = time.time() - t0
    write_json(out / "metrics.json", res)
    log(f"X2 done → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
