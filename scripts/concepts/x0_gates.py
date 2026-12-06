"""X0 (push 2): gates that decide what later results may claim. g* SDE sampling only.

(a) **Conditional breadth vs m.** For R real rows (random positions), condition G on each row's own suffix of
    length m (m ∈ {0, 1, 2, 4, 16, full}) and on the null, draw S SDE samples per condition. Report, per block,
    the conditional spread E‖Z − E[Z|c]‖² (within-condition variance, unbiased over the S samples) as a fraction
    of the unconditional data variance of that block. This shows where G models a distribution and where it
    regresses (Proposition 1 predicts → 0 as m → full).
(b) **t_lo.** g* path marginals vs forward-noised real latents at 12 noise levels, under the null (reference:
    real Ψ at random positions) and under m = 0 for a few frequent tokens (reference: real Ψ of that token, any
    position in [32, 255]). C2ST AUC on the full latent and on blocks ≥ 1, next to a random-half real-vs-real
    floor. t_lo = the smallest t from which every AUC stays within floor + 0.02.
(c) **SAE floor.** For the reference rows: Eleuther TopK SAE on the real MLP output m_b vs on decode(μ)'s m̂_b and
    on decoded DiT samples (full-prefix condition), per block: active-set precision / recall at k and activation
    correlation on the shared features. Decides which blocks the SAE arm (X1 swap, X5) may use.

Output ``<out>/x0/``: metrics.json, x0.pt.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from specdec_af.concepts import edits
from specdec_af.concepts.push2 import moment_gap, System, load_windows, psi_batched, random_positions, suffix_tokens
from specdec_af.concepts.system import DEFAULT_LDM, DEFAULT_OUT, DEFAULT_TOKENS, expand, write_json
from specdec_af.concepts.two_sample import c2st
from specdec_af.concepts.lm import slot

M_LIST = (0, 1, 2, 4, 16, -1)


def auc_set(x: torch.Tensor, y: torch.Tensor, nb: int, d: int, seed: int) -> dict:
    """C2ST on the whole latent and on blocks ≥ 1 (block 0 is mostly the token embedding)."""
    return {"all": c2st(x.flatten(1), y.flatten(1), seed=seed)["auc"],
            "ge1": c2st(x[:, 1:].flatten(1), y[:, 1:].flatten(1), seed=seed)["auc"]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ldm-checkpoint", default=DEFAULT_LDM)
    p.add_argument("--tokens-dir", default=DEFAULT_TOKENS)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--sae-dir", default=None)
    p.add_argument("--n-ref", type=int, default=4000, help="real rows at random val positions")
    p.add_argument("--rows", type=int, default=64, help="(a) conditions per m")
    p.add_argument("--samples", type=int, default=16, help="(a) SDE samples per condition")
    p.add_argument("--n-path", type=int, default=2000, help="(b) SDE paths per condition")
    p.add_argument("--tokens", nargs="*", default=[" the", ",", " and", " of"], help="(b) m = 0 cells")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parts", nargs="*", default=["a", "b", "c"])
    p.add_argument("--p-min", type=int, default=32, help="positions the models were trained on: [p_min, p_max]")
    p.add_argument("--p-max", type=int, default=255)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_ref, args.rows, args.samples, args.n_path, args.tokens, args.steps = 256, 8, 4, 128, [" the"], 20
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = System(args.ldm_checkpoint, dev)
    nb, d = S.n_blocks, S.d
    out = expand(args.out) / ("x0_smoke" if args.smoke else "x0")
    out.mkdir(parents=True, exist_ok=True)
    res = {"args": vars(args), **S.provenance(steps=args.steps)}
    log = lambda s: print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)

    # real reference rows (random val positions)
    seqs, T = random_positions(args.tokens_dir, "val", args.n_ref, seed=args.seed, p_min=args.p_min, p_max=args.p_max)
    win = load_windows(args.tokens_dir, "val", seqs)
    m_real = []
    ref = psi_batched(S, win, T, keep_rec=lambda rec, sl: m_real.append(slot(rec, "mlp_proj_out").cpu()))
    m_real = torch.cat(m_real)                                                 # [n_ref, nb, d_model]
    var_block = ref.var(0).sum(-1)                                             # [nb] unconditional data variance
    res["ref"] = {"n": int(len(T)), "var_block": var_block.tolist()}
    log(f"reference Ψ {tuple(ref.shape)}")

    if "a" in args.parts:
        rng = np.random.default_rng(args.seed + 1)
        rows = rng.choice(len(T), size=args.rows, replace=False)
        spread = {}
        for m in ("null", *M_LIST):
            toks = [[] if m == "null" else suffix_tokens(win[r], int(T[r]), m, S.W) for r in rows]
            cv = S.cv(toks, [int(T[r]) for r in rows])
            ci = torch.arange(len(rows)).repeat_interleave(args.samples)
            x = edits.sde_sample(cv, ci, steps=args.steps, seed=args.seed + 7).cpu().view(len(rows), args.samples, nb, d)
            within = x.var(1, unbiased=True).sum(-1).mean(0)                   # [nb]
            spread[str(m)] = (within / var_block).tolist()
            log(f"(a) m={m}: spread/var (blocks 0, 1, 7, 15) = "
                f"{[round(spread[str(m)][b], 3) for b in (0, 1, min(7, nb - 1), nb - 1)]}")
        # data analogue at m = 0: within-token variance of real Ψ for tokens with enough reference rows
        cur = win[np.arange(len(T)), T]
        vals, cnt = np.unique(cur, return_counts=True)
        within_data = [ref[torch.from_numpy(cur == v)].var(0).sum(-1) for v in vals[cnt >= 30]]
        res["a"] = {"spread_over_var": spread, "m_list": ["null", *M_LIST],
                    "data_m0_spread_over_var": (torch.stack(within_data).mean(0) / var_block).tolist()
                    if within_data else None, "data_m0_tokens": int((cnt >= 30).sum())}

    if "b" in args.parts:
        tgrid = [0.98, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02]
        from specdec_af.concepts.patterns import single_token_ids
        from specdec_af.data.corpus import load_tokenizer
        from specdec_af.models.family import SPEC
        tok_ids = single_token_ids(load_tokenizer(SPEC.hf_name), args.tokens)
        conds = [("null", [], None)] + [(w, [i], i) for w, i in zip(args.tokens, tok_ids)]
        res["b"] = {"t": tgrid, "cond": {}}
        for name, toks, tid in conds:
            if tid is None:
                real = ref
                Tc = torch.from_numpy(T[np.arange(args.n_path) % len(T)])
            else:   # real rows of this token at any position ≥ 32 in the reference windows (and more if needed)
                hit = np.argwhere(win[:, args.p_min:args.p_max + 1] == tid)
                hit = hit[np.random.default_rng(args.seed + 5).permutation(len(hit))[:2 * args.n_path]]
                if len(hit) < 64:
                    log(f"(b) {name!r}: only {len(hit)} real rows, skipped")
                    continue
                real = psi_batched(S, win[hit[:, 0]], hit[:, 1] + args.p_min)
                Tc = torch.from_numpy(hit[np.arange(args.n_path) % len(hit), 1] + args.p_min)
            cv = S.cv([toks] * args.n_path, Tc.tolist())
            _, kept, ts = edits.sde_sample(cv, torch.arange(args.n_path), steps=args.steps, seed=args.seed + 11,
                                           keep=tgrid)
            g = torch.Generator().manual_seed(args.seed + 13)
            rows_out = []
            for t in tgrid:
                tt = min(kept, key=lambda u: abs(u - t))
                perm = torch.randperm(len(real), generator=g)
                h = len(real) // 2
                ra, rb = real[perm[:h]], real[perm[h:]]
                noise = lambda z: (1 - tt) * z + tt * torch.randn(z.shape, generator=g)
                gen = kept[tt][:h].float()
                nra = noise(ra)
                rows_out.append({"t": tt, "gen": auc_set(gen, nra, nb, d, args.seed),
                                 "floor": auc_set(noise(rb[:len(ra)]), nra, nb, d, args.seed),
                                 "moments": moment_gap(gen.flatten(1), nra.flatten(1), nb)})
            ok = [r["t"] for r in rows_out if all(r["gen"][k] <= r["floor"][k] + 0.02 for k in ("all", "ge1"))]
            t_lo = None
            for r in rows_out:                         # t descending: first failure ends the faithful range
                if r["t"] in ok:
                    t_lo = r["t"]
                else:
                    break
            res["b"]["cond"][name] = {"rows": rows_out, "t_lo": t_lo, "n_real": int(len(real))}
            log(f"(b) {name!r}: t_lo = {t_lo}; AUC(all) by t = {[round(r['gen']['all'], 3) for r in rows_out]}")
            log(f"(b) {name!r}: var ratio gen/real (median over blocks) by t = "
                f"{[round(float(np.median(r['moments']['var_ratio'])), 3) for r in rows_out]}")

    if "c" in args.parts and args.sae_dir:
        from specdec_af.analysis.sae_baseline import load_sae
        n = min(1024, len(T))
        z_mu = ref[:n].to(dev)
        rec_vae = S.records(z_mu).cpu()
        toks = [suffix_tokens(win[r], int(T[r]), -1, S.W) for r in range(n)]
        cv = S.cv(toks, T[:n].tolist())
        rec_dit = S.records(edits.sde_sample(cv, torch.arange(n), steps=args.steps, seed=args.seed + 17)).cpu()
        per = []
        for b in range(nb):
            sae = load_sae(args.sae_dir, b, device=dev)
            ar, ir = sae.encode(m_real[:n, b].to(dev))
            row = {}
            for name, rec in (("vae", rec_vae), ("dit_full", rec_dit)):
                a2, i2 = sae.encode(slot(rec[:, b], "mlp_proj_out").to(dev))
                inter = (ir[:, :, None] == i2[:, None, :])                     # [n, k, k]
                hit_r, hit_2 = inter.any(2).float(), inter.any(1).float()
                row[name] = {"recall": float(hit_r.mean()), "precision": float(hit_2.mean()),
                             "recall_mass": float((ar * hit_r).sum() / ar.sum().clamp_min(1e-9))}
            per.append(row)
            del sae
            torch.cuda.empty_cache() if dev.type == "cuda" else None
            log(f"(c) block {b}: recall vae {row['vae']['recall']:.2f} dit {row['dit_full']['recall']:.2f}")
        res["c"] = {"per_block": per, "n": n}

    res["wall_seconds"] = time.time() - t0
    write_json(out / "metrics.json", res)
    log(f"X0 done → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
