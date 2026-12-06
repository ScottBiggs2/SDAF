"""X1 (push 2): counterfactual edit benchmark with exact ground truth. g* SDE sampling only.

A real prompt p ends (at its scored position T) in a token from a swap family (weekday, month, pronoun,
number). p′ is p with x_T swapped to another family member. x_T is the last position, so the LM's
counterfactual logits are exact, and replacing r_b(p) by r_b(p′) reproduces them exactly
(``tests/test_concepts_llama.py``). Every method edits the residual stream entering block b at T and is scored by
KL(P_{p′} ‖ Q_edit) on the next-token distribution. **Gap closed** = 1 − mean KL(p′‖edit) / mean KL(p′‖p).

Methods (latent methods decode the edited latent and splice r̂_b = boundary_in + Σ_{l<b}(a_l + m_l)):
* ``vae_p`` / ``vae_q``: Ψ(p) / Ψ(p′) round trip. ``vae_q`` is the floor: the best any latent edit can reach.
* Every latent method is scored twice: the absolute splice r̂_b(edit), and the **delta splice** ``<name>|d``:
  r_b(p) + r̂_b(edit) − r̂_b(Ψ(p)), which cancels the reconstruction error shared by the edit and Ψ(p). On DiT-B sanity
  the absolute floor fell below zero gap from block 8 (weekday −0.29, b12 −3.2): r̂_b accumulates 2b decoded slot
  errors. ``vae_q|d`` is the delta-splice floor.
* ``sdedit_m{m}_t{t}``: SDEdit of Ψ(p) at level t under the partial condition c′ = (x′_{T−m..T}).
* ``pairsde_m{m}``: Ψ(p) + mean over K seeds of [G(c′) − G(c)], run with shared source and per-step noise.
* ``gdm_a{α}``: Ψ(p) + α·(E_G[Z|x′_T] − E_G[Z|x_T]) from G at t = 1 (two calls; the thesis's DiffMeans slice).
* ``ddm_a{α}``: the same with data cell means of Ψ (fit half).
* ``rdm_a{α}``: standard residual-stream DiffMeans steering, r_b += α·(r̄_b(w′) − r̄_b(w)) (fit half), live LM.
* ``sae_a{α}``: SAE feature swap on block b − 1's MLP output: subtract the row's active w-specific features,
  add α × the mean activation of the w′-specific ones (top ``--sae-k`` by mean-activation difference, fit half).

Output ``<out>/x1/``: metrics.json (per family, block, method), per_row.pt (KL per row for best-t analysis).
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
import torch

from specdec_af.concepts import edits
from specdec_af.concepts import patterns as pt
from specdec_af.concepts.lm import kl_rows, resid_from_record, slot
from specdec_af.concepts.push2 import System, load_windows, psi_batched, suffix_tokens
from specdec_af.concepts.system import DEFAULT_LDM, DEFAULT_OUT, DEFAULT_TOKENS, SWAP_FAMILIES, expand, write_json
from specdec_af.data.corpus import load_tokenizer
from specdec_af.models.family import SPEC


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ldm-checkpoint", default=DEFAULT_LDM)
    p.add_argument("--tokens-dir", default=DEFAULT_TOKENS)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--sae-dir", default=None)
    p.add_argument("--families", nargs="*", default=list(SWAP_FAMILIES))
    p.add_argument("--n-fit", type=int, default=256, help="rows per family for the DiffMeans / SAE fits")
    p.add_argument("--n-eval", type=int, default=256, help="rows per family scored")
    p.add_argument("--max-seqs", type=int, default=4_000_000, help="val sequences scanned for matches")
    p.add_argument("--blocks", nargs="*", type=int, default=[1, 4, 8, 12])
    p.add_argument("--ms", nargs="*", type=int, default=[0, 1, 4])
    p.add_argument("--tgrid", nargs="*", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    p.add_argument("--alphas", nargs="*", type=float, default=[0.5, 1.0, 1.5, 2.0, 3.0])
    p.add_argument("--pair-seeds", type=int, default=4)
    p.add_argument("--sae-k", type=int, default=8)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--p-min", type=int, default=32)
    p.add_argument("--p-max", type=int, default=255)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.families, args.n_fit, args.n_eval, args.max_seqs = args.families[:1], 16, 8, 200_000
        args.blocks, args.ms, args.tgrid, args.alphas, args.pair_seeds, args.steps = [1, 4], [0], [0.3, 1.0], [1.0], 1, 20
    t0 = time.time()
    log = lambda s: print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = System(args.ldm_checkpoint, dev)
    tok = load_tokenizer(SPEC.hf_name)
    out = expand(args.out) / ("x1_smoke" if args.smoke else "x1")
    out.mkdir(parents=True, exist_ok=True)
    saes = {}
    if args.sae_dir:
        from specdec_af.analysis.sae_baseline import load_sae
        saes = {b - 1: load_sae(args.sae_dir, b - 1, device=dev) for b in args.blocks if b >= 1}
    res = {"args": vars(args), **S.provenance(steps=args.steps), "families": {}}
    per_row = {}
    rng = np.random.default_rng(args.seed)

    for fam in args.families:
        words = SWAP_FAMILIES[fam]
        ids = pt.single_token_ids(tok, words)
        m = pt.scan(str(expand(args.tokens_dir) / "val.npy"), ids, list(range(args.p_min, args.p_max + 1)), max_seqs=args.max_seqs)
        # one match per sequence, balanced over words as far as the corpus allows
        _, first = np.unique(m.seq, return_index=True)
        m = m.take(first[rng.permutation(len(first))])
        need = args.n_fit + args.n_eval
        if len(m) < need:
            log(f"{fam}: only {len(m)} matches (< {need}); using them all")
        m = m.take(np.arange(min(len(m), need)))
        win = load_windows(args.tokens_dir, "val", m.seq)
        T = m.T.astype(np.int64)
        w = m.w.astype(np.int64)
        tgt = np.array([rng.choice([j for j in range(len(words)) if j != wi]) for wi in w])
        win_q = win.copy()
        win_q[np.arange(len(T)), T] = np.asarray(ids)[tgt]
        nf = min(args.n_fit, len(T) // 2)
        fit, ev = np.arange(nf), np.arange(nf, len(T))
        log(f"{fam}: {len(m)} rows (fit {len(fit)}, eval {len(ev)})")

        # -- fits: cell means of Ψ and r_b per word; SAE mean activations per word ------------------------
        r_fit, m_fit = [], []

        def grab(rec, sl):
            r_fit.append(torch.stack([resid_from_record(rec, b) for b in args.blocks], 1).cpu())
            m_fit.append(torch.stack([slot(rec[:, b - 1], "mlp_proj_out") for b in args.blocks if b >= 1], 1).cpu())
        psi_fit = psi_batched(S, win[fit], T[fit], batch=args.batch, keep_rec=grab)
        r_fit, m_fit = torch.cat(r_fit), torch.cat(m_fit)
        wf = torch.from_numpy(w[fit])
        mean_psi = torch.stack([psi_fit[wf == j].mean(0) if (wf == j).any() else torch.full_like(psi_fit[0], float("nan"))
                                for j in range(len(words))])
        mean_r = torch.stack([r_fit[wf == j].mean(0) if (wf == j).any() else torch.full_like(r_fit[0], float("nan"))
                              for j in range(len(words))])                    # [W, n_b, d_model]
        sae_feat = {}
        for k, b in enumerate([b for b in args.blocks if b >= 1]):
            if b - 1 not in saes:
                continue
            sae = saes[b - 1]
            dense = torch.zeros(len(words), sae.W_enc.shape[0], device=dev)
            cnt = torch.zeros(len(words), device=dev)
            for s0 in range(0, len(fit), 256):
                a, i = sae.encode(m_fit[s0:s0 + 256, k].to(dev))
                full = torch.zeros(a.shape[0], sae.W_enc.shape[0], device=dev).scatter_(1, i, a.float())
                dense.index_add_(0, wf[s0:s0 + 256].to(dev), full)
                cnt.index_add_(0, wf[s0:s0 + 256].to(dev), torch.ones(a.shape[0], device=dev))
            sae_feat[b] = dense / cnt.clamp_min(1)[:, None]
        # G's conditional means at t = 1 for m = 0 cells at each eval row's T (per row: its T)
        log(f"{fam}: fits done")

        stats = defaultdict(lambda: defaultdict(list))       # stats[b][method] → per-row KL(q‖edit)
        top1 = defaultdict(lambda: defaultdict(list))
        base_kl = []
        for s0 in range(0, len(ev), args.batch):
            rows = ev[s0:s0 + args.batch]
            B = len(rows)
            ids_p = torch.from_numpy(win[rows]).to(dev)
            ids_q = torch.from_numpy(win_q[rows]).to(dev)
            pos = torch.from_numpy(T[rows]).to(dev)
            lp, rp = S.tap.run(ids_p, pos)
            lq, rq = S.tap.run(ids_q, pos)
            base_kl.append(kl_rows(lq, lp).cpu())
            zp, _ = S.psi(ids_p, pos)
            zq, _ = S.psi(ids_q, pos)
            aq = lq.argmax(-1)

            def score(name, rec=None, *, add=None, mlp=None):
                """Splice and score at every block; ``rec`` decoded record, or live edits ``add`` / ``mlp``."""
                for k, b in enumerate(args.blocks):
                    if rec is not None:
                        le, _ = S.tap.run(ids_p, pos, resid={b: resid_from_record(rec, b)})
                    elif add is not None:
                        le, _ = S.tap.run(ids_p, pos, resid_add={b: add(k, b)})
                    else:
                        if b < 1 or (b - 1) not in saes:
                            continue
                        le, _ = S.tap.run(ids_p, pos, mlp={b - 1: mlp(k, b)})
                    stats[b][name].append(kl_rows(lq, le).cpu())
                    top1[b][name].append((le.argmax(-1) == aq).float().cpu())

            rec_p = S.records(zp)

            def latent(name, z):
                """Absolute splice r̂_b(edit), and the delta splice r_b(p) + r̂_b(edit) − r̂_b(Ψ(p)) (``name|d``): the
                shared VAE reconstruction error cancels, so only the edit's decoded difference reaches the LM."""
                rec = rec_p if z is zp else S.records(z)
                score(name, rec)
                if z is not zp:
                    score(f"{name}|d", add=lambda k, b: resid_from_record(rec, b) - resid_from_record(rec_p, b))

            latent("vae_p", zp)
            latent("vae_q", zq)
            Ts = pos.tolist()
            for mm in args.ms:
                c_new = [suffix_tokens(win_q[r], int(T[r]), mm, S.W) for r in rows]
                c_old = [suffix_tokens(win[r], int(T[r]), mm, S.W) for r in rows]
                cv_new = S.cv(c_new, Ts)
                ci = torch.arange(B)
                for t in args.tgrid:
                    latent(f"sdedit_m{mm}_t{t:g}", edits.sdedit(cv_new, ci, zp, t, steps=args.steps,
                                                                seed=args.seed + 100 + s0))
                cv_old = S.cv(c_old, Ts)
                delta = 0
                for k in range(args.pair_seeds):          # paired: same seed → shared source + per-step noise
                    sd = args.seed + 1000 + 37 * k + s0
                    delta = delta + (edits.sde_sample(cv_new, ci, steps=args.steps, seed=sd)
                                     - edits.sde_sample(cv_old, ci, steps=args.steps, seed=sd))
                latent(f"pairsde_m{mm}", zp + delta / args.pair_seeds)
                if mm == 0:
                    g_dm = edits.cond_mean(cv_new, ci) - edits.cond_mean(cv_old, ci)
            wq, wp = torch.from_numpy(tgt[rows]), torch.from_numpy(w[rows])
            d_dm = (mean_psi[wq] - mean_psi[wp]).to(dev)
            d_r = (mean_r[wq] - mean_r[wp]).to(dev)                  # [B, n_b, d_model]
            for a in args.alphas:
                if 0 in args.ms:
                    latent(f"gdm_a{a:g}", zp + a * g_dm)
                latent(f"ddm_a{a:g}", zp + a * torch.nan_to_num(d_dm))
                score(f"rdm_a{a:g}", add=lambda k, b, a=a: a * torch.nan_to_num(d_r[:, k]))
                if sae_feat:
                    def mlp_edit(k, b, a=a):
                        sae, F = saes[b - 1], sae_feat[b]
                        diff = F[wq.to(dev)] - F[wp.to(dev)]                 # [B, n_feat]
                        f_plus = diff.topk(args.sae_k, -1).indices
                        f_minus = (-diff).topk(args.sae_k, -1).indices

                        def fn(mv):
                            act, idx = sae.encode(mv)
                            dense = torch.zeros(mv.shape[0], sae.W_enc.shape[0], device=mv.device).scatter_(1, idx, act.float())
                            rm = torch.gather(dense, 1, f_minus)
                            add = a * torch.gather(F[wq.to(dev)], 1, f_plus)
                            Wd = sae.W_dec.float()
                            return mv - (rm[..., None] * Wd[f_minus]).sum(1) + (add[..., None] * Wd[f_plus]).sum(1)
                        return fn
                    score(f"sae_a{a:g}", mlp=mlp_edit)
            log(f"{fam}: eval rows {s0 + B}/{len(ev)}")

        base = torch.cat(base_kl)
        fam_res = {"words": words, "n_eval": int(len(ev)), "kl_q_p_mean": float(base.mean()), "blocks": {}}
        per_row[fam] = {"base": base, "kl": {}, "w": w[ev], "tgt": tgt[ev], "T": T[ev]}
        for b in args.blocks:
            rows_b = {}
            for name, v in stats[b].items():
                kl = torch.cat(v)
                rows_b[name] = {"kl_mean": float(kl.mean()), "gap_closed": float(1 - kl.mean() / base.mean()),
                                "top1_q": float(torch.cat(top1[b][name]).mean())}
                per_row[fam]["kl"][(b, name)] = kl
            # best SDEdit t per m (by mean KL) — compared with X3's split times
            best = {}
            for mm in args.ms:
                cands = {t: rows_b[f"sdedit_m{mm}_t{t:g}"]["kl_mean"] for t in args.tgrid
                         if f"sdedit_m{mm}_t{t:g}" in rows_b}
                if cands:
                    best[str(mm)] = min(cands, key=cands.get)
            fam_res["blocks"][str(b)] = {"methods": rows_b, "best_sdedit_t": best}
        res["families"][fam] = fam_res
        fl = {b: (round(fam_res['blocks'][str(b)]['methods']['vae_q']['gap_closed'], 3),
                  round(fam_res['blocks'][str(b)]['methods']['vae_q|d']['gap_closed'], 3)) for b in args.blocks}
        log(f"{fam}: KL(p′‖p) = {fam_res['kl_q_p_mean']:.3f}; floor gap-closed (absolute, delta) by block = {fl}")

    res["wall_seconds"] = time.time() - t0
    write_json(out / "metrics.json", res)
    torch.save(per_row, out / "per_row.pt")
    log(f"X1 done → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
