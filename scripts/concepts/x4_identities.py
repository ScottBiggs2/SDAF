"""X4 (push 2): model-internal identities of the concept-algebra framework. g* SDE sampling only.

**Model world.** Y uniform over K cells (m = 0 tokens at T0; default the 7 weekdays). Given Y, a g* SDE path under
v_Y. Everything is computed on G's own joint law of (Y, path), with no data side. The readouts are therefore
statements about whether G's conditional velocities form one consistent family (what the theory assumes), not
about Llama.

1. **Marginal consistency (a model-internal t_lo).** For each cell and level t, the path state Z_t vs the
   forward-noised endpoint (1 − t)Z_0 + tε. At the optimum they have the same law. C2ST AUC vs a split-half floor.
2. **Markov defect.** If the v_y are conditional velocities of one condition-independent forward process, then
   given Z_t the earlier (noisier) state Z_{t'} (t' > t) carries no further information about Y. A probe on
   (Z_t, Z_{t'}) must not beat a probe on Z_t alone; reported as the held-out cross-entropy gap (nats).
3. **Martingale (in bins).** With M(z, t) the noise-conditioned probe posterior, E[M(Z_s, s) | Z_t] = M(Z_t, t) for
   s < t. It is tested on held-out model-world paths by binning M(Z_t, t) and comparing bin means of M(Z_s, s).
   (Branching each path under its own Y would condition on Y and test a different expectation, so plain paths are
   used.)
4. **K_t two ways.** The Girsanov integral ∫_t^1 (1−u)/u E‖v_a − v_b‖² du (``divergence.kt_integrand`` on
   forward-noised G endpoints) vs the probe log-ratio E_{κ_a^t}[log M_a − log M_b] (uniform prior). Agreement
   validates the estimator X3 rests on, on G's own law.

Output ``<out>/x4/``: metrics.json.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from specdec_af.concepts import divergence as dv
from specdec_af.concepts import edits
from specdec_af.concepts.empirical import u_grid_two_sided
from specdec_af.concepts import patterns as pt
from specdec_af.concepts.push2 import System, moment_gap
from specdec_af.concepts.system import DEFAULT_LDM, DEFAULT_OUT, WEEKDAYS, expand, write_json
from specdec_af.concepts.two_sample import c2st
from specdec_af.data.corpus import load_tokenizer
from specdec_af.models.family import SPEC


class Probe(nn.Module):
    """Noise-conditioned MLP: (z [B, D], t [B]) → K logits; optionally a second state (history probe)."""

    def __init__(self, D: int, K: int, hidden: int = 512, two: bool = False) -> None:
        super().__init__()
        self.two = two
        self.net = nn.Sequential(nn.Linear(D * (2 if two else 1) + 16, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, K))
        self.register_buffer("freq", torch.arange(1, 9).float() * np.pi)

    def forward(self, z, t, z2=None):
        te = torch.cat([torch.sin(t[:, None] * self.freq), torch.cos(t[:, None] * self.freq)], -1)
        x = torch.cat([z, z2, te], -1) if self.two else torch.cat([z, te], -1)
        return self.net(x)


def train_probe(X, T, Y, K, *, X2=None, steps=3000, lr=1e-3, seed=0, dev="cpu", val_frac=0.15, every=100):
    """AdamW probe with early stopping on a held-out slice of the training rows, then one temperature fitted on that
    slice. (DiT-B sanity: the unregularized probe overfit at t ≥ 0.9, with held-out CE up to 5 nats > log 7.)"""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    nv = max(1, int(val_frac * len(X)))
    iv, it = perm[:nv], perm[nv:]
    net = Probe(X.shape[1], K, two=X2 is not None).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)

    def val_logits():
        with torch.no_grad():
            return torch.cat([net(X[iv[s:s + 4096]].to(dev), T[iv[s:s + 4096]].to(dev),
                                  None if X2 is None else X2[iv[s:s + 4096]].to(dev)) for s in range(0, nv, 4096)])
    yv = Y[iv].to(dev)
    best, best_state = float("inf"), None
    for step in range(steps):
        b = it[torch.randint(0, len(it), (min(512, len(it)),), generator=g)]
        lo = net(X[b].to(dev), T[b].to(dev), None if X2 is None else X2[b].to(dev))
        loss = nn.functional.cross_entropy(lo, Y[b].to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % every == 0 or step == steps - 1:
            net.eval()
            v = float(nn.functional.cross_entropy(val_logits(), yv))
            net.train()
            if v < best:
                best, best_state = v, {k: x.detach().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    lv = val_logits()
    temps = torch.logspace(-1, 1.5, 61, device=dev)
    ce = torch.stack([nn.functional.cross_entropy(lv / tt, yv) for tt in temps])
    net.temp = float(temps[int(ce.argmin())])
    net.val_ce = float(ce.min())
    return net


@torch.no_grad()
def logp(net, X, T, X2=None, dev="cpu", bs=4096):
    tmp = getattr(net, "temp", 1.0)
    out = [(net(X[s:s + bs].to(dev), T[s:s + bs].to(dev), None if X2 is None else X2[s:s + bs].to(dev)) / tmp)
           .log_softmax(-1).cpu() for s in range(0, len(X), bs)]
    return torch.cat(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ldm-checkpoint", default=DEFAULT_LDM)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--words", nargs="*", default=WEEKDAYS)
    p.add_argument("--T0", type=int, default=128)
    p.add_argument("--n-paths", type=int, default=2048, help="model-world paths per cell (half train, half test)")
    p.add_argument("--levels", nargs="*", type=float, default=[0.98, 0.95, 0.92, 0.9, 0.87, 0.84, 0.8, 0.75, 0.7, 0.6, 0.5, 0.3, 0.1])
    p.add_argument("--probe-steps", type=int, default=4000)
    p.add_argument("--n-u", type=int, default=24)
    p.add_argument("--n-kt", type=int, default=128, help="endpoint samples per cell for the Girsanov integral")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.words, args.n_paths, args.levels, args.probe_steps, args.n_u, args.n_kt, args.steps = \
            args.words[:3], 32, [0.8, 0.5, 0.2], 50, 4, 8, 20
    t0 = time.time()
    log = lambda s: print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = System(args.ldm_checkpoint, dev, with_lm=False)
    tok = load_tokenizer(SPEC.hf_name)
    ids = pt.single_token_ids(tok, args.words)
    K = len(ids)
    cv = S.cv([[i] for i in ids], args.T0)
    out = expand(args.out) / ("x4_smoke" if args.smoke else "x4")
    out.mkdir(parents=True, exist_ok=True)
    res = {"args": vars(args), **S.provenance(steps=args.steps, T0=args.T0), "cells": args.words}

    # model-world paths, states kept at the levels
    Y = torch.arange(K).repeat_interleave(args.n_paths)
    x0, kept, _ = edits.sde_sample(cv, Y, steps=args.steps, seed=args.seed, keep=args.levels)
    x0 = x0.cpu()
    lv = sorted(kept, reverse=True)
    D = x0[0].numel()
    flat = {t: kept[t].flatten(1) for t in lv}
    log(f"paths: {len(Y)} × {len(lv)} levels")
    is_tr = (torch.arange(len(Y)) % args.n_paths) < args.n_paths // 2
    g = torch.Generator().manual_seed(args.seed + 1)

    # 1. marginal consistency: path state vs forward-noised endpoint, per level (cells pooled, labels kept balanced)
    cons = []
    for t in lv:
        fn = (1 - t) * x0.flatten(1) + t * torch.randn(x0.flatten(1).shape, generator=g)
        a = c2st(flat[t][is_tr], fn[~is_tr], seed=args.seed)["auc"]
        fl = c2st(fn[is_tr], ((1 - t) * x0.flatten(1) + t * torch.randn(x0.flatten(1).shape, generator=g))[~is_tr],
                  seed=args.seed)["auc"]
        cons.append({"t": t, "auc": a, "floor": fl, **moment_gap(flat[t], fn, x0.shape[1])})
    res["marginal_consistency"] = cons
    log(f"(1) path vs noised endpoint AUC = {[round(c['auc'], 3) for c in cons]}")
    log(f"(1) variance ratio path/noised (median over blocks) = "
        f"{[round(float(np.median(c['var_ratio'])), 3) for c in cons]}")

    # probe on path states at all levels (train half of the paths)
    Xtr = torch.cat([flat[t][is_tr] for t in lv])
    Ttr = torch.cat([torch.full((int(is_tr.sum()),), t) for t in lv])
    Ytr = Y[is_tr].repeat(len(lv))
    probe = train_probe(Xtr, Ttr, Ytr, K, steps=args.probe_steps, seed=args.seed, dev=dev)
    M = {t: logp(probe, flat[t][~is_tr], torch.full((int((~is_tr).sum()),), t), dev=dev) for t in lv}
    Yte = Y[~is_tr]
    res["probe_ce_by_t"] = {str(t): float(-M[t][torch.arange(len(Yte)), Yte].mean()) for t in lv}
    res["probe_temp"], res["log_K"] = probe.temp, float(np.log(K))
    log(f"probe CE by t = {[round(v, 3) for v in res['probe_ce_by_t'].values()]} (log K = {np.log(K):.3f}, "
        f"T = {probe.temp:.2f})")

    # 2. Markov defect: history probe (Z_t, Z_t') vs current probe, t' = the next noisier level
    mk = []
    for t_hi, t in zip(lv[:-1], lv[1:]):
        p_cur = train_probe(flat[t][is_tr], torch.full((int(is_tr.sum()),), t), Y[is_tr], K,
                            steps=args.probe_steps, seed=args.seed + 7, dev=dev)
        p_his = train_probe(flat[t][is_tr], torch.full((int(is_tr.sum()),), t), Y[is_tr], K, X2=flat[t_hi][is_tr],
                            steps=args.probe_steps, seed=args.seed + 7, dev=dev)
        nt = int((~is_tr).sum())
        ce_c = float(-logp(p_cur, flat[t][~is_tr], torch.full((nt,), t), dev=dev)[torch.arange(nt), Yte].mean())
        ce_h = float(-logp(p_his, flat[t][~is_tr], torch.full((nt,), t), X2=flat[t_hi][~is_tr], dev=dev)[torch.arange(nt), Yte].mean())
        mk.append({"t": t, "t_hist": t_hi, "ce_current": ce_c, "ce_history": ce_h, "defect_nats": ce_c - ce_h})
    res["markov"] = mk
    log(f"(2) Markov defect (nats) = {[round(m['defect_nats'], 4) for m in mk]}")

    # 3. martingale in bins: E[M(Z_s) | M(Z_t)] vs M(Z_t), per cell's own probability
    mart = []
    for t, s in zip(lv[:-1], lv[1:]):
        pt_, ps_ = M[t].exp(), M[s].exp()
        a, b = pt_.flatten(), ps_.flatten()
        edges = torch.quantile(a, torch.linspace(0, 1, 11))
        bins = torch.bucketize(a, edges[1:-1])
        dev_bins = [float((b[bins == k].mean() - a[bins == k].mean()).abs()) for k in range(10) if (bins == k).any()]
        se = [float(b[bins == k].std() / max(1, int((bins == k).sum())) ** 0.5) for k in range(10) if (bins == k).any()]
        mart.append({"t": t, "s": s, "max_abs_dev": max(dev_bins), "mean_abs_dev": float(np.mean(dev_bins)),
                     "median_se": float(np.median(se))})
    res["martingale"] = mart
    log(f"(3) martingale mean |dev| = {[round(m['mean_abs_dev'], 4) for m in mart]}")

    # 4. K_t two ways on forward-noised endpoints
    ends = [S.live.to_live(x0[Y == k][:args.n_kt].to(dev)) for k in range(K)]
    us = u_grid_two_sided(min(lv), 6, args.n_u, extra=lv)                      # dense near 1; probe levels included
    gv = torch.Generator().manual_seed(args.seed + 9)
    integ = dv.kt_integrand(ends, lambda x, u: cv.live_all(x, u, generator=gv), us, block_of=None,
                            generator=torch.Generator().manual_seed(args.seed + 10), batch=args.n_kt)
    K_gir = dv.k_from_integrand(us, integ).numpy()[..., 0]                       # [n_t, K, K]
    sel = [int(torch.argmin((us - t).abs())) for t in sorted(lv)]
    K_gir = K_gir[sel]                                                           # at the probe levels
    us = torch.tensor(sorted(lv), dtype=torch.float64)
    K_probe = np.zeros_like(K_gir)
    for k, t in enumerate(us.tolist()):
        for a in range(K):
            z = ends[a].cpu().double()
            xt = ((1 - t) * z + t * torch.randn(z.shape, generator=g, dtype=torch.float64)).float()
            lp_ = logp(probe, xt, torch.full((len(xt),), t), dev=dev)
            K_probe[k, a] = (lp_[:, a:a + 1] - lp_).mean(0).numpy()
    off = ~np.eye(K, dtype=bool)
    res["kt_two_ways"] = {"t": us.tolist(), "girsanov_median": np.median(K_gir[:, off], 1).tolist(),
                          "probe_median": np.median(K_probe[:, off], 1).tolist(),
                          "spearman_by_t": [float(np.corrcoef(np.argsort(np.argsort(K_gir[k][off])),
                                                              np.argsort(np.argsort(K_probe[k][off])))[0, 1])
                                            if K > 2 else float("nan") for k in range(len(us))]}
    log(f"(4) K_t median Girsanov / probe = "
        f"{[(round(a, 2), round(b, 2)) for a, b in zip(res['kt_two_ways']['girsanov_median'], res['kt_two_ways']['probe_median'])]}")
    res["wall_seconds"] = time.time() - t0
    write_json(out / "metrics.json", res)
    log(f"X4 done → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
