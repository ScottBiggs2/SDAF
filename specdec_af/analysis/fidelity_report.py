"""Aggregate one :mod:`specdec_af.analysis.fidelity` set run (``arrays.npz`` + ``raw.json``) into ``summary.json`` and
``summary.md``. CPU only; re-runnable (``python -m specdec_af.analysis.fidelity_report <set_out_dir>``).

Statistics: every headline number is a ratio of per-sequence sums with a 95% sequence-cluster bootstrap CI
(:func:`specdec_af.analysis.stats.cluster_bootstrap`); differences are paired (treated and clean share tokens).
Bands: ``all`` (every scored position), ``late`` (position >= 32, the VAE / DiT training range), ``target`` (LAMBADA
target tokens, when the set has them).
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

from specdec_af.analysis.stats import cluster_bootstrap, cluster_bootstrap_stat

LATE = 32
N_BOOT = 2000
NOISE = ("noise_iso", "noise_cov", "noise_iso_sae", "noise_cov_sae")
MEAN_KEYS = ("kl_pq", "kl_qp", "tv", "top1", "top5", "top10", "gold_top1")


def _per_seq(values: np.ndarray, seq: np.ndarray, S: int) -> np.ndarray:
    return np.bincount(seq, weights=values.astype(np.float64), minlength=S)


def _ci(num, den=None, fn=None, n_boot=N_BOOT) -> dict:
    return cluster_bootstrap(torch.as_tensor(num), None if den is None else torch.as_tensor(den), n_boot=n_boot, fn=fn)


def _dppl(ce_t: np.ndarray, ce_c: np.ndarray, cnt: np.ndarray) -> dict:
    cols = torch.as_tensor(np.stack([ce_t, ce_c, cnt], 1))
    return cluster_bootstrap_stat(cols, lambda s: torch.exp(s[:, 0] / s[:, 2]) - torch.exp(s[:, 1] / s[:, 2]),
                                  n_boot=N_BOOT)


def token_summary(tok: dict, clean_ce: np.ndarray, clean_gold: np.ndarray, seq: np.ndarray, sel: np.ndarray, S: int) -> dict:
    """Headline metrics of one condition on the positions ``sel`` (bool) — paired with clean."""
    if sel.sum() == 0:
        return {}
    sq = seq[sel]
    cnt = _per_seq(np.ones(sel.sum()), sq, S)
    ce_t, ce_c = _per_seq(tok["ce"][sel], sq, S), _per_seq(clean_ce[sel], sq, S)
    out = {"n_tokens": int(sel.sum()), "ce": float(ce_t.sum() / cnt.sum()), "ce_clean": float(ce_c.sum() / cnt.sum())}
    out["ppl"], out["ppl_clean"] = math.exp(out["ce"]), math.exp(out["ce_clean"])
    out["dce"] = _ci(ce_t - ce_c, cnt)
    out["ppl_ratio"] = _ci(ce_t - ce_c, cnt, fn=math.exp)
    out["dppl"] = _dppl(ce_t, ce_c, cnt)
    for k in MEAN_KEYS:
        if k in tok:
            out[k] = _ci(_per_seq(tok[k][sel], sq, S), cnt)
    if "tv" in tok:
        a = out["tv"]
        out["acceptance"] = {kk: (1 - a[kk] if kk in ("est", "lo", "hi") else a[kk]) for kk in a}
        out["acceptance"]["lo"], out["acceptance"]["hi"] = 1 - a["hi"], 1 - a["lo"]
    if "gold_top1" in tok:
        out["dgold_top1"] = _ci(_per_seq(tok["gold_top1"][sel] - clean_gold[sel], sq, S), cnt)
    if "rank_teacher" in tok:
        r = tok["rank_teacher"][sel]
        out["rank_teacher_median"] = float(np.median(r))
        out["rank_teacher_lt10"] = float((r < 10).mean())
        out["rank_gold_median"] = float(np.median(tok["rank_gold"][sel]))
    # PPL alignment across sequences: log-PPL treated vs clean
    ok = cnt > 0
    if ok.sum() >= 3:
        x, y = ce_c[ok] / cnt[ok], ce_t[ok] / cnt[ok]
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        slope, icpt = np.polyfit(x, y, 1)
        out["ppl_align"] = {"pearson_logppl": float(np.corrcoef(x, y)[0, 1]),
                            "spearman_logppl": float(np.corrcoef(rx, ry)[0, 1]),
                            "slope": float(slope), "intercept": float(icpt), "n_seqs": int(ok.sum())}
    return out


def _fmt(d: dict | None, k: str = "est", p: int = 3) -> str:
    if not d or not isinstance(d, dict) or not np.isfinite(d.get("est", np.nan)):
        return "—"
    return f"{d['est']:.{p}f} [{d['lo']:.{p}f}, {d['hi']:.{p}f}]"


def report(out_dir: Path | str) -> Path:
    out_dir = Path(out_dir)
    A = dict(np.load(out_dir / "arrays.npz"))
    raw = json.loads((out_dir / "raw.json").read_text())
    meta = raw["meta"]
    seq, pos, tgt = A["index/seq"].astype(np.int64), A["index/pos"], A["index/target"].astype(bool)
    ids = A["seq/ids"].astype(np.int64)
    S = int(ids.max()) + 1 if ids.size else 0
    clean_ce, clean_gold = A["tok/clean/ce"], A["tok/clean/gold_top1"]
    bands = {"all": np.ones_like(seq, dtype=bool), "late": pos >= LATE}
    if tgt.any():
        bands["target"] = tgt
    conds = [c for c in meta["conditions"]]
    res: dict = {"meta": meta, "bands": list(bands), "token": {}, "single": {}, "per_layer": {}, "derived": {}}

    # ---- @all conditions -------------------------------------------------------------------------------------
    tokc = {c: {k.split("/", 2)[2]: v for k, v in A.items() if k.startswith(f"tok/{c}/")} for c in conds}
    for c in conds:
        if c == "clean" or c.endswith("@p") or not tokc.get(c):
            continue
        res["token"][c] = {b: token_summary(tokc[c], clean_ce, clean_gold, seq, sel, S) for b, sel in bands.items()}

    # ---- @p conditions, paired with the matching @all condition on the same positions ------------------------
    T_max = int(pos.max()) + 1 if pos.size else 1
    key_all = seq * T_max + pos
    order = np.argsort(key_all)
    for c in conds:
        if not c.endswith("@p"):
            continue
        d = {k.split("/", 2)[2]: v for k, v in A.items() if k.startswith(f"single/{c}/")}
        if not d or "_seq" not in d:
            continue
        k_s = d["_seq"].astype(np.int64) * T_max + d["_pos"].astype(np.int64)
        j = order[np.searchsorted(key_all, k_s, sorter=order)]
        sq = seq[j]
        cnt = _per_seq(np.ones(len(j)), sq, S)
        r = {"n_tokens": int(len(j)), "dce": _ci(_per_seq(d["ce"] - clean_ce[j], sq, S), cnt),
             "kl_pq": _ci(_per_seq(d["kl_pq"], sq, S), cnt), "top1": _ci(_per_seq(d["top1"], sq, S), cnt)}
        base = c[:-2]
        if base in tokc and tokc[base]:
            ta = tokc[base]
            r["dce_at_all_same_pos"] = _ci(_per_seq(ta["ce"][j] - clean_ce[j], sq, S), cnt)
            r["kl_at_all_same_pos"] = _ci(_per_seq(ta["kl_pq"][j], sq, S), cnt)
            r["dce_all_minus_p"] = _ci(_per_seq(ta["ce"][j] - d["ce"], sq, S), cnt)
        res["single"][c] = r

    # ---- per-layer / per-block measures from per-sequence sums -----------------------------------------------
    n_score, n_probe = A.get("seq/n_score"), A.get("seq/n_probe")

    def by_layer(num_key, den, nb=500):
        if num_key not in A:
            return None
        num = A[num_key]
        if num.ndim == 3:
            num = num.mean(-1)           # attention: mean over heads
        return [_ci(num[:, l], den if den.ndim == 1 else den[:, l], n_boot=nb) for l in range(num.shape[1])]

    for c in conds:
        pl = {}
        for k, den in (("lens_kl", n_probe), ("lens_top1", n_probe), ("res_rel", n_score), ("res_cos", n_score),
                       ("drift_kl", n_probe), ("attn_kl", n_score)):
            v = by_layer(f"seq/{c}/{k}", den) if den is not None else None
            if v is not None:
                pl[k] = v
        if f"seq/{c}/res_sq" in A and "seq/clean/res_var" in A:
            num, den = A[f"seq/{c}/res_sq"], A["seq/clean/res_var"]
            pl["fvu"] = [_ci(num[:, l], den[:, l], n_boot=500) for l in range(num.shape[1])]
        if pl:
            res["per_layer"][c] = pl
    recon = {}
    for k in A:
        m = re.match(r"seq/recon/(\w+)/sq$", k)
        if m:
            src = m[1]
            sq, nx = A[k].sum(0), A[f"seq/recon/{src}/nx"].sum(0)
            cs, n = A[f"seq/recon/{src}/cos"].sum(0), A[f"seq/recon/{src}/n"].sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                recon[src] = {"nmse": (sq / nx).tolist(), "cos": (cs / n).tolist()}
    res["recon_per_slot"] = recon
    lat = {}
    for k in A:
        m = re.match(r"seq/lat/(\w+)/(nll|mahal)$", k)
        if m and "seq/recon/vae_tf/n" in A:
            n = A["seq/recon/vae_tf/n"][:, :, 1].sum(0)    # ln_1_out: present at every block
            lat.setdefault(m[1], {})[m[2]] = (A[k].sum(0) / n).tolist()
    res["latent_scores"] = lat
    mlp = {}
    for k in A:
        m = re.match(r"seq/mlp/(\w+)/sq$", k)
        if m:
            src, g = m[1], (lambda kk, _s=m[1]: A[f"seq/mlp/{_s}/{kk}"])
            L_ = g("sq").shape[1]
            mlp[src] = {"fvu": [_ci(g("sq")[:, l], g("dm")[:, l], n_boot=500) for l in range(L_)],
                        "nmse": [_ci(g("sq")[:, l], g("nx")[:, l], n_boot=500) for l in range(L_)],
                        "cos": [_ci(g("cos")[:, l], g("n")[:, l], n_boot=500) for l in range(L_)]}
    res["mlp_recon"] = mlp
    if "seq/rate/vae" in A and "seq/mlp/vae_tf/n" in A:
        n = A["seq/mlp/vae_tf/n"].sum(0)
        res["vae_rate_nats"] = (A["seq/rate/vae"].sum(0) / n).tolist()

    # ---- derived: % CE recovered vs ablation, VAE / noise KL ratio ---------------------------------------------
    sel = bands["late"] if bands["late"].any() else bands["all"]
    sq_ = seq[sel]
    cnt = _per_seq(np.ones(sel.sum()), sq_, S)
    for c in conds:
        m = re.match(r"(\w+)\.B(\d+)(:mlp)?$", c)
        if not m or c not in tokc or not tokc[c]:
            continue
        b, suf = m[2], m[3] or ""
        d: dict = {}
        for abl in ("meanabl", "zero"):
            a = f"{abl}.B{b}{suf}"
            if a in tokc and tokc[a] and m[1] not in ("meanabl", "zero"):
                num = _per_seq(tokc[a]["ce"][sel] - tokc[c]["ce"][sel], sq_, S)
                den = _per_seq(tokc[a]["ce"][sel] - clean_ce[sel], sq_, S)
                d[f"frac_recovered_vs_{abl}"] = _ci(num, den)
                d[f"ablation_dce_{abl}"] = float(den.sum() / cnt.sum())
                d[f"frac_recovered_vs_{abl}_stable"] = bool(den.sum() / cnt.sum() >= 0.1)
        for nz in NOISE:
            a = f"{nz}.B{b}{suf}"
            if a in tokc and tokc[a] and m[1] in ("vae", "vae_tf", "dit", "sae"):
                d[f"kl_ratio_vs_{nz}"] = _ci(_per_seq(tokc[c]["kl_pq"][sel], sq_, S),
                                             _per_seq(tokc[a]["kl_pq"][sel], sq_, S))
        if d:
            res["derived"][c] = d

    # ---- LAMBADA item accuracy (one item per sequence; all target tokens greedy-correct) ----------------------
    if "target" in bands:
        tsel = bands["target"]
        n_t = _per_seq(np.ones(tsel.sum()), seq[tsel], S)
        has = n_t > 0
        clean_item = (_per_seq(clean_gold[tsel], seq[tsel], S) == n_t)[has]
        acc = {"clean": float(clean_item.mean()), "n_items": int(has.sum())}
        for c in res["token"]:
            if "gold_top1" in tokc[c]:
                it = (_per_seq(tokc[c]["gold_top1"][tsel], seq[tsel], S) == n_t)[has]
                acc[c] = {"acc": float(it.mean()), "dacc": _ci((it.astype(float) - clean_item.astype(float)))}
        res["lambada_item_acc"] = acc
    res["fd"], res["latent_fd"], res["consistency"] = raw.get("fd"), raw.get("latent_fd"), raw.get("consistency")
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    md = out_dir / "summary.md"
    md.write_text(render_md(res))
    return md


def render_mlp(res: dict, band: str) -> list[str]:
    """MLP-out -> MLP-out, VAE vs SAE (vs DiT): per block, data level and functional, like for like."""
    mr, tok, der = res.get("mlp_recon") or {}, res["token"], res["derived"]
    if not mr:
        return []
    nb = len(next(iter(mr.values()))["fvu"])
    srcs = [s for s in ("sae", "vae_tf", "dit", "dit_null", "vae_sample", "dit_shuf") if s in mr]
    L = ["## MLP output → MLP output, per block (VAE vs SAE)\n",
         "Data level: reconstruction of the block's MLP output (down_proj out) at every substituted position. "
         "FVU = Σ‖m̂ − m‖² / Σ‖m − m̄‖² (m̄ = calibration mean, the SAE convention); `vae_tf` = decode(μ) of the "
         "clean chunk (= the live round trip at a single block).\n",
         "| block | " + " | ".join(f"FVU `{s}`" for s in srcs) + " | " + " | ".join(f"cos `{s}`" for s in srcs) + " |",
         "|---|" + "---|" * (2 * len(srcs))]
    for b in range(nb):
        L.append(f"| {b} | " + " | ".join(_fmt(mr[s]["fvu"][b]) for s in srcs) + " | "
                 + " | ".join(_fmt(mr[s]["cos"][b]) for s in srcs) + " |")
    if res.get("vae_rate_nats"):
        r = res["vae_rate_nats"]
        L.append(f"\nVAE rate KL(q(z|C)‖N(0,I)) per block, nats (bits): "
                 + ", ".join(f"{x:.0f} ({x / math.log(2):.0f})" for x in r)
                 + ". The 512-d latent codes the whole 31,744-d chunk, not m alone. SAE: k = 32 of 131,072 latents "
                 "per block for m alone (indices ≲ log2 C(131072, 32) ≈ 426 bits + 32 values).\n")
    rows = [(b, {s: tok.get(f"{s}.B{b}:mlp", {}).get(band) for s in ("sae", "vae", "dit")}) for b in range(nb)]
    if any(any(v.values()) for _, v in rows):
        L.append(f"Functional (band `{band}`): replace m_b only (a_b live) at every substituted position.\n")
        L.append("| block | ΔCE `sae` | ΔCE `vae` | ΔCE `dit` | KL `sae` | KL `vae` | KL `dit` | "
                 "% rec. vs zero `sae` | `vae` | KL ratio vs SAE-norm noise `sae` | `vae` | zero-abl ΔCE |")
        L.append("|---|" + "---|" * 11)
        for b, v in rows:
            dz = der.get(f"sae.B{b}:mlp", {}) or der.get(f"vae.B{b}:mlp", {})
            L.append(f"| {b} | " + " | ".join(_fmt((v[s] or {}).get("dce")) for s in ("sae", "vae", "dit")) + " | "
                     + " | ".join(_fmt((v[s] or {}).get("kl_pq")) for s in ("sae", "vae", "dit")) + " | "
                     + " | ".join(_fmt(der.get(f"{s}.B{b}:mlp", {}).get("frac_recovered_vs_zero")) for s in ("sae", "vae"))
                     + " | " + " | ".join(_fmt(der.get(f"{s}.B{b}:mlp", {}).get("kl_ratio_vs_noise_iso_sae"))
                                          for s in ("sae", "vae"))
                     + f" | {dz.get('ablation_dce_zero', float('nan')):.3f} |")
        L.append("")
    ch = [(b, {s: tok.get(f"{s}.P{b}:mlp", {}).get(band) for s in ("sae", "vae", "vae_tf", "dit")}) for b in range(nb)]
    if any(any(v.values()) for _, v in ch):
        L.append(f"Chains (band `{band}`): m-only splices at every block 0..b (free-running for `sae` / `vae`).\n")
        L.append("| through block | ΔCE `sae` | `vae` | `vae_tf` | `dit` | top-1 `sae` | `vae` | `vae_tf` | `dit` |")
        L.append("|---|" + "---|" * 8)
        for b, v in ch:
            if any(v.values()):
                L.append(f"| {b} | " + " | ".join(_fmt((v[s] or {}).get("dce")) for s in v) + " | "
                         + " | ".join(_fmt((v[s] or {}).get("top1")) for s in v) + " |")
        L.append("")
    return L


def render_md(res: dict) -> str:
    meta = res["meta"]
    s = meta["set"]
    L = []
    L.append(f"# Fidelity: `{s['name']}`  ({meta['n_seqs']} sequences, sub_min {s['sub_min']})\n")
    for k in ("model", "vae", "dit", "sae"):
        if k in meta:
            L.append(f"- {k}: `{json.dumps(meta[k], default=str)}`")
    L.append(f"- wall {meta.get('wall_s', 0):.0f} s; CIs: 95% sequence-cluster bootstrap, paired vs clean.\n")
    band = "late" if any("late" in v and v["late"] for v in res["token"].values()) else "all"
    for b in res["bands"]:
        L.append(f"## Token metrics, band `{b}`\n")
        L.append("| condition | ΔCE (nats) | PPL ratio | ΔPPL | KL(P‖Q) | top-1 | top-5 | top-10 | acceptance | Δgold acc |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for c, v in res["token"].items():
            r = v.get(b) or {}
            if not r:
                continue
            L.append(f"| `{c}` | {_fmt(r.get('dce'))} | {_fmt(r.get('ppl_ratio'))} | {_fmt(r.get('dppl'), p=2)} | "
                     f"{_fmt(r.get('kl_pq'))} | {_fmt(r.get('top1'))} | {_fmt(r.get('top5'))} | {_fmt(r.get('top10'))} | "
                     f"{_fmt(r.get('acceptance'))} | {_fmt(r.get('dgold_top1'))} |")
        first = next(iter(res["token"].values()), {}).get(b, {})
        if first:
            L.append(f"\nclean: CE {first['ce_clean']:.4f}, PPL {first['ppl_clean']:.3f}, {first['n_tokens']} tokens\n")
    if res["single"]:
        L.append("## Single position (@p) vs all positions on the same positions\n")
        L.append("| condition | ΔCE @p | ΔCE @all (same pos) | @all − @p | KL @p | top-1 @p |")
        L.append("|---|---|---|---|---|---|")
        for c, r in res["single"].items():
            L.append(f"| `{c}` | {_fmt(r.get('dce'))} | {_fmt(r.get('dce_at_all_same_pos'))} | "
                     f"{_fmt(r.get('dce_all_minus_p'))} | {_fmt(r.get('kl_pq'))} | {_fmt(r.get('top1'))} |")
        L.append("")
    if res["derived"]:
        L.append(f"## Derived (band `{band}`)\n")
        L.append("| condition | % CE recovered vs mean-abl | vs zero-abl | KL ratio vs iso noise | vs cov noise |")
        L.append("|---|---|---|---|---|")
        for c, d in res["derived"].items():
            def fr(k):
                v = d.get(k)
                return _fmt(v) + ("" if d.get(f"{k}_stable", True) else " (unstable)")
            L.append(f"| `{c}` | {fr('frac_recovered_vs_meanabl')} | {fr('frac_recovered_vs_zero')} | "
                     f"{_fmt(d.get('kl_ratio_vs_noise_iso'))} | {_fmt(d.get('kl_ratio_vs_noise_cov'))} |")
        L.append("")
    al = [(c, v.get("all", {}).get("ppl_align")) for c, v in res["token"].items()]
    al = [(c, a) for c, a in al if a]
    if al:
        L.append("## PPL alignment across sequences (log-PPL treated vs clean, band `all`)\n")
        L.append("| condition | Pearson | Spearman | slope | intercept |")
        L.append("|---|---|---|---|---|")
        for c, a in al:
            L.append(f"| `{c}` | {a['pearson_logppl']:.3f} | {a['spearman_logppl']:.3f} | {a['slope']:.3f} | {a['intercept']:.3f} |")
        L.append("")
    if res.get("lambada_item_acc"):
        acc = res["lambada_item_acc"]
        L.append(f"## LAMBADA item accuracy (clean {acc['clean']:.4f}, {acc['n_items']} items)\n")
        L.append("| condition | acc | Δacc |")
        L.append("|---|---|---|")
        for c, v in acc.items():
            if isinstance(v, dict):
                L.append(f"| `{c}` | {v['acc']:.4f} | {_fmt(v['dacc'])} |")
        L.append("")
    L += render_mlp(res, band)
    if res.get("fd"):
        L.append("## Fréchet distance of the residual (ref = real group A): per-dim standardized, and raw\n")
        L.append("| source @ layer | FD (standardized) | FD (raw) | n_ref | n |")
        L.append("|---|---|---|---|---|")
        for k, v in sorted(res["fd"].items(), key=lambda kv: (kv[0].split("@")[1], kv[0])):
            raw_ = f"{v['fd_raw']:.3f}" if "fd_raw" in v else "—"
            L.append(f"| `{k}` | {v['fd']:.3f} | {raw_} | {v['n_ref']} | {v['n']} |")
        L.append("\nGLP Llama1B layer 7 (quoted): real-vs-real 0.22, SAE 1.99, GLP 0.53–0.68 (different data, base model).\n")
    if res.get("latent_fd"):
        L.append("## Latent Fréchet distance per block (standardized by calibration μ statistics)\n")
        srcs = sorted({k.split("@")[0] for k in res["latent_fd"]})
        nb = 1 + max(int(k.split("@b")[1]) for k in res["latent_fd"])
        L.append("| source | " + " | ".join(f"b{b}" for b in range(nb)) + " |")
        L.append("|---|" + "---|" * nb)
        for sname in srcs:
            L.append(f"| `{sname}` | " + " | ".join(f"{res['latent_fd'].get(f'{sname}@b{b}', {}).get('fd', float('nan')):.2f}"
                                                    for b in range(nb)) + " |")
        L.append("")
    if res.get("latent_scores"):
        L.append("## DiT / sampled latents under the clean posterior (mean per dim; per block)\n")
        for src, d in res["latent_scores"].items():
            for k, v in d.items():
                L.append(f"- `{src}` {k}: " + ", ".join(f"{x:.2f}" for x in v))
        L.append("")
    if res.get("recon_per_slot"):
        from specdec_af.models.chunk_index import SLOT_NAMES
        L.append("## Per-slot reconstruction (NMSE, mean over blocks where present)\n")
        L.append("| source | " + " | ".join(SLOT_NAMES) + " |")
        L.append("|---|" + "---|" * len(SLOT_NAMES))
        for src, d in res["recon_per_slot"].items():
            arr = np.array(d["nmse"], dtype=float)
            L.append(f"| `{src}` | " + " | ".join(f"{np.nanmean(arr[:, j]):.3f}" if np.isfinite(arr[:, j]).any() else "—"
                                                  for j in range(arr.shape[1])) + " |")
        L.append("")
    if res.get("per_layer"):
        L.append("## Per-layer drift (selected): latent-drift KL, residual FVU, lens KL at the last layer\n")
        L.append("| condition | drift KL (mean over blocks) | FVU @ last | lens KL @ last | attention KL (mean) |")
        L.append("|---|---|---|---|---|")
        for c, pl in res["per_layer"].items():
            dk = np.nanmean([x["est"] for x in pl["drift_kl"]]) if "drift_kl" in pl else np.nan
            fv = pl["fvu"][-1]["est"] if "fvu" in pl else np.nan
            lk = pl["lens_kl"][-1]["est"] if "lens_kl" in pl else np.nan
            ak = np.nanmean([x["est"] for x in pl["attn_kl"]]) if "attn_kl" in pl else np.nan
            L.append(f"| `{c}` | {dk:.4f} | {fv:.4f} | {lk:.4f} | {ak:.4f} |")
        L.append("")
    if res.get("consistency"):
        L.append("## Weight-identity consistency of decoded traces (median rel. error)\n")
        for src, c in res["consistency"].items():
            L.append(f"- `{src}`: intra {c['intra_median']:.4g}, cross {c['cross_median']:.4g}, n {c['n_items']}")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(report(p))
