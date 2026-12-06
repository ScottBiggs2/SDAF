"""Figures + LaTeX tables for the Llama-1B VAE / DiT-B fidelity evals (notebook: llama1b_eval_plan_1202.md).

Reads the fidelity outputs (a local mirror of ``$SDAF_OUT/eval/fidelity_1202``: ``summary.json`` per run) and writes
``figures/llama1b_eval_1202/<set>/*.{pdf,png}`` + ``figures/llama1b_eval_1202/tables/*.tex``. Figures whose runs are
missing are skipped with a note, so the script can be re-run as the follow-up jobs land.

Style (Scott, 12-04): large fonts; one centered title per figure, main terms capitalized; no subtitles / captions;
brief legends. Colours follow the entity across every figure (dataviz reference palette, fixed slot order).

    python scripts/figures/llama1b_eval.py --root <mirror of fidelity_1202> [--out figures/llama1b_eval_1202]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402

# ---------------------------------------------------------------------------------------------------- style
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
# entity -> colour (dataviz reference categorical slots, light mode; identity never by colour alone: lines also
# carry markers / dashes)
C = {"VAE": "#2a78d6", "DiT": "#eb6834", "SAE": "#1baf7a", "Noise": "#eda100", "Mean": "#e87ba4",
     "Zero": "#008300", "DiT (No Prompt)": "#6250d6", "Real": MUTED}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6",
                                                     "#1c5cab", "#104281", "#0d366b"])
L = 16
SETS = {"owt_glp": "OWT", "wikitext": "WikiText", "val": "Val", "lambada": "LAMBADA"}

plt.rcParams.update({
    "font.size": 20, "axes.titlesize": 24, "axes.labelsize": 21, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "legend.fontsize": 18, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2.5, "lines.markersize": 9,
    "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42, "font.family": "DejaVu Sans",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
})

METRIC = {  # key in summary.json token entries -> (axis / colourbar label, log scale?, file tag)
    "dce": ("ΔCE (nats)", True, "dce"),
    "ppl_ratio": ("PPL Ratio", True, "ppl"),
    "kl_pq": ("KL (nats)", True, "kl"),
    "acceptance": ("Acceptance α", False, "acceptance"),
}


def _legend_below(ax) -> None:
    """Legend under the axis (never over the data), as many columns as fit."""
    h, _ = ax.get_legend_handles_labels()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=min(len(h), 3))


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {out / name}.{{pdf,png}}")


def title(fig_or_ax, text: str) -> None:
    fig_or_ax.set_title(text, loc="center", pad=14, fontweight="bold")


# ---------------------------------------------------------------------------------------------------- data
class Run:
    """One ``summary.json`` (a run directory under the mirror root)."""

    def __init__(self, path: Path):
        self.path = path
        self.s = json.loads(path.read_text())

    def tok(self, cond: str, key: str, band: str = "late") -> dict | None:
        t = self.s.get("token", {}).get(cond, {}).get(band)
        if t is None:
            return None
        v = t.get(key)
        return v if isinstance(v, dict) else ({"est": v} if v is not None else None)

    def est(self, cond: str, key: str, band: str = "late") -> float:
        v = self.tok(cond, key, band)
        return float("nan") if v is None else float(v["est"])


def load(root: Path, *parts: str) -> Run | None:
    p = root.joinpath(*parts, "summary.json")
    return Run(p) if p.exists() else None


# ---------------------------------------------------------------------------------------------------- plots
def _plain_log_ticks(axis, lo: float, hi: float) -> None:
    """1-2-5 ticks as plain numbers on a log axis (no 10^k labels)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ticks = [m * 10.0**e for e in range(-4, 5) for m in (1, 2, 3, 5) if lo <= m * 10.0**e <= hi]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))


def heatmap(rows: list[tuple[str, list[float]]], *, metric: str, ttl: str, out: Path, name: str,
            xlabel: str = "Block", fmt=None) -> None:
    rows = [(r, v) for r, v in rows if np.isfinite(v).any()]
    if not rows:
        print(f"  skip {name}: no data")
        return
    label, log, _ = METRIC.get(metric, (metric, False, metric))
    M = np.array([v for _, v in rows], dtype=float)
    finite = M[np.isfinite(M)]
    if log:
        lo = max(np.nanmin(finite[finite > 0]) if (finite > 0).any() else 1e-3, 1e-3)
        if metric == "ppl_ratio":   # ratio: log of (ratio) around 1; show ratio - 1 would hide < 1, keep LogNorm
            lo = max(np.nanmin(finite), 1.0 + 1e-3)
        norm = LogNorm(vmin=lo, vmax=np.nanmax(finite))
        Mc = np.clip(M, lo, None)
    else:
        norm, Mc = Normalize(vmin=np.nanmin(finite), vmax=np.nanmax(finite)), M
    fig, ax = plt.subplots(figsize=(19, 1.05 * len(rows) + 2.6))
    im = ax.imshow(Mc, aspect="auto", cmap=SEQ, norm=norm)
    fmt = fmt or (lambda x: f"{x:.2f}" if abs(x) < 10 else f"{x:.1f}")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                shade = norm(Mc[i, j])
                ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=14,
                        color="#ffffff" if shade > 0.55 else INK)
    ax.set_yticks(range(len(rows)), [r for r, _ in rows])
    ax.set_xticks(range(M.shape[1]), [str(j) for j in range(M.shape[1])])
    ax.set_xlabel(xlabel)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    if log:
        _plain_log_ticks(cb.ax.yaxis, norm.vmin, norm.vmax)
    cb.set_label(label)
    cb.outline.set_visible(False)
    title(ax, ttl)
    save(fig, out, name)


def curves(series: list[tuple[str, list[float], dict]], *, metric: str, ttl: str, out: Path, name: str,
           xlabel: str = "Through Block") -> None:
    series = [s for s in series if np.isfinite(s[1]).any()]
    if not series:
        print(f"  skip {name}: no data")
        return
    label, log, _ = METRIC.get(metric, (metric, False, metric))
    fig, ax = plt.subplots(figsize=(12, 7.5))
    for lab, y, st in series:
        ax.plot(range(len(y)), y, label=lab, **({"marker": "o"} | st))
    if log:
        ax.set_yscale("log")
        ys = np.concatenate([np.asarray(s[1], float) for s in series])
        ys = ys[np.isfinite(ys) & (ys > 0)]
        _plain_log_ticks(ax.yaxis, ys.min() * 0.9, ys.max() * 1.1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(label)
    ax.set_xticks(range(0, L, 3))
    ax.grid(True, axis="y")
    _legend_below(ax)
    title(ax, ttl)
    save(fig, out, name)


def bars(groups: list[str], series: list[tuple[str, list[float], list[tuple], dict]], *, ylabel: str, ttl: str,
         out: Path, name: str) -> None:
    """Grouped bars with bootstrap CIs; ``series`` = (label, values, [(lo, hi)], style)."""
    series = [s for s in series if np.isfinite(s[1]).any()]
    if not series:
        print(f"  skip {name}: no data")
        return
    n = len(series)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(13, 7.5))
    x = np.arange(len(groups))
    for k, (lab, y, ci, st) in enumerate(series):
        y = np.array(y, dtype=float)
        err = np.array([[v - lo, hi - v] for v, (lo, hi) in zip(y, ci)]).T
        ax.bar(x + (k - (n - 1) / 2) * w, y, w * 0.92, label=lab, yerr=err, capsize=4,
               error_kw={"elinewidth": 1.5, "ecolor": INK2}, **st)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=n)   # below the axis: never over a bar
    title(ax, ttl)
    save(fig, out, name)


# ---------------------------------------------------------------------------------------------------- figures
def _row(run: Run, pattern: str, metric: str, band: str = "late") -> list[float]:
    return [run.est(pattern.format(b=b), metric, band) for b in range(L)]


def fig_heatmaps(root: Path, out: Path, sets: list[str]) -> None:
    for st in sets:
        o, ds = out / st, SETS[st]
        main, mlp = load(root, "main", st), load(root, "mlp", st)
        fdb = load(root, "fd_blocks_B", "fd_docs")
        if main is not None:
            rows_def = [("VAE", "vae.B{b}"), ("DiT", "dit.B{b}"), ("Noise (Iso)", "noise_iso.B{b}"),
                        ("Noise (Cov)", "noise_cov.B{b}"), ("Mean", "meanabl.B{b}"), ("Zero", "zero.B{b}")]
            for m, (_, _, tag) in METRIC.items():
                heatmap([(r, _row(main, p, m)) for r, p in rows_def], metric=m,
                        ttl=f"Single-Block {METRIC[m][0].split(' (')[0]}, {ds}", out=o, name=f"heat_write_{tag}")
            slot_rows = []
            for src, lab in (("vae_tf", "VAE"), ("dit", "DiT")):
                for g, gl in (("ln1", "Attention In"), ("kv", "Keys/Values"), ("gateup", "Gate/Up")):
                    slot_rows.append((f"{lab} {gl}", _row(main, f"{src}.B{{b}}:{g}", "dce")))
                slot_rows.append((f"{lab} Write", _row(main, ("vae" if src == "vae_tf" else src) + ".B{b}", "dce")))
            if any(np.isfinite(v).any() for r, v in slot_rows if not r.endswith("Write")):   # full preset only
                heatmap(slot_rows, metric="dce", ttl=f"Slot-Group ΔCE, {ds}", out=o, name="heat_slots_dce")
        if mlp is not None:
            rows_def = [("SAE", "sae.B{b}:mlp"), ("VAE", "vae.B{b}:mlp"), ("DiT", "dit.B{b}:mlp"),
                        ("Noise (SAE Norm)", "noise_cov_sae.B{b}:mlp"), ("Mean", "meanabl.B{b}:mlp"),
                        ("Zero", "zero.B{b}:mlp")]
            for m, (_, _, tag) in METRIC.items():
                heatmap([(r, _row(mlp, p, m)) for r, p in rows_def], metric=m,
                        ttl=f"MLP-Output {METRIC[m][0].split(' (')[0]}, {ds}", out=o, name=f"heat_mlp_{tag}")
            rec = mlp.s.get("mlp_recon", {})
            fvu = [(lab, [float(x["est"]) for x in rec[src]["fvu"]]) for src, lab in
                   (("sae", "SAE"), ("vae_tf", "VAE"), ("dit", "DiT")) if src in rec]
            heatmap(fvu, metric="FVU", ttl=f"MLP-Output FVU, {ds}", out=o, name="heat_mlp_fvu")
        if st == "owt_glp" and fdb is not None:
            fd = fdb.s.get("fd", {})
            rows = [(lab, [fd.get(f"cond:{p.format(b=b)}@L15", {}).get("fd_raw", math.nan) for b in range(L)])
                    for lab, p in (("VAE", "vae.B{b}"), ("DiT", "dit.B{b}"), ("SAE", "sae.B{b}:mlp"),
                                   ("Noise (Cov)", "noise_cov.B{b}"), ("Mean", "meanabl.B{b}"))]
            heatmap(rows, metric="FD (raw, layer 15)", ttl="Single-Block FD", out=out / "fd", name="heat_fd_treated")
            rows = [(lab, [fd.get(f"{src}@L{b}", {}).get("fd_raw", math.nan) for b in range(L)])
                    for lab, src in (("VAE", "vae_tf"), ("DiT", "dit"), ("DiT (No Prompt)", "dit_null"),
                                     ("SAE", "sae"), ("Real", "real_B"))]
            heatmap(rows, metric="FD (raw)", ttl="Residual FD by Layer", out=out / "fd", name="heat_fd_layers",
                    xlabel="Layer")


def fig_chains(root: Path, out: Path, sets: list[str]) -> None:
    VAEc, DiTc, SAEc, NZc = C["VAE"], C["DiT"], C["SAE"], C["Noise"]
    for st in sets:
        o, ds = out / st, SETS[st]
        main, mlp = load(root, "main", st), load(root, "mlp", st)
        ncw, ncm = load(root, "noise_chains_write", st), load(root, "noise_chains_mlp", st)
        for m, (lab, _, tag) in METRIC.items():
            short = lab.split(" (")[0]
            if main is not None:
                s = [("VAE (Free)", _row(main, "vae.P{b}", m), {"color": VAEc}),
                     ("VAE (Clean In)", _row(main, "vae_tf.P{b}", m), {"color": VAEc, "ls": "--", "marker": "s"}),
                     ("DiT", _row(main, "dit.P{b}", m), {"color": DiTc, "marker": "D"})]
                if ncw is not None:
                    s.append(("Noise", _row(ncw, "noise_cov.P{b}", m), {"color": NZc, "ls": ":", "marker": "^"}))
                curves(s, metric=m, ttl=f"Stack {short}, {ds}", out=o, name=f"chain_write_{tag}")
            if mlp is not None:
                s = [("SAE", _row(mlp, "sae.P{b}:mlp", m), {"color": SAEc, "marker": "v"}),
                     ("VAE (Free)", _row(mlp, "vae.P{b}:mlp", m), {"color": VAEc}),
                     ("VAE (Clean In)", _row(mlp, "vae_tf.P{b}:mlp", m), {"color": VAEc, "ls": "--", "marker": "s"}),
                     ("DiT", _row(mlp, "dit.P{b}:mlp", m), {"color": DiTc, "marker": "D"})]
                if ncm is not None:
                    s.append(("Noise", _row(ncm, "noise_cov_sae.P{b}:mlp", m), {"color": NZc, "ls": ":", "marker": "^"}))
                curves(s, metric=m, ttl=f"MLP-Output Stack {short}, {ds}", out=o, name=f"chain_mlp_{tag}")


def fig_wholesale(root: Path, out: Path) -> None:
    runs = {st: load(root, "main", st) for st in SETS}
    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        return
    groups = [SETS[k] for k in runs]
    spec = [("VAE (Clean In)", "vae_tf.P15", {"color": C["VAE"], "hatch": "//", "edgecolor": SURFACE}),
            ("VAE (Free)", "vae.P15", {"color": C["VAE"]}),
            ("DiT", "dit.P15", {"color": C["DiT"]})]
    readout = [("VAE", "vae.T", {"color": C["VAE"]}), ("DiT", "dit.T", {"color": C["DiT"]})]
    for m, (lab, _, tag) in METRIC.items():
        short = lab.split(" (")[0]
        for nm, sp, ttl in (("stack", spec, f"Complete Stack {short}"), ("readout", readout, f"Terminal Readout {short}")):
            ser = []
            for sl, cond, sty in sp:
                v = [runs[k].tok(cond, m) or {"est": math.nan} for k in runs]
                ser.append((sl, [x["est"] for x in v], [(x.get("lo", x["est"]), x.get("hi", x["est"])) for x in v], sty))
            bars(groups, ser, ylabel=lab, ttl=ttl, out=out / "stack", name=f"{nm}_{tag}")


def fig_sampler(root: Path, out: Path) -> None:
    sd = root / "sampler"
    if not sd.exists():
        print("  skip sampler figures: no sampler runs")
        return
    conds = [("Block 0", "dit.B0"), ("Block 7", "dit.B7"), ("Block 15", "dit.B15"), ("All Blocks", "dit.F"),
             ("Readout", "dit.T")]
    styles = [{"marker": "o"}, {"marker": "s"}, {"marker": "D"}, {"marker": "^"}, {"marker": "v"}]
    cols = [C["VAE"], C["DiT"], C["SAE"], C["Noise"], C["DiT (No Prompt)"]]
    for kind, xs, tagf, xl, nm, ttl in (
            ("steps", [5, 10, 20, 50, 100], lambda x: f"ode_s{x}_w1.0_seed0", "Sampling Steps", "kl_vs_steps",
             "DiT KL vs Sampling Steps"),
            ("cfg", [1.0, 1.5, 2.0, 3.0], lambda x: f"ode_s50_w{x}_seed0", "Guidance Weight", "kl_vs_guidance",
             "DiT KL vs Guidance Weight")):
        fig, ax = plt.subplots(figsize=(12, 7.5))
        any_ = False
        for (lab, cond), sty, col in zip(conds, styles, cols):
            ys = []
            for x in xs:
                r = load(sd, tagf(x), "owt_glp")
                ys.append(r.est(cond, "kl_pq") if r else math.nan)
            if np.isfinite(ys).any():
                any_ = True
                ax.plot(xs, ys, label=lab, color=col, **sty)
        if not any_:
            plt.close(fig)
            continue
        if kind == "cfg":
            ax.set_xticks(xs, [f"{x:g}" for x in xs])
        if kind == "steps":
            ax.set_xscale("log")
            ax.set_xticks(xs, [str(x) for x in xs])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yscale("log")
        ys = np.array([l.get_ydata() for l in ax.get_lines()], float).ravel()
        ys = ys[np.isfinite(ys) & (ys > 0)]
        _plain_log_ticks(ax.yaxis, ys.min() * 0.9, ys.max() * 1.1)
        ax.set_xlabel(xl)
        ax.set_ylabel("KL (nats)")
        ax.grid(True, axis="y")
        _legend_below(ax)
        title(ax, ttl)
        save(fig, out / "sampler", nm)
    # ODE vs SDE, 3 seeds each: mean +- sd over seeds of the per-run estimate
    ser = []
    for smp, lab, sty in (("ode", "ODE", {"color": C["DiT"]}), ("sde", "SDE", {"color": C["DiT"], "hatch": "//",
                                                                           "edgecolor": SURFACE})):
        vals = [[(load(sd, f"{smp}_s50_w1.0_seed{s}", "owt_glp") or None) for s in range(3)]]
        per = []
        for _, cond in conds:
            xs = [r.est(cond, "kl_pq") for r in vals[0] if r is not None]
            per.append(xs)
        mu = [float(np.mean(x)) if x else math.nan for x in per]
        sdv = [float(np.std(x, ddof=1)) if len(x) > 1 else 0.0 for x in per]
        ser.append((lab, mu, [(m_ - s_, m_ + s_) for m_, s_ in zip(mu, sdv)], sty))
    bars([c[0] for c in conds], ser, ylabel="KL (nats)", ttl="ODE vs SDE Sampling", out=out / "sampler",
         name="ode_vs_sde_kl")


def fig_position(root: Path, out: Path, sets: list[str]) -> None:
    pd = root / "position"
    specs = {
        "main": [("pos_single", "ΔCE vs Position, Single Block",
                  [("VAE, Block 7", "vae.B7", {"color": C["VAE"]}), ("DiT, Block 7", "dit.B7", {"color": C["DiT"]}),
                   ("VAE, Block 15", "vae.B15", {"color": C["VAE"], "ls": "--", "marker": "s"}),
                   ("DiT, Block 15", "dit.B15", {"color": C["DiT"], "ls": "--", "marker": "D"})]),
                 ("pos_stack", "ΔCE vs Position, Complete Stack",
                  [("VAE (Clean In)", "vae_tf.P15", {"color": C["VAE"], "ls": "--", "marker": "s"}),
                   ("VAE (Free)", "vae.P15", {"color": C["VAE"]}), ("DiT", "dit.P15", {"color": C["DiT"], "marker": "D"})])],
        "mlp": [("pos_mlp", "MLP-Output ΔCE vs Position",
                 [("SAE", "sae.B7:mlp", {"color": C["SAE"], "marker": "v"}), ("VAE", "vae.B7:mlp", {"color": C["VAE"]}),
                  ("DiT", "dit.B7:mlp", {"color": C["DiT"], "marker": "D"})])],
    }
    for st in sets:
        for kind, figs in specs.items():
            f = pd / f"{kind}_{st}.json"
            if not f.exists():
                continue
            J = json.loads(f.read_text())
            e = np.array(J["edges"], float)
            x = 0.5 * (e[:-1] + e[1:])
            for name, ttl, ser in figs:
                fig, ax = plt.subplots(figsize=(12, 7.5))
                for lab, cond, sty in ser:
                    c = J["curves"].get(cond)
                    if c is None:
                        continue
                    y, se = np.array(c["mean"], float), np.array(c["se"], float)
                    ok = np.array(c["n_seq"]) >= 20
                    ax.plot(x[ok], y[ok], label=lab, **({"marker": "o", "markersize": 6} | sty))
                    ax.fill_between(x[ok], (y - 1.96 * se)[ok], (y + 1.96 * se)[ok], color=sty["color"], alpha=0.15,
                                    lw=0)
                ax.set_xlabel("Token Position")
                ax.set_ylabel("ΔCE (nats)")
                ax.grid(True, axis="y")
                _legend_below(ax)
                title(ax, f"{ttl}, {SETS[st]}")
                save(fig, out / st, name)


# ---------------------------------------------------------------------------------------------------- tables
def _cell(v: dict | None, nd: int = 3) -> str:
    if v is None or not np.isfinite(v.get("est", math.nan)):
        return "--"
    return f"{v['est']:.{nd}f}"


def tab_headline(root: Path, out: Path) -> None:
    rows = [("Teacher (bf16)", "teacher_bf16"), ("VAE, Block 0", "vae.B0"), ("DiT, Block 0", "dit.B0"),
            ("VAE, Block 7", "vae.B7"), ("DiT, Block 7", "dit.B7"), ("SAE, Block 7 (MLP)", "sae.B7:mlp"),
            ("Noise (Cov), Block 7", "noise_cov.B7"), ("Mean, Block 7", "meanabl.B7"),
            ("VAE, Block 15", "vae.B15"), ("DiT, Block 15", "dit.B15"),
            ("VAE, Stack (Clean In)", "vae_tf.P15"), ("VAE, Stack (Free)", "vae.P15"), ("DiT, Stack", "dit.P15"),
            ("DiT, Stack (No Prompt)", "dit_null.F"), ("VAE, Readout", "vae.T"), ("DiT, Readout", "dit.T")]
    keys = [("dce", "$\\Delta$CE"), ("ppl_ratio", "PPL ratio"), ("kl_pq", "KL"), ("acceptance", "$\\alpha$"),
            ("top1", "Top-1")]
    out.mkdir(parents=True, exist_ok=True)
    for st, ds in SETS.items():
        r = load(root, "main", st)
        if r is None:
            continue
        lines = ["\\begin{tabular}{l" + "r" * len(keys) + "}", "\\toprule",
                 "Condition & " + " & ".join(k[1] for k in keys) + " \\\\", "\\midrule"]
        for lab, cond in rows:
            if cond not in r.s.get("token", {}):
                continue
            lines.append(lab + " & " + " & ".join(_cell(r.tok(cond, k)) for k, _ in keys) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (out / f"headline_{st}.tex").write_text("\n".join(lines) + "\n")
        print(f"  wrote {out / f'headline_{st}.tex'}")


def tab_lambada(root: Path, out: Path) -> None:
    r = load(root, "main", "lambada")
    if r is None or "lambada_item_acc" not in r.s:
        return
    acc = r.s["lambada_item_acc"]
    rows = [("Teacher (bf16)", "teacher_bf16"), ("SAE, Block 7 (MLP)", "sae.B7:mlp"), ("VAE, Block 7", "vae.B7"),
            ("DiT, Block 7", "dit.B7"), ("Mean, Block 7", "meanabl.B7"), ("VAE, Block 15", "vae.B15"),
            ("DiT, Block 15", "dit.B15"), ("VAE, Readout", "vae.T"), ("VAE, Stack (Clean In)", "vae_tf.P15"),
            ("VAE, Stack (Free)", "vae.P15"), ("DiT, Stack", "dit.P15"), ("DiT, Readout", "dit.T")]
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Condition & Accuracy & $\\Delta$Acc & Target $\\Delta$CE \\\\",
             "\\midrule", f"Clean & {float(acc['clean']):.3f} & -- & -- \\\\"]
    for lab, cond in rows:
        a = acc.get(cond)
        if a is None:
            continue
        d = a.get("dacc", {})
        lines.append(f"{lab} & {a.get('acc', float('nan')):.3f} & {_cell(d if isinstance(d, dict) else {'est': d})}"
                     f" & {_cell(r.tok(cond, 'dce', 'target'))} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "lambada.tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote {out / 'lambada.tex'}")


def tab_fd_glp(root: Path, out: Path) -> None:
    r = load(root, "fd", "fd_docs")
    if r is None:
        return
    fd = r.s.get("fd", {})
    rows = [("Real vs Real", "real_B", "0.22"), ("SAE", "sae", "1.99"), ("VAE", "vae_tf", "--"),
            ("DiT", "dit", "0.53--0.68 (GLP)"), ("DiT (No Prompt)", "dit_null", "--")]
    lines = ["\\begin{tabular}{lrrl}", "\\toprule", "Source & FD (raw) & FD (std.) & GLP Table 1 \\\\", "\\midrule"]
    for lab, src, glp in rows:
        v = fd.get(f"{src}@L7")
        if v:
            lines.append(f"{lab} & {v['fd_raw']:.2f} & {v['fd']:.1f} & {glp} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "fd_glp.tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote {out / 'fd_glp.tex'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("figures/llama1b_eval_1202"))
    ap.add_argument("--sets", nargs="+", default=["owt_glp", "wikitext", "lambada"])
    a = ap.parse_args()
    fig_heatmaps(a.root, a.out, a.sets)
    fig_chains(a.root, a.out, a.sets)
    fig_wholesale(a.root, a.out)
    fig_sampler(a.root, a.out)
    fig_position(a.root, a.out, a.sets)
    tab_headline(a.root, a.out / "tables")
    tab_lambada(a.root, a.out / "tables")
    tab_fd_glp(a.root, a.out / "tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
