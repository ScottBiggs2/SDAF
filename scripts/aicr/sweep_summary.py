"""Summarise the VAE capacity sweep into ``sweep_vae_v3.json`` (+ a printed table). Plan artifact A5b.

Reads, per arm run dir ``<train_root>/sweep_<tag>_<arm>/``: ``training_summary.json`` (final val, wall time, params),
``training_log.csv`` (step rate, last-window recon/KL), ``inflight.jsonl`` (last in-flight row, if any), and the arm's
``<sweep_root>/<tag>/<arm>/eval/metrics.json`` (``python -m specdec_af.evaluate``: val top-1 agreement, active units,
KL per block). Missing files are reported as null, never guessed.

    python scripts/aicr/sweep_summary.py --train-root $SDAF_OUT/train --sweep-root $SDAF_OUT/sweep --tag vae_v3 \
        --arms base_d256 d512_w4096 d512_w4096_r3 d1024_w4096 --out $SDAF_OUT/sweep/vae_v3/sweep_vae_v3.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _last_jsonl(p: Path):
    try:
        lines = [ln for ln in p.read_text().splitlines() if ln.strip()]
        return json.loads(lines[-1]) if lines else None
    except (OSError, json.JSONDecodeError):
        return None


def _csv_tail(p: Path, n: int = 20) -> dict | None:
    try:
        with open(p) as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        return None
    if len(rows) < 2:
        return None
    tail = rows[-n:]
    mean = lambda k: sum(float(r[k]) for r in tail) / len(tail)  # noqa: E731
    return {"step": int(float(rows[-1]["step"])), "recon_loss": mean("recon_loss"), "kl_loss": mean("kl_loss"),
            "total_loss": mean("total_loss")}


def _eval_val(metrics: dict | None) -> dict | None:
    if not metrics:
        return None
    val = (metrics.get("splits") or {}).get("val") or {}
    cond = (val.get("conditions") or {}).get("qz_mean") or {}
    lat = metrics.get("latent") or val.get("latent") or {}
    au = lat.get("active_units_block")
    return {"top1_agreement": cond.get("top1_agreement"), "top5_overlap": cond.get("top5_overlap"),
            "kl_teacher_student": cond.get("kl_teacher_student"), "recon_cosine": cond.get("recon_cosine"),
            "active_units_block": au, "active_units_total": sum(au) if au else None,
            "kl_block": lat.get("kl_block")}


def summarise(train_root: Path, sweep_root: Path, tag: str, arms: list[str]) -> dict:
    out = {"tag": tag, "arms": {}}
    for arm in arms:
        run = train_root / f"sweep_{tag}_{arm}"
        summ = _read_json(run / "training_summary.json") or {}
        cfg = summ.get("config") or {}
        out["arms"][arm] = {
            "run_dir": str(run), "complete": summ.get("complete"), "steps": summ.get("n_steps_completed"),
            "wall_seconds": summ.get("wall_seconds"), "n_params": summ.get("n_params"),
            "d_latent": cfg.get("d_latent"), "train_tail": _csv_tail(run / "training_log.csv"),
            "final_val": summ.get("final_val"), "inflight_last": _last_jsonl(run / "inflight.jsonl"),
            "eval_val": _eval_val(_read_json(sweep_root / tag / arm / "eval" / "metrics.json")),
        }
        w, s = out["arms"][arm]["wall_seconds"], out["arms"][arm]["steps"]
        out["arms"][arm]["sec_per_step"] = (w / s) if w and s else None
    ranked = [(a, d["eval_val"]["top1_agreement"]) for a, d in out["arms"].items()
              if d["eval_val"] and d["eval_val"]["top1_agreement"] is not None]
    out["ranking_by_val_top1"] = [a for a, _ in sorted(ranked, key=lambda t: -t[1])]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--sweep-root", required=True)
    ap.add_argument("--tag", default="vae_v3")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = summarise(Path(a.train_root), Path(a.sweep_root), a.tag, a.arms)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"{'arm':<16}{'steps':>8}{'s/step':>9}{'val top1':>10}{'AU total':>10}{'recon':>9}{'KL':>9}")
    for arm, d in res["arms"].items():
        ev, tt = d["eval_val"] or {}, d["train_tail"] or {}
        f = lambda v, fmt: (format(v, fmt) if v is not None else "-")  # noqa: E731
        print(f"{arm:<16}{f(d['steps'], '>8')}{f(d['sec_per_step'], '9.3f')}{f(ev.get('top1_agreement'), '10.4f')}"
              f"{f(ev.get('active_units_total'), '>10')}{f(tt.get('recon_loss'), '9.4f')}{f(tt.get('kl_loss'), '9.4f')}")
    print("ranking by val top-1:", res["ranking_by_val_top1"], "->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
