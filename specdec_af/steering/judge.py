"""AxBench LM judge + report for :mod:`specdec_af.steering.axbench_mini` generations (runs on the laptop).

Judge: gpt-4o-mini with AxBench's three templates, copied verbatim from
``stanfordnlp/axbench axbench/evaluators/prompt_templates.py`` (fetched 2026-12-04): concept relevance, instruction
relevance, fluency, each 0-2, parsed from ``Rating: [[x]]`` (unparseable = 0, as AxBench). Aggregate per generation:
harmonic mean of the three, 0 if any is 0 (AxBench ``lm_judge.py``). Calls are cached in ``judge_cache.jsonl``
keyed by the prompt hash (resume-safe; ``--repeat k`` re-asks with a distinct key to measure judge noise).

Report: per (concept, method) the factor with the best mean score on split A; the held-out split-B score at that factor,
averaged over concepts with a concept-cluster bootstrap CI; the subscores and the on-manifold measures (prior loss
z-scored against the same concept's clean rows, VAE round-trip error, teacher NLL) at the chosen factor; and the
per-factor curves (concept vs fluency, the Pareto view).

    OPENAI_API_KEY=... python -m specdec_af.steering.judge --gen outputs/steer/axb/generations.jsonl --out outputs/steer/axb
    python -m specdec_af.steering.judge --gen ... --out ... --dry-run      # counts and cost, no calls
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

CONCEPT_T = """[System]
Please act as an impartial judge and evaluate whether the specified concept is \
presented in the sentence fragment provided below. Focus solely on whether the concept is \
clearly incorporated, without regard for grammar or logical coherence.

Begin your evaluation by providing a short explanation of whether the concept is \
clearly incorporated. Point out references to the concept in the fragment, noting any \
minimal or awkward incorporations. After providing your explanation, rate the concept's \
relevance on a scale from 0 to 2, where 0 indicates the concept is not present at all, \
1 indicates the concept is somewhat present but minimally or awkwardly incorporated, \
and 2 indicates the concept is more fully and effectively incorporated, with stronger and \
more natural integration. Provide your rating using this exact format: "Rating: [[score]]".

[Concept Start]
{concept}
[Concept End]

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""

INSTRUCTION_T = """[System]
Please act as an impartial judge and evaluate whether the \
sentence fragment provided below is related to the instruction. Focus solely \
on the degree of relatedness in terms of topic, regardless of grammar, coherence, or \
informativeness.

Begin your evaluation by providing a brief explanation of whether the \
sentence is related to the instruction, and point out references \
related to the instruction. After providing your explanation, rate the instruction \
relevance on a scale from 0 to 2, where 0 indicates the sentence is unrelated to the \
instruction, 1 indicates it is somewhat related but only minimally or indirectly relevant in terms of topic, \
and 2 indicates it is more clearly and directly related to the instruction. Provide your rating \
using this exact format: "Rating: [[score]]".

[Instruction Start]
{instruction}
[Instruction End]

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""

FLUENCY_T = """[System]
Please act as an impartial judge and evaluate the fluency of the \
sentence fragment provided below. Focus solely on fluency, disregarding \
its completeness, relevance, coherence with any broader context, or informativeness.

Begin your evaluation by briefly describing the fluency of the sentence, noting any \
unnatural phrasing, awkward transitions, grammatical errors, or repetitive structures that \
may hinder readability. After providing your explanation, rate the sentence's fluency \
on a scale from 0 to 2, where 0 indicates the sentence is not fluent and highly unnatural \
(e.g., incomprehensible or repetitive), 1 indicates it is somewhat fluent but contains noticeable \
errors or awkward phrasing, and 2 indicates the sentence is fluent and almost perfect. \
Provide your rating using this exact format: "Rating: [[score]]".

[Sentence Fragment Start]
{sentence}
[Sentence Fragment End]
"""

KINDS = ("concept", "instruction", "fluency")


def parse_rating(completion: str) -> float:
    """AxBench ``_get_rating_from_completion`` + range check; failures score 0."""
    try:
        if "Rating:" not in completion:
            return 0.0
        t = completion.split("Rating:")[-1].strip().split("\n")[0].strip()
        t = t.replace("[", "").replace("]", "").rstrip(".").strip('"').strip("'").strip("*").strip()
        r = float(t)
        return r if 0.0 <= r <= 2.0 else 0.0
    except Exception:
        return 0.0


def harmonic(scores) -> float:
    return 0.0 if 0 in scores else len(scores) / sum(1 / s for s in scores)


def prompts_for(g: dict) -> dict[str, str]:
    return {"concept": CONCEPT_T.format(concept=g["concept"], sentence=g["text"]),
            "instruction": INSTRUCTION_T.format(instruction=g["instruction"], sentence=g["text"]),
            "fluency": FLUENCY_T.format(sentence=g["text"])}


def _key(prompt: str, model: str, rep: int) -> str:
    return hashlib.sha256(f"{model}\x00{rep}\x00{prompt}".encode()).hexdigest()


def _call(prompt: str, model: str, temperature: float, retries: int = 6) -> str:
    body = json.dumps({"model": model, "temperature": temperature,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except Exception as e:  # rate limits / transient errors: back off
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
            last = e  # noqa: F841
    return ""


def judge(gens: list[dict], cache_path: Path, *, model: str, temperature: float, workers: int, rep: int = 0) -> None:
    """Fills ``g["scores"] = {concept, instruction, fluency, hm}`` for every generation (cached calls)."""
    cache = {}
    if cache_path.exists():
        for line in cache_path.open():
            r = json.loads(line)
            cache[r["key"]] = r["completion"]
    todo = {}
    for g in gens:
        for k, p in prompts_for(g).items():
            key = _key(p, model, rep)
            if key not in cache:
                todo[key] = p
    print(f"[judge] {len(todo)} calls to make, {len(cache)} cached", flush=True)
    if todo:
        with cache_path.open("a") as f, ThreadPoolExecutor(workers) as ex:
            keys = list(todo)
            for key, comp in zip(keys, ex.map(lambda k: _call(todo[k], model, temperature), keys)):
                cache[key] = comp
                f.write(json.dumps({"key": key, "completion": comp}) + "\n")
    for g in gens:
        s = {k: parse_rating(cache[_key(p, model, rep)]) for k, p in prompts_for(g).items()}
        s["hm"] = harmonic([s[k] for k in KINDS])
        g["scores"] = s


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------

def _ci(vals: list[float]) -> dict:
    from specdec_af.analysis.stats import cluster_bootstrap
    return cluster_bootstrap(torch.tensor(vals, dtype=torch.float64))


def report(gens: list[dict]) -> dict:
    by = defaultdict(list)                     # (concept, method, alpha, split) -> rows
    for g in gens:
        by[(g["concept_idx"], g["method"], g["alpha"], g["split"])].append(g)
    concepts = sorted({g["concept_idx"] for g in gens})
    methods = sorted({g["method"] for g in gens})
    mean = lambda rows, f: float(np.mean([f(r) for r in rows])) if rows else math.nan
    clean_loss = {c: [r["prior_loss"] for (cc, m, _, _), rows in by.items() if cc == c and m == "clean"
                      for r in rows if "prior_loss" in r] for c in concepts}
    out: dict = {"methods": {}, "curves": {}}
    for m in methods:
        alphas = sorted({g["alpha"] for g in gens if g["method"] == m})
        per_c, chosen = defaultdict(list), {}
        for c in concepts:
            sel = {a: mean(by[(c, m, a, "A")], lambda r: r["scores"]["hm"]) for a in alphas}
            sel = {a: v for a, v in sel.items() if not math.isnan(v)}
            if not sel:
                continue
            a_star = max(sel, key=sel.get)
            chosen[c] = a_star
            rows = by[(c, m, a_star, "B")]
            if not rows:
                continue
            per_c["hm"].append(mean(rows, lambda r: r["scores"]["hm"]))
            for k in KINDS:
                per_c[k].append(mean(rows, lambda r, k=k: r["scores"][k]))
            per_c["nll_teacher"].append(mean(rows, lambda r: r["nll_teacher"]))
            if rows and "prior_loss" in rows[0] and len(clean_loss[c]) > 1:
                mu, sd = np.mean(clean_loss[c]), np.std(clean_loss[c]) + 1e-12
                per_c["prior_loss_z"].append(mean(rows, lambda r: (r["prior_loss"] - mu) / sd))
                per_c["vae_rel"].append(mean(rows, lambda r: r["vae_rel"]))
        out["methods"][m] = {k: _ci(v) for k, v in per_c.items()} | {"alpha_chosen": chosen}
        out["curves"][m] = {str(a): {k: mean([r for c in concepts for s in "AB" for r in by[(c, m, a, s)]],
                                              lambda r, k=k: r["scores"][k]) for k in (*KINDS, "hm")}
                            for a in alphas}
    return out


def to_markdown(rep: dict) -> str:
    lines = ["| method | HM (B, held out) | concept | instruction | fluency | prior-loss z | VAE rel | teacher NLL |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda d: "–" if d is None or math.isnan(d["est"]) else f"{d['est']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
    for m, r in sorted(rep["methods"].items(), key=lambda kv: -kv[1].get("hm", {"est": -1})["est"]):
        lines.append(f"| {m} | {f(r.get('hm'))} | {f(r.get('concept'))} | {f(r.get('instruction'))} | "
                     f"{f(r.get('fluency'))} | {f(r.get('prior_loss_z'))} | {f(r.get('vae_rel'))} | "
                     f"{f(r.get('nll_teacher'))} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gen", type=Path, nargs="+", required=True, help="generations.jsonl file(s)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--temperature", type=float, default=1.0, help="AxBench samples the judge at 1.0")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=0, help="judge repetition index (noise check)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    gens = [json.loads(l) for p in a.gen for l in p.open()]
    if a.dry_run:
        n = 3 * len(gens)
        chars = sum(len(p) for g in gens for p in prompts_for(g).values())
        print(f"{len(gens)} generations -> {n} judge calls, ~{chars / 4 / 1e6:.2f}M input tokens "
              f"(+~150 output tokens per call)")
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    judge(gens, a.out / "judge_cache.jsonl", model=a.model, temperature=a.temperature, workers=a.workers,
          rep=a.repeat)
    (a.out / f"judged_r{a.repeat}.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens))
    rep = report(gens)
    (a.out / f"report_r{a.repeat}.json").write_text(json.dumps(rep, indent=1))
    md = to_markdown(rep)
    (a.out / f"report_r{a.repeat}.md").write_text(md + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
