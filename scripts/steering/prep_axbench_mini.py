"""Build the AxBench-mini data directory (laptop / CPU; the AICR compute nodes are offline).

    python scripts/steering/prep_axbench_mini.py --out data/axbench_mini --concepts 20

Downloads Concept500 ``2b/l20/train`` (pyvene/axbench-concept500) and Alpaca-Eval (tatsu-lab/alpaca_eval), keeps the
first ``--concepts`` text-genre concepts by id, their 72 positive (instruction, response) pairs and the shared
negatives, and draws 10 Alpaca-Eval instructions per concept (seeded; at most ``--max-instr-tokens`` Llama tokens so
prompt + steering text + 128 generated tokens stay inside the DiT's 256 positions). Instructions 0-4 are split A
(factor selection), 5-9 split B (held out). Writes ``concepts.json`` and ``manifest.json`` (sha256 + sources).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concepts", type=int, default=20)
    ap.add_argument("--per-concept", type=int, default=10)
    ap.add_argument("--max-instr-tokens", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B-Instruct")
    a = ap.parse_args()
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.out / "raw"
    pq = hf_hub_download("pyvene/axbench-concept500", "2b/l20/train/data.parquet", repo_type="dataset", local_dir=raw)
    aj = hf_hub_download("tatsu-lab/alpaca_eval", "alpaca_eval.json", repo_type="dataset", local_dir=raw)
    df = pd.read_parquet(pq)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    alpaca = [r["instruction"] for r in json.loads(Path(aj).read_text())]
    alpaca = [s for s in alpaca if len(tok(s, add_special_tokens=False).input_ids) <= a.max_instr_tokens]
    neg = df[df.category == "negative"]
    negatives = [{"input": r.input, "output": r.output, "genre": r.concept_genre} for r in neg.itertuples()]
    pos = df[(df.concept_id >= 0) & (df.concept_genre == "text")]
    ids = sorted(pos.concept_id.unique())[: a.concepts]
    rng = np.random.default_rng(a.seed)
    concepts = []
    for cid in ids:
        rows = pos[pos.concept_id == cid]
        pick = rng.choice(len(alpaca), a.per_concept, replace=False)
        concepts.append({
            "concept_id": int(cid), "description": rows.output_concept.iloc[0],
            "positives": [{"input": r.input, "output": r.output} for r in rows.itertuples()],
            "instructions": [{"text": alpaca[j], "alpaca_idx": int(j), "split": "A" if k < a.per_concept // 2 else "B"}
                             for k, j in enumerate(pick)],
        })
    blob = json.dumps({"concepts": concepts, "negatives": negatives}, indent=1)
    (a.out / "concepts.json").write_text(blob)
    (a.out / "manifest.json").write_text(json.dumps({
        "sha256": hashlib.sha256(blob.encode()).hexdigest(), "concept500": "pyvene/axbench-concept500 2b/l20/train",
        "alpaca": "tatsu-lab/alpaca_eval alpaca_eval.json", "n_alpaca_kept": len(alpaca), **vars(a) | {"out": str(a.out)}},
        indent=1))
    print(f"{len(concepts)} concepts, {len(negatives)} negatives, {len(alpaca)} instructions <= "
          f"{a.max_instr_tokens} tokens -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
