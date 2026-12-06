"""G1 of steering_plan_1204.md: a fidelity eval set of chat-formatted Alpaca prompts + the model's own responses.

Reads the ``clean`` rows of AxBench-mini ``generations.jsonl`` (token ids are stored there), rebuilds each row as
chat prompt + response ids, and writes a set in the ``scripts/aicr/build_eval_sets.py`` format (``sub_min`` 32), so
``python -m specdec_af.analysis.fidelity --sets chat_alpaca`` measures the DiT / VAE round trip on chat-format text.

    python scripts/steering/build_chat_set.py --data .../axbench_mini --gen .../generations.jsonl --out $SDAF_ROOT/eval_sets
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aicr"))
from build_eval_sets import write_set  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="chat_alpaca")
    ap.add_argument("--sub-min", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=256)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from specdec_af.steering.axbench_mini import Chat
    chat = Chat(AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct"))
    rows, seen = [], set()
    for p in a.gen:
        for line in p.open():
            g = json.loads(line)
            if g["method"] != "clean" or (g["concept_idx"], g["instruction_idx"]) in seen:
                continue
            seen.add((g["concept_idx"], g["instruction_idx"]))
            r = chat.prompt(g["instruction"]).tolist() + g["ids"]
            rows.append(np.array(r[: a.max_len], dtype=np.int32))
    write_set(a.out, a.name, rows, sub_min=a.sub_min, meta={"source": [str(p) for p in a.gen],
                                                            "format": "llama3 chat, date 26 Jul 2024"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
