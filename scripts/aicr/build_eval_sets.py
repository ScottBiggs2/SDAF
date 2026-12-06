"""Build the token sets of the fidelity suite (``specdec_af.analysis.fidelity``). CPU only.

Each set is a directory ``<out>/<name>/`` with ``tokens.npy`` (int32 ``[N, T_max]``, right-padded with EOS 128001),
``lengths.npy`` (int32 ``[N]``), optional ``target.npy`` (bool ``[N, T_max]``: position p predicts a target token at
p+1) and ``manifest.json`` (``sub_min``: the first position that may be substituted; provenance; sha256).

Sets (see llama1b_eval_plan_1202.md, section 2.4):
  owt_glp   GLP's Delta-LM-loss protocol (arXiv 2602.06964): held-out OpenWebText documents, at most 128 tokens
            (BOS + 127), every non-BOS position substituted (sub_min 1). Documents come from OUR doc-hash val
            holdout (``val.npy``'s ``owt`` range, salt ``l1b-v1``), so they never entered VAE / DiT training.
  val       in-distribution windows of our training geometry ([BOS] + 255 tokens of ``val.npy``), sub_min 32.
  wikitext  WikiText-103 test, packed into [BOS] + 255 windows, sub_min 32 (OOD text).
  lambada   LAMBADA (EleutherAI/lambada_openai, test): [BOS] + passage, target = the last word's tokens,
            sub_min 1 (OOD task; passages are short).
  fd_docs   GLP's FD protocol ("a single token per document", 50k): the first BOS + 64 tokens of every val.npy
            document (both sources) long enough, minus documents touching a calib window; only position 63 is
            scored (sub_min 63, length 65), so each document contributes exactly one FD sample.
  calib     calibration windows (means / covariances / standardization): FineWeb-Edu part of ``val.npy`` only,
            disjoint from ``val``; sub_min 32.

    python scripts/aicr/build_eval_sets.py --val-tokens $SDAF_ROOT/tokens/l1b/val.npy --out $SDAF_ROOT/eval_sets
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BOS, PAD = 128000, 128001


def write_set(out: Path, name: str, rows: list[np.ndarray], *, sub_min: int, meta: dict,
              targets: list[np.ndarray] | None = None) -> dict:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    T = max(len(r) for r in rows)
    tok = np.full((len(rows), T), PAD, dtype=np.int32)
    ln = np.array([len(r) for r in rows], dtype=np.int32)
    for i, r in enumerate(rows):
        tok[i, :len(r)] = r
    np.save(d / "tokens.npy", tok)
    np.save(d / "lengths.npy", ln)
    if targets is not None:
        tg = np.zeros((len(rows), T), dtype=bool)
        for i, t in enumerate(targets):
            tg[i, t] = True
        np.save(d / "target.npy", tg)
    man = {"name": name, "sub_min": sub_min, "n_seqs": len(rows), "t_max": int(T), "n_tokens": int(ln.sum()),
           "sha256_tokens": hashlib.sha256(tok.tobytes()).hexdigest(), **meta}
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"{name}: {len(rows)} seqs, T_max {T}, {int(ln.sum()):,} tokens", flush=True)
    return man


def source_range(meta: dict, name: str) -> tuple[int, int]:
    for r in meta["sources"]:
        if r["source"] == name:
            return int(r["token_start"]), int(r["token_end"])
    raise KeyError(f"source {name!r} not in {[r['source'] for r in meta['sources']]}")


def owt_docs(arr: np.ndarray, lo: int, hi: int, *, n: int, max_len: int, min_len: int, seed: int) -> list[np.ndarray]:
    seg = np.asarray(arr[lo:hi])
    starts = np.flatnonzero(seg == BOS)
    ends = np.append(starts[1:], seg.size)
    ok = (ends - starts) >= min_len
    starts, ends = starts[ok], ends[ok]
    pick = np.sort(np.random.default_rng(seed).choice(starts.size, size=min(n, starts.size), replace=False))
    return [seg[starts[i]:min(ends[i], starts[i] + max_len)].astype(np.int64) for i in pick]


def fd_docs(arr: np.ndarray, *, n: int, length: int, seed: int, exclude_ranges: list[tuple[int, int]]) -> list[np.ndarray]:
    seg = np.asarray(arr)
    starts = np.flatnonzero(seg == BOS)
    ends = np.append(starts[1:], seg.size)
    ok = (ends - starts) >= length
    if exclude_ranges:
        ex = np.array(sorted(exclude_ranges))
        j = np.searchsorted(ex[:, 0], starts + length, side="left") - 1    # last calib window starting before the end
        hit = (j >= 0) & (ex[np.clip(j, 0, None), 1] > starts)
        ok &= ~hit
    starts = starts[ok]
    pick = np.sort(np.random.default_rng(seed).choice(starts.size, size=min(n, starts.size), replace=False))
    return [seg[starts[i]:starts[i] + length].astype(np.int64) for i in pick]


def windows(arr: np.ndarray, lo: int, hi: int, *, n: int, seq_len: int, seed: int, exclude: set[int] = frozenset()) -> tuple[list[np.ndarray], list[int]]:
    stride = seq_len - 1
    first, last = -(-lo // stride), hi // stride      # windows fully inside [lo, hi)
    ids = [i for i in range(first, last) if i not in exclude]
    pick = sorted(np.random.default_rng(seed).choice(len(ids), size=min(n, len(ids)), replace=False).tolist())
    chosen = [ids[i] for i in pick]
    return [np.concatenate([[BOS], np.asarray(arr[i * stride:(i + 1) * stride])]).astype(np.int64) for i in chosen], chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--val-tokens", type=Path, required=True, help="tokens/l1b/val.npy (with val_meta.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["owt_glp", "val", "wikitext", "lambada", "calib"])
    ap.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--n-owt", type=int, default=2048)
    ap.add_argument("--owt-max-len", type=int, default=128)
    ap.add_argument("--n-val", type=int, default=512)
    ap.add_argument("--n-wikitext", type=int, default=512)
    ap.add_argument("--n-lambada", type=int, default=None, help="default: all 5,153")
    ap.add_argument("--n-calib", type=int, default=256)
    ap.add_argument("--n-fd-docs", type=int, default=50000)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1202)
    a = ap.parse_args()
    from specdec_af.data.stream import token_meta
    arr = np.load(a.val_tokens, mmap_mode="r")
    meta = token_meta(a.val_tokens)
    if meta.get("window_bos_id") != BOS:
        raise SystemExit(f"{a.val_tokens}: expected a Llama BOS-window array (window_bos_id {BOS})")
    prov = {"val_tokens": str(a.val_tokens), "val_sha256": meta.get("sha256"), "salt": meta.get("salt"), "seed": a.seed}
    a.out.mkdir(parents=True, exist_ok=True)
    fw = source_range(meta, "fineweb_edu")
    calib_ids: list[int] = []
    if "calib" in a.sets or "val" in a.sets or "fd_docs" in a.sets:
        rows, calib_ids = windows(arr, *fw, n=a.n_calib, seq_len=a.seq_len, seed=a.seed + 1)
        if "calib" in a.sets:
            write_set(a.out, "calib", rows, sub_min=32, meta=prov | {"source": "val.npy fineweb_edu windows",
                                                                    "window_ids": calib_ids})
    if "val" in a.sets:
        lo, hi = 0, int(meta["n_tokens"])
        rows, ids = windows(arr, lo, hi, n=a.n_val, seq_len=a.seq_len, seed=a.seed + 2, exclude=set(calib_ids))
        write_set(a.out, "val", rows, sub_min=32, meta=prov | {"source": "val.npy windows (both sources)",
                                                              "window_ids": ids})
    if "owt_glp" in a.sets:
        rows = owt_docs(arr, *source_range(meta, "owt"), n=a.n_owt, max_len=a.owt_max_len, min_len=16,
                        seed=a.seed + 3)
        write_set(a.out, "owt_glp", rows, sub_min=1,
                  meta=prov | {"source": "val.npy owt documents (doc-hash held out)", "max_len": a.owt_max_len,
                               "protocol": "GLP arXiv 2602.06964: 2048 held-out OWT sequences, max length 128, no BOS"})
    if "fd_docs" in a.sets:
        stride = a.seq_len - 1
        rows = fd_docs(arr, n=a.n_fd_docs, length=65, seed=a.seed + 5,
                       exclude_ranges=[(i * stride, (i + 1) * stride) for i in calib_ids])
        write_set(a.out, "fd_docs", rows, sub_min=63,
                  meta=prov | {"source": "val.npy documents (both sources), first BOS + 64 tokens, calib excluded",
                               "protocol": "GLP Table 1 FD: one token per document; here position 63"})
    tok = None
    if "wikitext" in a.sets or "lambada" in a.sets:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if "wikitext" in a.sets:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        ids = tok("".join(ds["text"]), add_special_tokens=False)["input_ids"]
        stride = a.seq_len - 1
        rows = [np.array([BOS] + ids[i * stride:(i + 1) * stride], dtype=np.int64)
                for i in range(min(a.n_wikitext, len(ids) // stride))]
        write_set(a.out, "wikitext", rows, sub_min=32, meta={"source": "Salesforce/wikitext wikitext-103-raw-v1 test",
                                                             "n_tokens_available": len(ids), "seed": a.seed})
    if "lambada" in a.sets:
        from specdec_af.analysis.benchmarks import load_task
        items, lmeta = load_task("lambada", a.n_lambada)
        rows, tgts, mism = [], [], 0
        for it in items:
            ctx = tok(it["context"], add_special_tokens=False)["input_ids"]
            cont = tok(it["candidates"][0], add_special_tokens=False)["input_ids"]
            joint = tok(it["context"] + it["candidates"][0], add_special_tokens=False)["input_ids"]
            mism += int(joint != ctx + cont)
            body = (ctx + cont)[-(a.seq_len - 1):]
            seq = np.array([BOS] + body, dtype=np.int64)
            start = len(seq) - len(cont)                         # index of the first target token
            rows.append(seq)
            tgts.append(np.arange(start - 1, len(seq) - 1))      # positions that predict a target token
        write_set(a.out, "lambada", rows, sub_min=1, targets=tgts,
                  meta={"source": lmeta, "tokenization_boundary_mismatch": mism, "seed": a.seed})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
