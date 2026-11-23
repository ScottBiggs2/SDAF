"""Tokenize one shard (array task) of one source of the Llama-3 corpus mixture.

Source files are the dataset's parquet shards, listed from the Hub (``huggingface_hub``), sorted, and
dealt round-robin to tasks: task ``i`` of ``n`` reads files ``i, i+n, ...`` in order, tokenizes documents
(``add_special_tokens=False``, each document prefixed by BOS = ``tokenizer.bos_token_id``, 128000) until its
share of the source's train-token quota, and writes uint32 shards through
:func:`specdec_af.data.mixture.tokenize_source` (deterministic doc-hash val holdout, ``val_frac`` 0.5%,
identical on every task, so train / val never share a document).

Output: ``<out>/<source>/part_<i>/{train,val}_NNNNN.npy`` + ``source_meta.json`` per part;
``tokenize_merge.py`` joins the parts. Re-running a finished part is a no-op (``--force`` redoes it).

    python scripts/aicr/tokenize_shard.py --source fineweb_edu --task 3 --n-tasks 32 --out $TOK/l1b_parts
    python scripts/aicr/tokenize_shard.py --source owt --list      # resolve + print the file list only

Source table (edit here; ``--list`` shows what each pattern resolves to; verify before submitting).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# quota: train tokens for the whole source (Llama-3 tokenizer). val is extra (hash-held-out documents).
SOURCES: dict[str, dict] = {
    "fineweb_edu": {"repo": "HuggingFaceFW/fineweb-edu", "revision": "main", "pattern": "sample/10BT/*.parquet",
                    "text_field": "text", "quota": 4_000_000_000},
    "owt": {"repo": "Skylion007/openwebtext", "revision": "refs/convert/parquet", "pattern": "*/train/*.parquet",
            "text_field": "text", "quota": 4_000_000_000},
}
VAL_FRAC = 0.005
SALT = "l1b-v1"


def list_files(src: dict) -> list[str]:
    from huggingface_hub import list_repo_files
    files = list_repo_files(src["repo"], repo_type="dataset", revision=src["revision"])
    return sorted(f for f in files if fnmatch.fnmatch(f, src["pattern"]))


def iter_docs(src: dict, files: list[str], batch_rows: int = 2048):
    """Yield non-empty document texts from this task's parquet files, in file order."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    for f in files:
        path = hf_hub_download(src["repo"], f, repo_type="dataset", revision=src["revision"])
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_rows, columns=[src["text_field"]]):
            for text in batch.column(0).to_pylist():
                if text and text.strip():
                    yield text


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", required=True, choices=sorted(SOURCES))
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--n-tasks", type=int, default=32)
    p.add_argument("--out", default=None, help="parts root (default $TOK_ROOT/l1b_parts)")
    p.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--quota", type=float, default=None, help="override the source's total train-token quota")
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    p.add_argument("--list", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    src = SOURCES[args.source]
    files = list_files(src)
    if args.list:
        print(f"{args.source}: {len(files)} files matching {src['pattern']} @ {src['revision']}")
        for f in files:
            print("  ", f)
        return 0
    if not files:
        raise SystemExit(f"no files match {src['pattern']} in {src['repo']}")
    if not 0 <= args.task < args.n_tasks:
        raise SystemExit(f"task {args.task} not in [0, {args.n_tasks})")
    mine = files[args.task::args.n_tasks]
    if not mine:
        print(f"task {args.task}: no files (n_tasks {args.n_tasks} > {len(files)} files); nothing to do")
        return 0
    from specdec_af.data.corpus import doc_delimiter, load_tokenizer
    from specdec_af.data.mixture import tokenize_source
    import os
    root = Path(args.out or os.path.join(os.environ.get("TOK_ROOT", "."), "l1b_parts"))
    out = root / args.source / f"part_{args.task:04d}"
    if (out / "source_meta.json").exists():
        if not args.force:
            print(f"{out} done; skipping")
            return 0
        shutil.rmtree(out)
    quota = int((args.quota if args.quota is not None else src["quota"]) // args.n_tasks)
    tok = load_tokenizer(args.tokenizer)
    # delimiter of the Llama family regardless of SPECDEC_FAMILY in this process
    delim, delim_id = doc_delimiter(tok, family="llama32_1b")
    print(f"{args.source} task {args.task}/{args.n_tasks}: {len(mine)} files, quota {quota:,} tokens, "
          f"bos={delim_id}, out={out}", flush=True)
    info = tokenize_source(
        tok, iter_docs(src, mine), out, quota=quota, val_frac=VAL_FRAC, salt=SALT, shard_tokens=args.shard_tokens,
        delim=delim, delim_id=delim_id, dtype="uint32",
        meta={"source": args.source, "corpus": f"{src['repo']}@{src['revision']}:{src['pattern']}",
              "tokenizer": args.tokenizer, "task": args.task, "n_tasks": args.n_tasks, "files": mine},
    )
    print(json.dumps({"train": info["train"]["n_tokens"], "val": info["val"]["n_tokens"],
                      "docs": info["train"]["n_docs"], "wall_s": info["wall_seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
