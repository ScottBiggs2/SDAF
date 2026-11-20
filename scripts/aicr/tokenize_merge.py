"""Merge the per-task parts of ``tokenize_shard.py`` into ``<root>/{train,val}.npy`` + ``{train,val}_meta.json``.

Per source, the parts' shard lists (in task order) become one ``<root>/<source>/source_meta.json`` (shard
files are ``part_NNNN/<file>``, resolved against the source dir through symlinks to the parts root), then
:func:`specdec_af.data.mixture.concat_mixture` writes the uint32 arrays with an incremental sha256 and
per-source token ranges / document counts. The meta files record dtype, tokenizer, BOS id
(``window_bos_id``), ``window_stride`` (255 for seq_len 256: windows are ``[BOS] + 255`` array tokens),
per-source counts and shortfall vs quota. Refuses to overwrite an existing ``train.npy``.

    python scripts/aicr/tokenize_merge.py --parts $TOK/l1b_parts --root $TOK/l1b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tokenize_shard import SOURCES  # noqa: E402

from specdec_af.data.mixture import concat_mixture  # noqa: E402


def merge_source_meta(parts_root: Path, root: Path, source: str) -> dict:
    parts = sorted((parts_root / source).glob("part_*/source_meta.json"))
    if not parts:
        raise SystemExit(f"no finished parts for {source} under {parts_root / source}")
    metas = [json.loads(p.read_text()) for p in parts]
    n_expected = metas[0]["n_tasks"]
    if len(metas) != n_expected:
        raise SystemExit(f"{source}: {len(metas)} finished parts, expected {n_expected} "
                         f"(missing: {sorted(set(range(n_expected)) - {m['task'] for m in metas})})")
    sdir = root / source
    sdir.mkdir(parents=True, exist_ok=True)
    link = sdir / "parts"
    if not link.exists():
        link.symlink_to((parts_root / source).resolve(), target_is_directory=True)
    info = {k: metas[0][k] for k in ("val_frac", "salt", "eos_id", "delim", "delim_id", "dtype", "corpus", "tokenizer", "source")}
    info["quota"] = sum(m["quota"] for m in metas)
    for split in ("train", "val"):
        shards = []
        for p, m in zip(parts, metas):
            shards += [{"file": f"parts/{p.parent.name}/{s['file']}", "n_tokens": s["n_tokens"]} for s in m[split]["shards"]]
        info[split] = {"n_tokens": sum(m[split]["n_tokens"] for m in metas),
                       "n_docs": sum(m[split]["n_docs"] for m in metas), "shards": shards}
    info["files"] = [f for m in metas for f in m["files"]]
    (sdir / "source_meta.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--parts", required=True)
    p.add_argument("--root", required=True, help="output dir holding train.npy / val.npy (tokens/l1b)")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--sources", nargs="+", default=list(SOURCES))
    args = p.parse_args()
    parts_root, root = Path(args.parts), Path(args.root)
    for s in args.sources:
        info = merge_source_meta(parts_root, root, s)
        short = info["quota"] - info["train"]["n_tokens"]
        print(f"{s}: train {info['train']['n_tokens']:,} tok / {info['train']['n_docs']:,} docs "
              f"(quota {info['quota']:,}{', SHORT by %d' % short if short > 0 else ''}); "
              f"val {info['val']['n_tokens']:,} tok", flush=True)
    out = concat_mixture(root, args.sources, seq_len=args.seq_len, bos_windows=True)
    for split, info in out.items():
        print(f"{split}: {info['n_tokens']:,} tokens ({info['dtype']}), {info['n_seq']:,} windows, "
              f"sha256={info['sha256'][:16]}", flush=True)
        for r in info["sources"]:
            print(f"   {r['source']}: {r['n_tokens']:,} tokens, {r['n_docs']:,} docs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
