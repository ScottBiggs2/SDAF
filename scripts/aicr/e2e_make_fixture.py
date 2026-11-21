"""Fixtures for the laptop CPU integration smoke (scripts/aicr/e2e_cpu_smoke.sh).

  python scripts/aicr/e2e_make_fixture.py --root /private/tmp/claude-501/e2e [--n-seq 320] [--layers 16]

Writes (a) ``<root>/llama_rand``: a randomly initialised LlamaForCausalLM at the real Llama-3.2-1B widths
(bf16, ``save_pretrained``; no download), and (b) ``<root>/tokens/l1b/{train,val}.npy`` + ``*_meta.json`` in the
exact on-disk format of ``scripts/aicr/tokenize_merge.py`` (BOS-prefixed docs, uint32, two interleaved sources).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

BOS, SEQ_LEN, VOCAB = 128000, 256, 128256


class StubTok:
    """Word ``tN`` -> id N (N in [1000, 120000)); Llama-3-sized."""
    bos_token_id, eos_token_id = BOS, 128001

    def __len__(self) -> int:
        return VOCAB

    def __call__(self, texts, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [[int(w[1:]) for w in t.split()] for t in texts]}


def make_model(root: Path, layers: int) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=2048, intermediate_size=8192, num_hidden_layers=layers,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=64, tie_word_embeddings=True,
                      max_position_embeddings=2048, rope_theta=500000.0, bos_token_id=BOS, eos_token_id=128001)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)   # build directly in bf16: no 5 GB fp32 copy
    try:
        m = LlamaForCausalLM(cfg)
    finally:
        torch.set_default_dtype(torch.float32)
    m.save_pretrained(root / "llama_rand")
    print(f"model -> {root / 'llama_rand'} ({sum(p.numel() for p in m.parameters()) / 1e9:.2f}B params)")


def make_tokens(root: Path, n_seq: int, seed: int = 0) -> None:
    from specdec_af.data.mixture import concat_mixture, tokenize_source
    rng = np.random.default_rng(seed)
    tok_root = root / "tokens" / "l1b"
    if (tok_root / "train.npy").exists():
        print("tokens exist; keeping"); return
    n_docs = int(n_seq * 1.4 / 2 * 255 / 150) + 40   # per source: ~150-token docs; val ~20 % so overshoot
    for src in ("fineweb_edu", "owt"):
        # a small zipf-ish vocabulary slice, ids spread over > 65535 so uint32 is exercised
        docs = [" ".join(f"t{i}" for i in rng.choice(np.arange(1000, 120000, 7), size=int(rng.integers(60, 240))))
                for _ in range(n_docs)]
        tokenize_source(StubTok(), iter(docs), tok_root / src, quota=n_docs * 100, val_frac=0.2, salt="e2e",
                        shard_tokens=20_000, docs_per_batch=50, delim="bos_prefix", delim_id=BOS,
                        meta={"corpus": src, "tokenizer": "stub"})
    info = concat_mixture(tok_root, ["fineweb_edu", "owt"], seq_len=SEQ_LEN)
    print({k: (v["n_seq"], v["dtype"]) for k, v in info.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n-seq", type=int, default=320)
    ap.add_argument("--layers", type=int, default=16)
    a = ap.parse_args()
    r = Path(a.root); r.mkdir(parents=True, exist_ok=True)
    if not (r / "llama_rand" / "config.json").exists():
        make_model(r, a.layers)
    make_tokens(r, a.n_seq)
