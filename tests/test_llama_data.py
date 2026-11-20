"""Llama-3.2-1B data path (random weights, no download) + the family-independent pieces it needs.

Family-independent (run under the default gpt2 family; a stub tokenizer / GPT-2's stand in for Llama's):
  1. BOS-prefixed documents, uint32 token arrays (vocab 128,256 > uint16), BOS windows
     ``[BOS] + (seq_len - 1)`` tokens, meta records dtype / delimiter / bos id.
  2. ``sample_positions`` excludes BOS positions, keeps the GPT-2 draw bit-for-bit when ``bos_id=None``,
     is deterministic per ``(seed, seq, stream)``.
  3. Rank / world chunk partition: union over ranks == the world=1 stream, ranks disjoint; DDP
     batch-size divisibility message; ``bf16`` cache bit round trip.

``SPECDEC_FAMILY=llama32_1b`` only: a tiny (2-layer, real widths) random Llama producer yields
``[P, n_layers, 31744]`` bf16 traces, BOS never sampled, rank/world chunks reproduce world=1 traces,
``round_fp16`` is not applied.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from specdec_af.data.collect_v2 import sample_positions
from specdec_af.data.dataset import chunks_to_float32, float32_to_bf16_bits
from specdec_af.data.mixture import concat_mixture, is_val_doc, seq_source, token_dtype, tokenize_source
from specdec_af.data.stream import SequencePlan, TokenSequences, producer_mem_gib
from specdec_af.models.family import SPEC

BOS = 128000
SEQ_LEN = 16


class StubTok:
    """Llama-3-sized tokenizer stand-in: word -> id in [1000, 128256), bos 128000."""
    bos_token_id, eos_token_id = BOS, 128001

    def __len__(self) -> int:
        return 128256

    def __call__(self, texts, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [[1000 + (hash_w(w) % 120000) for w in t.split()] for t in texts]}


def hash_w(w: str) -> int:
    return int.from_bytes(w.encode()[:4].ljust(4, b"\0"), "big") % 1_000_003


DOCS = [" ".join(f"w{i}x{j}" for j in range(5 + (i * 7) % 23)) for i in range(60)]


@pytest.fixture(scope="module")
def llama_mixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("l1b")
    kw = dict(val_frac=0.2, salt="s", shard_tokens=50, docs_per_batch=5, delim="bos_prefix", delim_id=BOS)
    tokenize_source(StubTok(), iter(DOCS[:30]), root / "a", quota=10**9, meta={"corpus": "A"}, **kw)
    tokenize_source(StubTok(), iter(DOCS[30:]), root / "b", quota=10**9, meta={"corpus": "B"}, **kw)
    concat_mixture(root, ["a", "b"], seq_len=SEQ_LEN)
    return root


def test_token_dtype():
    assert token_dtype(50257) == np.uint16 and token_dtype(128256) == np.uint32


def test_bos_mixture_dtype_and_layout(llama_mixture):
    root = llama_mixture
    meta = json.loads((root / "train_meta.json").read_text())
    assert meta["dtype"] == "uint32" and meta["delim"] == "bos_prefix"
    assert meta["window_bos_id"] == BOS and meta["window_stride"] == SEQ_LEN - 1
    assert meta["n_seq"] == meta["n_tokens"] // (SEQ_LEN - 1)
    arr = np.load(root / "train.npy")
    assert arr.dtype == np.uint32 and arr.max() > 65535 and arr[0] == BOS
    # train.npy == BOS-prefixed train documents in source order
    exp = []
    for docs in (DOCS[:30], DOCS[30:]):
        for d in docs:
            if not is_val_doc(d, val_frac=0.2, salt="s"):
                exp.extend([BOS] + StubTok()([d])["input_ids"][0])
    np.testing.assert_array_equal(arr, np.array(exp, dtype=np.uint32))
    # windows: [BOS] + 15 array tokens (auto-detected from the meta)
    seqs = TokenSequences(root / "train.npy", SEQ_LEN)
    assert len(seqs) == meta["n_seq"] and seqs.bos_id == BOS
    w = seqs.seqs(np.arange(len(seqs)))
    assert w.shape == (len(seqs), SEQ_LEN) and (w[:, 0] == BOS).all()
    np.testing.assert_array_equal(w[3, 1:], arr[3 * 15:4 * 15])
    # source attribution uses the window stride
    src = seq_source(meta, np.arange(len(seqs)))
    assert src[0] == 0 and src[-1] == 1 and (np.diff(src) >= 0).all()


def test_sample_positions_exclude_bos():
    rng = np.random.default_rng(0)
    toks = rng.integers(1000, 5000, size=256)
    toks[0] = BOS
    toks[40:200:3] = BOS  # lots of BOS inside the sampling range
    for i in range(20):
        p = sample_positions(i, seq_len=256, n_pos=32, p_min=32, seed=5, stream=2, tokens=toks, bos_id=BOS)
        assert len(set(p)) == 32 and p.min() >= 32 and p.max() <= 255 and (toks[p] != BOS).all()
        np.testing.assert_array_equal(
            p, sample_positions(i, seq_len=256, n_pos=32, p_min=32, seed=5, stream=2, tokens=toks, bos_id=BOS))
    # bos_id=None is the original draw, bit-for-bit
    a = sample_positions(3, seq_len=256, n_pos=32, p_min=32, seed=5, stream=2)
    r = np.random.default_rng([5, 3, 2])
    np.testing.assert_array_equal(a, np.sort(r.choice(np.arange(32, 256), size=32, replace=False)))
    # a window with too few non-BOS positions tops up from BOS positions instead of failing
    few = np.full(256, BOS)
    few[100:110] = 7
    p = sample_positions(0, seq_len=256, n_pos=16, p_min=32, seed=5, stream=2, tokens=few, bos_id=BOS)
    assert len(set(p)) == 16 and set(range(100, 110)) <= set(p)


def test_bf16_bits_round_trip():
    x = torch.randn(7, 3) * 1e4
    x[0, 0] = 1e6  # beyond fp16 range
    bits = float32_to_bf16_bits(x.numpy())
    assert bits.dtype == np.uint16
    back = chunks_to_float32(bits)
    np.testing.assert_array_equal(back, x.to(torch.bfloat16).float().numpy())
    assert np.isfinite(back).all()
    f16 = x.clamp(-6e4, 6e4).half().numpy()
    np.testing.assert_array_equal(chunks_to_float32(f16), f16.astype(np.float32))


def test_rank_world_partition():
    plan1 = SequencePlan(103, seqs_per_chunk=4, seed=3, exclude=[(10, 20)])
    n_global = 3 * plan1.chunks_per_pass + 2  # crosses pass boundaries
    ref = [plan1.chunk(c) for c in range(n_global)]
    for world in (2, 3):
        seen = {}
        for r in range(world):
            plan = SequencePlan(103, seqs_per_chunk=4, seed=3, exclude=[(10, 20)], rank=r, world=world)
            for e in range((n_global - r + world - 1) // world):
                c = plan.global_chunk(e)
                assert c % world == r and c not in seen
                p, ids = plan.rank_chunk(e)
                np.testing.assert_array_equal(ids, ref[c][1])
                assert p == ref[c][0]
                seen[c] = ids
        assert sorted(seen) == list(range(n_global))  # union over ranks == the world=1 stream
    with pytest.raises(ValueError):
        SequencePlan(103, seqs_per_chunk=4, seed=3, rank=2, world=2)


def test_tokenize_parts_merge(tmp_path):
    """tokenize_shard-style parts (2 per source) -> tokenize_merge -> train.npy == parts in order."""
    import importlib.util
    from pathlib import Path
    mp = Path(__file__).resolve().parents[1] / "scripts" / "aicr"
    import sys
    sys.path.insert(0, str(mp))
    try:
        spec = importlib.util.spec_from_file_location("tokenize_merge", mp / "tokenize_merge.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(mp))
    parts = tmp_path / "parts"
    expected = {"train": [], "val": []}
    for si, src in enumerate(("fineweb_edu", "owt")):
        for t in range(2):
            docs = DOCS[(si * 2 + t) * 15:(si * 2 + t + 1) * 15]
            tokenize_source(StubTok(), iter(docs), parts / src / f"part_{t:04d}", quota=10**9, val_frac=0.2,
                            salt="s", shard_tokens=40, docs_per_batch=4, delim="bos_prefix", delim_id=BOS,
                            dtype="uint32", meta={"source": src, "corpus": "x", "tokenizer": "stub", "task": t,
                                                  "n_tasks": 2, "files": [f"f{t}"]})
            for d in docs:
                sp = "val" if is_val_doc(d, val_frac=0.2, salt="s") else "train"
                expected[sp].extend([BOS] + StubTok()([d])["input_ids"][0])
    root = tmp_path / "l1b"
    for s in ("fineweb_edu", "owt"):
        info = mod.merge_source_meta(parts, root, s)
        assert info["delim"] == "bos_prefix" and info["dtype"] == "uint32"
    out = concat_mixture(root, ["fineweb_edu", "owt"], seq_len=SEQ_LEN, bos_windows=True)
    for sp in ("train", "val"):
        np.testing.assert_array_equal(np.load(root / f"{sp}.npy"), np.array(expected[sp], dtype=np.uint32))
        assert out[sp]["window_bos_id"] == BOS
        assert sum(r["n_tokens"] for r in out[sp]["sources"]) == out[sp]["n_tokens"]
    with pytest.raises(SystemExit):  # an unfinished task is detected
        (parts / "owt" / "part_0001" / "source_meta.json").unlink()
        mod.merge_source_meta(parts, tmp_path / "other", "owt")


def test_mem_estimate_llama_dims():
    m = producer_mem_gib(seqs_per_chunk=256, n_pos=64, micro_bs=32, trace_dtype="bf16", d_chunk=31744, n_layers=16)
    assert 15 < m["traces_gib"] < 17 and m["transient_gib"] < 5


# ----------------------------------------------------------------------
# Llama-only: tiny random Llama producer
# ----------------------------------------------------------------------

llama_only = pytest.mark.skipif(SPEC.name != "llama32_1b", reason="needs SPECDEC_FAMILY=llama32_1b")


@pytest.fixture(scope="module")
def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=1500, hidden_size=2048, intermediate_size=8192, num_hidden_layers=2,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=64, tie_word_embeddings=True,
                      max_position_embeddings=512)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture(scope="module")
def llama_tokens(tmp_path_factory):
    root = tmp_path_factory.mktemp("l1b_tok")
    rng = np.random.default_rng(1)
    docs = []
    for _ in range(80):
        n = int(rng.integers(3, 40))
        docs.append(np.concatenate([[1499], rng.integers(2, 1400, size=n)]))  # 1499 plays BOS
    arr = np.concatenate(docs).astype(np.uint32)
    path = root / "train.npy"
    np.save(path, arr)
    stride = SEQ_LEN * 2 - 1
    (root / "train_meta.json").write_text(json.dumps({"window_bos_id": 1499, "window_stride": stride}))
    return path


@llama_only
def test_llama_producer_traces_and_ddp(tiny_llama, llama_tokens):
    from specdec_af.data.stream import StreamingTraceBatches, TraceProducer
    from specdec_af.models.chunk_index import D_CHUNK
    seq_len, n_pos, K = SEQ_LEN * 2, 6, 4
    seqs = TokenSequences(llama_tokens, seq_len)
    assert seqs.bos_id == 1499 and len(seqs) >= 8 * K

    def make(rank=0, world=1):
        plan = SequencePlan(len(seqs), seqs_per_chunk=K, seed=7, rank=rank, world=world)
        return TraceProducer(tiny_llama, seqs, plan, n_pos=n_pos, p_min=8, seed=7, micro_bs=3, device="cpu",
                             trace_dtype="bf16", round_fp16=True)  # round_fp16 must not win over trace_dtype

    p1 = make()
    try:
        ch = p1.make_chunk(0)
        P = K * n_pos
        assert ch["traces"].shape == (P, 2, D_CHUNK) and ch["traces"].dtype == torch.bfloat16
        assert (ch["tokens"][:, 0] == 1499).all()
        toks = ch["tokens"][ch["row"], ch["pos"]]
        assert (toks != 1499).all() and (ch["pos"] >= 8).all()
        # bf16 storage == fp32 trace rounded to bf16 (no fp16 rounding anywhere)
        p1.trace_dtype = "fp32"
        full = p1.traces_for(ch["tokens"], ch["pos"].reshape(K, n_pos))
        torch.testing.assert_close(ch["traces"], full.to(torch.bfloat16), atol=0, rtol=0)
        p1.trace_dtype = "bf16"
        # DDP: rank r of 2 reproduces the world=1 chunks c = 2e + r
        for r in range(2):
            pr = make(r, 2)
            try:
                ds = StreamingTraceBatches(pr, batch_size=2 * 2, seed=3)  # items = K*n_pos*2 layers = 48
                assert ds.J == 2 and ds.world == 2 and ds.rank == r
                for e in range(2):
                    got = pr.make_chunk(pr.plan.global_chunk(e))
                    ref = p1.make_chunk(2 * e + r)
                    torch.testing.assert_close(got["traces"], ref["traces"], atol=0, rtol=0)
                    np.testing.assert_array_equal(got["pos"], ref["pos"])
                ds.set_epoch(1)
                b = next(iter(ds))
                assert b["chunk_raw"].shape == (4, D_CHUNK) and b["chunk_raw"].dtype == torch.float32
            finally:
                pr.close()
        with pytest.raises(ValueError, match="per-rank batch_size"):
            StreamingTraceBatches(p1, batch_size=7, seed=3)
    finally:
        p1.close()


@llama_only
def test_audit_and_parity_tiny_llama(tiny_llama):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "audit_activations", Path(__file__).resolve().parents[1] / "scripts" / "aicr" / "audit_activations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    g = torch.Generator().manual_seed(0)
    w = torch.randint(2, 1400, (3, 24), generator=g)
    w[:, 0] = 1499
    rep = mod.audit(tiny_llama, w, 1499, micro_bs=2)
    assert set(rep["per_slot"]) == set(SPEC.slot_names)
    assert rep["global_max_abs"] > 0 and rep["fp16_overflow"] is False
    assert set(rep["per_block_max_abs"]) == {"0", "1"}
    assert set(rep["per_slot"]["qkv_out"]["blocks"]) == {"0", "1"}
    assert set(rep["per_slot"]["boundary_out"]["blocks"]) == {"1"}
    par = mod.parity(tiny_llama, w, 1499, p_min=4, micro_bs=2)
    assert 0.0 <= par["top1_agreement"] <= 1.0 and par["n_positions"] == 3 * 20
