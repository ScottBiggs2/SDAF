"""Llama caches store ``chunks.npy`` as bf16 raw bits in a uint16 array (numpy has no bf16).

Every reader that opens ``chunks.npy`` directly must widen through ``chunks_to_float32``; a plain
``astype(float32)`` would turn the bit patterns into integers (silent garbage). Hand-built cache, any family.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch

from specdec_af.data.dataset import chunks_to_float32, float32_to_bf16_bits


def _write_cache(root, x: np.ndarray, bf16: bool):
    shard = root / "shards" / "shard_0003"
    shard.mkdir(parents=True)
    np.save(shard / "chunks.npy", float32_to_bf16_bits(x) if bf16 else x.astype(np.float16))
    (shard / "meta.json").write_text(json.dumps({"n_pos_total": x.shape[0]}))
    return shard


def test_cached_chunks_decodes_bf16_bits(tmp_path):
    from specdec_af.ldm.evaluate_ldm import cached_chunks
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((5, 2, 8)) * 100).astype(np.float32)
    _write_cache(tmp_path, x, bf16=True)
    table = SimpleNamespace(cache_dir=tmp_path, shard_idx=np.array([3] * 5), index={"shards": [{"shard": "shard_0003", "start": 0}]})
    got = cached_chunks(table, np.array([1, 4])).numpy()
    want = chunks_to_float32(float32_to_bf16_bits(x))[[1, 4]]
    np.testing.assert_array_equal(got, want)
    assert np.abs(got - x[[1, 4]]).max() <= 0.01 * np.abs(x).max()          # bf16 rounding only, not garbage
    sl = cached_chunks(table, np.array([2]), (1, slice(2, 5))).numpy()
    np.testing.assert_array_equal(sl, want_row(x, 2, 1, slice(2, 5)))


def want_row(x, r, b, sl):
    return chunks_to_float32(float32_to_bf16_bits(x))[r, b, sl][None]


def test_overfit_sweep_loader_decodes_bf16_bits(tmp_path):
    import specdec_af.training.overfit_sweep as osw
    fn = osw.load_overfit_batch_from_cache
    x = (np.random.default_rng(1).standard_normal((4, 3, 8)) * 50).astype(np.float32)
    _write_cache(tmp_path, x, bf16=True)
    out = fn(tmp_path, n_chunks=6, seed=0)
    ref = chunks_to_float32(float32_to_bf16_bits(x)).reshape(-1, 8)
    assert torch.isfinite(out["chunk_raw"]).all() and float(out["chunk_raw"].abs().max()) <= float(np.abs(ref).max()) + 1e-3
