"""Llama-port trainer extras (default family): W&B hard-fail, NaN abort, per-slot recon, streamed ChunkNorm fit."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from specdec_af.data.stream import SequencePlan, TokenSequences, TraceProducer, val_seq_ranges
from specdec_af.models.chunk_index import SLOT_NAMES, SLOT_OFFSETS
from specdec_af.models.chunk_norm import ChunkNorm
from specdec_af.training.losses import chunk_recon_loss, per_slot_recon
from specdec_af.training.train import (
    TrainConfig, WandbLogger, chunk_norm_summary, fit_chunk_norm_from_producer, train,
)

from tests.conftest import V2_PARAMS
from tests.test_stream import tokens_path  # noqa: F401 (fixture)


def test_require_wandb_hard_fails_without_login(monkeypatch, tmp_path):
    import netrc

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setattr(netrc, "netrc", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    with pytest.raises(RuntimeError, match="no W&B login"):
        WandbLogger("proj", run_dir=tmp_path, run_name="r", config={}, require=True)
    with pytest.raises(RuntimeError, match="no W&B project"):
        WandbLogger(None, run_dir=tmp_path, run_name="r", config={}, require=True)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    with pytest.raises(RuntimeError, match="disabled"):
        WandbLogger("proj", run_dir=tmp_path, run_name="r", config={}, require=True)
    # offline mode and an API key both pass the startup check (no init attempted here)
    monkeypatch.setenv("WANDB_MODE", "offline")
    WandbLogger._check_required("proj")
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    WandbLogger._check_required("proj")
    # not required: silently disabled as before
    monkeypatch.delenv("WANDB_API_KEY")
    assert WandbLogger(None, run_dir=tmp_path, run_name="r", config={}).run is None


def test_alert_is_noop_without_run(tmp_path):
    WandbLogger(None, run_dir=tmp_path, run_name="r", config={}).alert("t", "x")  # must not raise


def test_abort_on_nan_grad_leaves_weights_and_raises(v2_cache, tmp_path, monkeypatch):
    cfg = TrainConfig(
        mode="option_d", batch_size=8, lr=1e-3, n_epochs=5, beta_max=0.1, beta_anneal_epochs=2, free_bits=0.0,
        log_every=1, val_every_steps=0, checkpoint_every_steps=0, val_max_batches=2, n_steps_override=10, seed=0,
        num_workers=0, pin_memory=False, grad_clip_norm=1.0, lr_warmup_steps=0, abort_on_nan=True,
    )
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError, match="non-finite"):
        train(v2_cache, tmp_path / "nan", cfg, device=torch.device("cpu"))
    assert not list((tmp_path / "nan" / "checkpoints").glob("*.pt"))


def test_per_slot_recon_decomposes_the_loss():
    torch.manual_seed(0)
    cn = ChunkNorm(n_layers=12)
    cn.std.copy_(torch.rand_like(cn.std) + 0.5)
    B = 24
    ids = torch.arange(B) % 12
    raw = torch.randn(B, cn.d_chunk) * cn.mask[ids]
    rec = raw + 0.3 * torch.randn_like(raw)
    for mode in ("option_d", "option_4"):
        slots = per_slot_recon(rec, raw, ids, cn, mode=mode)
        assert set(slots) == set(SLOT_NAMES)
        act = cn.mask[ids].float()
        n = {k: act[:, s:e].sum().item() for k, (s, e) in SLOT_OFFSETS.items()}
        total = sum(slots[k] * n[k] for k in slots) / sum(n.values())
        ref = chunk_recon_loss(rec, raw, ids, cn, mode=mode).item()
        assert total == pytest.approx(ref, rel=1e-4)


def test_fit_chunk_norm_from_producer(gpt2, tokens_path, v2_cache):  # noqa: F811
    seqs = TokenSequences(tokens_path, V2_PARAMS["seq_len"])
    plan = SequencePlan(len(seqs), seqs_per_chunk=4, seed=7, exclude=val_seq_ranges(v2_cache))
    prod = TraceProducer(gpt2, seqs, plan, n_pos=V2_PARAMS["n_pos"], p_min=V2_PARAMS["p_min"], seed=7, micro_bs=3)
    try:
        a = fit_chunk_norm_from_producer(prod, n_seq=6, batch_seqs=4)
        b = fit_chunk_norm_from_producer(prod, n_seq=6, batch_seqs=2)  # different grouping, same stats
        c = fit_chunk_norm_from_producer(prod, n_seq=6, batch_seqs=4, std_floor_rel=0.5)
    finally:
        prod.close()
    assert torch.isfinite(a.std).all() and (a.std >= a.eps).all()
    torch.testing.assert_close(a.std, b.std, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(a.mean, b.mean, atol=1e-4, rtol=1e-4)
    assert (c.std >= a.std - 1e-6).all() and (c.std > a.std).any()
    s = chunk_norm_summary(a)
    assert set(s["per_slot"]) == set(SLOT_NAMES) and s["per_slot"]["boundary_in"]["std_min"] > 0
    assert np.isfinite([v["std_max"] for v in s["per_slot"].values()]).all()
