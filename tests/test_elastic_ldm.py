"""Elastic resume / anytime schedule for the DiT trainer (CPU, gloo): world 2 -> world 1 keeps the global batch and the
global chunk frontier; micro-batch accumulation matches one big batch; WSD trigger ends the run early on a decayed LR."""
from __future__ import annotations

import json
import socket
import traceback
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from specdec_af.ldm.train_ldm import LDMTrainConfig, load_ldm_checkpoint, train_ldm

from tests.conftest import V2_PARAMS
from tests.test_ldm_stream import K, N_POS, P_MIN, SEQ_LEN, tokens_path  # noqa: F401 (fixture)

POLICY = {"policy": True, "every_minutes": 1e9, "keep_last": 2, "milestone_fracs": [1.0]}


def _cfg(tokens, latents, vae_ckpt, **kw) -> LDMTrainConfig:
    base = dict(latents_dir=str(latents), vae_checkpoint=str(vae_ckpt), data_source="stream",
                batch_size=8, lr=1e-3, lr_warmup_steps=2, ema_decay=0.9, n_steps=4, val_every_steps=0,
                val_positions=16, val_max_positions=8, checkpoint_every_steps=0, log_every=1, seed=0, condition={},
                encoder=dict(init="random", vocab_size=50258, hidden_dim=32, n_heads=4, cond_dim=8),
                dit=dict(depth=2, d_model=32, n_heads=4), checkpoint=POLICY,
                stream=dict(tokens_path=str(tokens), seqs_per_chunk=K, micro_bs=2, round_fp16=True, seed=3,
                            seq_len=SEQ_LEN, n_pos=N_POS, p_min=P_MIN, latent_chunks_per_buffer=2))
    base.update(kw)
    return LDMTrainConfig(**base)


def _worker(rank, world, port, cache, tokens, latents, vae, out_dir, n_steps, resume, result):
    import os

    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": str(world),
                       "RANK": str(rank), "LOCAL_RANK": str(rank)})
    torch.set_num_threads(1)
    from transformers import GPT2LMHeadModel

    from specdec_af.utils import dist as D

    status = {"ok": False}
    try:
        D.init_distributed(backend="gloo")
        gpt2 = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
        for p in gpt2.parameters():
            p.requires_grad_(False)
        cfg = _cfg(tokens, latents, vae, n_steps=n_steps, global_batch=16, micro_batch=8)
        s = train_ldm(cfg, Path(cache), Path(out_dir), device=torch.device("cpu"), gpt2=gpt2, resume_from=resume)
        status = {"ok": True, "steps": s["n_steps_completed"], "world": s["world"]}
    except BaseException:
        status = {"ok": False, "err": traceback.format_exc()}
    finally:
        D.cleanup()
        Path(f"{result}.{rank}").write_text(json.dumps(status))


def _run_world(world, cache, tokens, latents, vae, out_dir, n_steps, resume=None):
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    res = Path(str(out_dir) + f".result{n_steps}")
    mp.spawn(_worker, args=(world, port, str(cache), str(tokens), str(latents), str(vae), str(out_dir), n_steps, resume, str(res)),
             nprocs=world, join=True)
    out = [json.loads(Path(f"{res}.{r}").read_text()) for r in range(world)]
    assert all(o["ok"] for o in out), [o.get("err") for o in out]


def test_dit_elastic_world2_to_world1(tokens_path, ldm_latents, trained_run, gpt2, tmp_path, monkeypatch):  # noqa: F811
    """Global batch 16 = 2 ranks x 8 = 1 rank x 16. A rank-epoch is a buffer of 2 chunks (2 steps at world 2), so 4 steps at
    world 2 consume 2 epochs x 2 ranks x 2 chunks = chunks 0..7; the world-1 continuation must start at chunk 8."""
    cache, vae = trained_run["cache_dir"], trained_run["checkpoint"]
    run = tmp_path / "run"
    _run_world(2, cache, tokens_path, ldm_latents, vae, run, 4)
    raw = load_ldm_checkpoint(run / "checkpoints" / "final.pt")["raw"]
    ts, geo = raw["train_state"], raw["geometry"]
    assert (ts["epoch"], ts["batch_in_epoch"]) == (2, 0) and geo["world"] == 2 and geo["global_batch"] == 16
    assert geo["chunks_per_epoch_per_rank"] == 2 and geo["chunk_offset"] == 0

    from specdec_af.data import stream as S
    seen: list[int] = []
    orig = S.TraceProducer.make_chunk

    def spy(self, c, *a, **k):
        seen.append(int(c))
        return orig(self, c, *a, **k)

    monkeypatch.setattr(S.TraceProducer, "make_chunk", spy)
    s = train_ldm(_cfg(tokens_path, ldm_latents, vae, n_steps=8, global_batch=16, micro_batch=8), cache, run,
                  device=torch.device("cpu"), gpt2=gpt2, resume_from=run / "checkpoints" / "final.pt")
    assert s["complete"] and s["n_steps_completed"] == 8 and s["world"] == 1 and s["global_batch"] == 16
    assert seen[:2] == [8, 9], seen
    g1 = load_ldm_checkpoint(run / "checkpoints" / "final.pt")["raw"]["geometry"]
    assert g1["chunk_offset"] == 8 and g1["world"] == 1


def test_dit_micro_batch_accumulation_matches(tokens_path, ldm_latents, trained_run, gpt2, tmp_path):  # noqa: F811
    """One step of 16 positions as 1 x 16 vs 2 x 8 (accumulated) gives the same weights (per-sample mean loss)."""
    dev, cache, vae = torch.device("cpu"), trained_run["cache_dir"], trained_run["checkpoint"]
    for name, mb in (("one", 16), ("two", 8)):
        train_ldm(_cfg(tokens_path, ldm_latents, vae, n_steps=2, global_batch=16, micro_batch=mb), cache, tmp_path / name,
                  device=dev, gpt2=gpt2)
    a = load_ldm_checkpoint(tmp_path / "one" / "checkpoints" / "final.pt")["raw"]["dit"]
    b = load_ldm_checkpoint(tmp_path / "two" / "checkpoints" / "final.pt")["raw"]["dit"]
    for (n, x), (_, y) in zip(a.items(), b.items()):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-3, msg=n)


def test_dit_wsd_trigger_and_boundary_stop(tokens_path, ldm_latents, trained_run, gpt2, tmp_path):  # noqa: F811
    dev, cache, vae = torch.device("cpu"), trained_run["cache_dir"], trained_run["checkpoint"]
    base = dict(lr_schedule="wsd", lr_warmup_steps=0, lr_min_ratio=0.1, wsd_decay_frac=0.5, wsd_min_decay_steps=2)
    s = train_ldm(_cfg(tokens_path, ldm_latents, vae, n_steps=20, decay_at_step=4, **base), cache, tmp_path / "a", device=dev, gpt2=gpt2)
    assert s["complete"] and s["n_steps_completed"] == 6 and s["n_steps_total"] == 6      # decay [4, 6)
    # wall stop deferred to a round boundary: global_batch 8 at world 1 -> per-rank 8, 1 chunk-epoch = 4 steps? (checked as multiple)
    c = _cfg(tokens_path, ldm_latents, vae, n_steps=40, global_batch=8, micro_batch=8, max_wall_seconds=0.0)
    s2 = train_ldm(c, cache, tmp_path / "b", device=dev, gpt2=gpt2)
    assert not s2["complete"]
    ck = sorted((tmp_path / "b" / "checkpoints").glob("step_*.pt"))[-1]
    raw = load_ldm_checkpoint(ck)["raw"]
    assert raw["train_state"]["batch_in_epoch"] == 0
