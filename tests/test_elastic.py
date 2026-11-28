"""Elastic resume (global batch + round-boundary cursor + gradient accumulation) and the anytime (WSD) schedule."""
from __future__ import annotations

import json
import socket
import traceback
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from specdec_af.training.checkpoint import load_vae_checkpoint
from specdec_af.training.elastic import normalized_cursor, resolve_batches, resume_cursor
from specdec_af.training.schedule import AnytimeSchedule, lr_factor, make_anytime
from specdec_af.training.train import train

from tests.test_stream import _stream_train_cfg, tokens_path  # noqa: F401 (fixture)

POLICY = {"every_minutes": 1e9, "keep_last": 2, "milestone_fracs": [1.0]}


# ---------------------------------------------------------------- pure helpers
def test_resolve_batches():
    legacy = resolve_batches(batch_size=1024, world=8)
    assert (legacy.global_batch, legacy.per_rank, legacy.n_micro, legacy.elastic) == (8192, 1024, 1, False)
    for world, per, nm in ((1, 8192, 8), (2, 4096, 4), (4, 2048, 2), (8, 1024, 1)):
        p = resolve_batches(batch_size=1024, world=world, global_batch=8192, micro_batch=1024)
        assert (p.global_batch, p.per_rank, p.micro, p.n_micro, p.elastic) == (8192, per, 1024, nm, True)
    with pytest.raises(ValueError):
        resolve_batches(batch_size=1, world=3, global_batch=8192)
    with pytest.raises(ValueError):
        resolve_batches(batch_size=1, world=1, global_batch=8192, micro_batch=3000)


def test_resume_cursor_exact_and_elastic():
    g = {"world": 8, "per_rank_batch": 1024, "steps_per_epoch": 64, "chunk_offset": 0}
    same = resume_cursor(g, saved_epoch=10, saved_batch_in_epoch=5, cur_world=8, cur_per_rank=1024, cur_steps_per_epoch=64)
    assert same == {"chunk_offset": 0, "epoch": 10, "batch_in_epoch": 5, "exact": True}   # mid-epoch is fine on the same world
    el = resume_cursor(g, saved_epoch=10, saved_batch_in_epoch=64, cur_world=1, cur_per_rank=8192, cur_steps_per_epoch=8)
    assert el == {"chunk_offset": 88, "epoch": 0, "batch_in_epoch": 0, "exact": False}    # (10 + 1) epochs x 8 ranks
    el2 = resume_cursor(g, saved_epoch=10, saved_batch_in_epoch=0, cur_world=4, cur_per_rank=2048, cur_steps_per_epoch=32)
    assert el2["chunk_offset"] == 80
    # a second elastic hop composes: segment offset 88, then 3 epochs on world 1
    g2 = {"world": 1, "per_rank_batch": 8192, "steps_per_epoch": 8, "chunk_offset": 88}
    el3 = resume_cursor(g2, saved_epoch=3, saved_batch_in_epoch=0, cur_world=8, cur_per_rank=1024, cur_steps_per_epoch=64)
    assert el3["chunk_offset"] == 91
    with pytest.raises(ValueError, match="mid-round"):
        resume_cursor(g, saved_epoch=10, saved_batch_in_epoch=5, cur_world=1, cur_per_rank=8192, cur_steps_per_epoch=8)
    assert normalized_cursor(3, 6, 6) == (4, 0) and normalized_cursor(3, 2, 6) == (3, 2)


def test_anytime_schedule():
    a = AnytimeSchedule(warmup=10, total=1000, min_ratio=0.1, decay_frac=0.15)
    assert (a.decay_start, a.decay_steps, a.total) == (850, 150, 1000)
    assert a.factor(0) == pytest.approx(0.1) and a.factor(500) == 1.0
    assert a.factor(850) == 1.0 and a.factor(999) == pytest.approx(0.1 + 0.9 * (1 / 150), rel=1e-3)
    assert lr_factor(900, warmup=10, total=1000, schedule="wsd", min_ratio=0.1) == pytest.approx(a.factor(900))
    assert a.trigger(400, decay_steps=100) and (a.decay_start, a.decay_steps, a.total, a.triggered) == (400, 100, 500, True)
    assert a.factor(399) == 1.0 and a.factor(450) == pytest.approx(0.55) and a.factor(499) < 0.12
    assert not a.trigger(450)                       # already decaying: no-op
    b = AnytimeSchedule(warmup=0, total=1000, min_ratio=0.1)
    b.load_state_dict(a.state_dict())
    assert (b.decay_start, b.decay_steps, b.total) == (400, 100, 500)
    c = AnytimeSchedule(warmup=0, total=1000, min_ratio=0.0, decay_frac=0.1, min_decay_steps=50)
    assert c.trigger(30) and c.decay_steps == 50    # min length wins over frac x steps-so-far
    d = AnytimeSchedule(warmup=0, total=100, min_ratio=0.0, decay_frac=0.1, min_decay_steps=500)
    assert d.trigger(50) and d.total == 100 and d.decay_steps == 50   # capped by the nominal budget
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched, any_s = make_anytime(opt, warmup=0, total=20, min_ratio=0.5, decay_frac=0.5)
    lrs = []
    for _ in range(20):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sched.step()
    assert lrs[0] == 1.0 and lrs[9] == 1.0 and lrs[19] == pytest.approx(0.5 + 0.5 * (1 / 10), rel=1e-6)


# ---------------------------------------------------------------- elastic resume end to end (CPU, gloo)
def _worker(rank, world, port, v2_cache, tokens, out_dir, n_steps, resume, result):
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
        cfg = _stream_train_cfg(tokens, n_steps, ckpt_policy=POLICY, val_every_steps=0, global_batch=64, micro_batch=32)
        s = train(Path(v2_cache), Path(out_dir), cfg, device=torch.device("cpu"), gpt2=gpt2, resume_from=resume)
        status = {"ok": True, "steps": s["n_steps_completed"], "world": s["world"]}
    except BaseException:
        status = {"ok": False, "err": traceback.format_exc()}
    finally:
        D.cleanup()
        Path(f"{result}.{rank}").write_text(json.dumps(status))


def _run_world(world, v2_cache, tokens, out_dir, n_steps, resume=None):
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    res = Path(str(out_dir) + f".result{n_steps}")
    mp.spawn(_worker, args=(world, port, str(v2_cache), str(tokens), str(out_dir), n_steps, resume, str(res)),
             nprocs=world, join=True)
    out = [json.loads(Path(f"{res}.{r}").read_text()) for r in range(world)]
    assert all(o["ok"] for o in out), [o.get("err") for o in out]


def test_elastic_world2_to_world1_and_back(tokens_path, v2_cache, gpt2, tmp_path, monkeypatch):  # noqa: F811
    """Global batch 64 = 2 ranks x 32 = 1 rank x 64 (2 micro-batches of 32). 6 batches of 32 per chunk, so 6 steps
    at world 2 consume chunks 0,1; the world-1 continuation must start at chunk 2 (no repeat / skip)."""
    run = tmp_path / "run"
    _run_world(2, v2_cache, tokens_path, run, 6)
    g = load_vae_checkpoint(run / "checkpoints" / "final.pt")["train_state"]
    assert (g["epoch"], g["batch_in_epoch"]) == (1, 0)                       # round-boundary cursor
    assert g["geometry"]["world"] == 2 and g["geometry"]["chunk_offset"] == 0 and g["geometry"]["global_batch"] == 64

    from specdec_af.data import stream as S
    seen: list[int] = []
    orig = S.TraceProducer.make_chunk

    def spy(self, c, *a, **k):
        seen.append(int(c))
        return orig(self, c, *a, **k)

    monkeypatch.setattr(S.TraceProducer, "make_chunk", spy)
    s = train(v2_cache, run, _stream_train_cfg(tokens_path, 12, ckpt_policy=POLICY, val_every_steps=0,
                                               global_batch=64, micro_batch=32),
              device=torch.device("cpu"), gpt2=gpt2, resume_from=run / "checkpoints" / "final.pt")
    assert s["complete"] and s["n_steps_completed"] == 12 and s["world"] == 1 and s["global_batch"] == 64
    assert s["positions_seen"] == 12 * 64 / 12                              # same accounting as a world-2 run
    assert seen[0] == 2 and seen[:2] == [2, 3], seen                       # continues at the frontier (6 steps = 2 chunks)
    g1 = load_vae_checkpoint(run / "checkpoints" / "final.pt")["train_state"]["geometry"]
    assert g1["chunk_offset"] == 2 and g1["world"] == 1

    # ... and back up to 2 ranks from the world-1 checkpoint (segment offset 2 + 2 chunk-epochs = frontier 4)
    _run_world(2, v2_cache, tokens_path, run, 18, resume=str(run / "checkpoints" / "final.pt"))
    g2 = load_vae_checkpoint(run / "checkpoints" / "final.pt")["train_state"]["geometry"]
    assert g2["chunk_offset"] == 4 and g2["world"] == 2


def test_elastic_refuses_mid_round_checkpoint(tokens_path, v2_cache, gpt2, tmp_path):  # noqa: F811
    run = tmp_path / "run"
    _run_world(2, v2_cache, tokens_path, run, 4)                             # stops mid chunk-epoch (4 of 6)
    ts = load_vae_checkpoint(run / "checkpoints" / "final.pt")["train_state"]
    assert ts["batch_in_epoch"] == 4
    with pytest.raises(ValueError, match="mid-round"):
        train(v2_cache, run, _stream_train_cfg(tokens_path, 12, ckpt_policy=POLICY, val_every_steps=0,
                                               global_batch=64, micro_batch=32),
              device=torch.device("cpu"), gpt2=gpt2, resume_from=run / "checkpoints" / "final.pt")


def test_wall_stop_waits_for_round_boundary(tokens_path, v2_cache, gpt2, tmp_path):  # noqa: F811
    """A wall-budget stop requested mid chunk-epoch is deferred to the round boundary, so the resume checkpoint is elastic."""
    run = tmp_path / "run"
    cfg = _stream_train_cfg(tokens_path, 30, ckpt_policy=POLICY, val_every_steps=0, global_batch=64, micro_batch=32,
                            max_wall_seconds=0.0, sync_every=1)
    s = train(v2_cache, run, cfg, device=torch.device("cpu"), gpt2=gpt2)
    assert not s["complete"]
    assert s["n_steps_completed"] % 3 == 0 and s["n_steps_completed"] > 0   # world 1: per-rank 64 -> 3 steps per chunk
    ck = sorted((run / "checkpoints").glob("step_*.pt"))[-1]
    ts = load_vae_checkpoint(ck)["train_state"]
    assert ts["batch_in_epoch"] == 0


def test_wsd_trigger_via_step_and_file(tokens_path, v2_cache, gpt2, tmp_path):  # noqa: F811
    cpu = torch.device("cpu")
    base = dict(lr_schedule="wsd", lr_warmup_steps=0, lr_min_ratio=0.1, wsd_decay_frac=0.5, wsd_min_decay_steps=4,
                val_every_steps=0, sync_every=1)
    # nominal 20 steps (decay 10..20); decay_at_step=6 -> decay [6, 10): the run ends at step 10 with a decayed LR
    s = train(v2_cache, tmp_path / "a", _stream_train_cfg(tokens_path, 20, decay_at_step=6, **base), device=cpu, gpt2=gpt2)
    assert s["complete"] and s["n_steps_completed"] == 10 and s["n_steps_total"] == 10
    ck = load_vae_checkpoint(tmp_path / "a" / "checkpoints" / "final.pt")
    assert ck["step"] == 10
    # DECAY_NOW file with an explicit length (3 steps) before the run: triggers at the first sync
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "DECAY_NOW").write_text("3")
    s2 = train(v2_cache, tmp_path / "b", _stream_train_cfg(tokens_path, 20, **base), device=cpu, gpt2=gpt2)
    assert s2["n_steps_completed"] <= 5 and s2["complete"]
    # no trigger: an ordinary WSD run ends at the nominal budget
    s3 = train(v2_cache, tmp_path / "c", _stream_train_cfg(tokens_path, 12, **base), device=cpu, gpt2=gpt2)
    assert s3["n_steps_completed"] == 12
