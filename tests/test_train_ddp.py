"""DDP VAE training on CPU (gloo, 2 ranks): rank-strided stream, rank-0 files, exact resume, geometry guard.

Workers are spawned processes (``torch.multiprocessing``); each runs :func:`specdec_af.training.train.train`
on the mini cache + token array with the frozen GPT-2 (cached weights, no network).
"""
from __future__ import annotations

import json
import socket
import traceback
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from specdec_af.training.checkpoint import load_vae_checkpoint
from specdec_af.training.train import train
from specdec_af.utils.ckpt_policy import ResumeMismatchError

from tests.test_stream import _stream_train_cfg, tokens_path  # noqa: F401 (fixture)

POLICY = {"every_minutes": 1e9, "keep_last": 2, "milestone_fracs": [0.5, 1.0]}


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
        cfg = _stream_train_cfg(tokens, n_steps, ckpt_policy=POLICY, val_every_steps=0)
        s = train(Path(v2_cache), Path(out_dir), cfg, device=torch.device("cpu"), gpt2=gpt2,
                  resume_from=resume)
        status = {"ok": True, "steps": s["n_steps_completed"], "world": s["world"],
                  "positions_seen": s["positions_seen"]}
    except BaseException:  # report to the parent instead of hanging the group
        status = {"ok": False, "err": traceback.format_exc()}
    finally:
        D.cleanup()
        Path(f"{result}.{rank}").write_text(json.dumps(status))


def _run(world, v2_cache, tokens, out_dir, n_steps, resume=None):
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    res = Path(str(out_dir) + f".result{n_steps}")
    mp.spawn(_worker, args=(world, port, str(v2_cache), str(tokens), str(out_dir), n_steps, resume, str(res)),
             nprocs=world, join=True)
    out = [json.loads(Path(f"{res}.{r}").read_text()) for r in range(world)]
    assert all(o["ok"] for o in out), [o.get("err") for o in out]
    return out


def test_ddp_two_ranks_resume_and_geometry(tokens_path, v2_cache, gpt2, tmp_path):  # noqa: F811
    full, part = tmp_path / "full", tmp_path / "part"
    out = _run(2, v2_cache, tokens_path, full, 12)
    assert all(o["steps"] == 12 and o["world"] == 2 for o in out)
    assert out[0]["positions_seen"] == 12 * 2 * 32 / 12  # global batch 64 items / 12 blocks per position

    # rank 0 alone writes files: final + milestones (weights only) + manifest
    fin = load_vae_checkpoint(full / "checkpoints" / "final.pt")
    assert fin["train_state"]["geometry"]["world"] == 2 and fin["train_state"]["geometry"]["per_rank_batch"] == 32
    assert sorted(p.name for p in (full / "milestones").glob("*.pt")) == ["step_00000006.pt", "step_00000012.pt"]
    ms = load_vae_checkpoint(full / "milestones" / "step_00000006.pt")
    assert ms["train_state"] is None and ms["step"] == 6
    man = json.loads((full / "manifest.json").read_text())
    assert man["world"] == 2 and "checkpoints/final.pt" in man["files"]
    assert json.loads((full / "training_summary.json").read_text())["world"] == 2

    # 6 + resume + 6 == 12 (same cursor on both ranks, per-rank noise a function of (seed, rank, step))
    _run(2, v2_cache, tokens_path, part, 6)
    _run(2, v2_cache, tokens_path, part, 12, resume=str(part / "checkpoints" / "final.pt"))
    a = load_vae_checkpoint(full / "checkpoints" / "final.pt")
    b = load_vae_checkpoint(part / "checkpoints" / "final.pt")
    for k, v in a["vae"].state_dict().items():
        torch.testing.assert_close(v, b["vae"].state_dict()[k], atol=1e-5, rtol=1e-4, msg=f"param {k}")
    assert a["train_state"]["epoch"] == b["train_state"]["epoch"]
    assert a["train_state"]["batch_in_epoch"] == b["train_state"]["batch_in_epoch"]

    # a world-size mismatch is refused with a clear error
    with pytest.raises(ResumeMismatchError, match="world"):
        train(v2_cache, tmp_path / "x", _stream_train_cfg(tokens_path, 12), device=torch.device("cpu"), gpt2=gpt2,
              resume_from=part / "checkpoints" / "final.pt")
