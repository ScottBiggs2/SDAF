"""CheckpointPolicy: rotation, wall-time cadence, milestones, atomic saves, manifest, geometry guard."""
from __future__ import annotations

import json

import pytest
import torch

from specdec_af.utils.ckpt_policy import (
    CheckpointPolicy, ResumeMismatchError, atomic_torch_save, list_step_files, sha256_file, validate_resume,
    write_manifest,
)


def test_resume_cadence_rotation_and_numeric_order(tmp_path):
    pol = CheckpointPolicy(tmp_path, total_steps=1000, keep_last=3, every_minutes=30, start_time=0.0)
    assert not pol.should_save_resume(10, 29 * 60)
    assert pol.should_save_resume(10, 30 * 60)
    for i, step in enumerate((999_999, 1_000_000, 1_000_100, 1_000_200, 1_000_300)):  # crosses 6 → 7 digits
        atomic_torch_save({"s": step}, pol.resume_path(step))
        pol.mark_saved(step, 60.0 * 40 * (i + 1))
        pol.rotate()
    assert [int(p.stem.split("_")[1]) for p in list_step_files(pol.resume_dir)] == [1_000_100, 1_000_200, 1_000_300]
    assert pol.latest_resume().name == "step_01000300.pt"
    assert not pol.should_save_resume(0, 60.0 * 40 * 5 + 60)  # just saved
    atomic_torch_save({}, pol.final_path)
    assert pol.latest_resume() == pol.final_path


def test_milestones_fire_once_and_catch_up(tmp_path):
    pol = CheckpointPolicy(tmp_path, total_steps=1000, milestone_fracs=(0.01, 0.1, 0.5, 1.0))
    assert pol.milestones_due(5) == []
    due = pol.milestones_due(10)
    assert [f for f, _ in due] == [0.01] and due[0][1].name == "step_00000010.pt"
    atomic_torch_save({}, due[0][1])
    assert pol.milestones_due(10) == []
    # a resumed run that is already past several thresholds writes all the missing ones, named by threshold
    names = [p.name for _, p in pol.milestones_due(600)]
    assert names == ["step_00000100.pt", "step_00000500.pt"]
    assert [f for f, _ in pol.milestones_due(1000)][-1] == 1.0


def test_atomic_save_leaves_no_tmp_and_survives_failed_write(tmp_path):
    p = tmp_path / "a.pt"
    atomic_torch_save({"v": 1}, p)
    assert not list(tmp_path.glob("*.tmp"))

    class Boom:
        def __reduce__(self):
            raise RuntimeError("kill mid-write")

    with pytest.raises(RuntimeError):
        atomic_torch_save({"v": Boom()}, p)
    assert torch.load(p, weights_only=True) == {"v": 1}  # old file intact


def test_manifest_hashes_and_reuses(tmp_path):
    pol = CheckpointPolicy(tmp_path, total_steps=100)
    atomic_torch_save({"w": torch.zeros(3)}, pol.milestone_path(10))
    atomic_torch_save({"w": torch.ones(3)}, pol.final_path)
    extra = tmp_path / "stats.pt"
    atomic_torch_save({"m": 1}, extra)
    m1 = json.loads(write_manifest(tmp_path, config={"lr": 1}, world=8, step=100, positions_seen=123,
                                   extra_files=[extra]).read_text())
    assert m1["world"] == 8 and m1["config"] == {"lr": 1} and m1["family"] == "gpt2"
    assert m1["files"]["checkpoints/final.pt"]["sha256"] == sha256_file(pol.final_path)
    assert "milestones/step_00000010.pt" in m1["files"] and "stats.pt" in m1["files"]
    m2 = json.loads(write_manifest(tmp_path, step=101).read_text())
    assert m2["files"]["checkpoints/final.pt"] == m1["files"]["checkpoints/final.pt"]


def test_validate_resume_refuses_mismatch():
    cur = {"world": 8, "n_pos": 64, "seqs_per_chunk": 64, "family": "llama32_1b", "per_rank_batch": 1024}
    validate_resume(dict(cur), cur)
    for key, bad in (("world", 4), ("n_pos", 32), ("seqs_per_chunk", 128), ("family", "gpt2")):
        with pytest.raises(ResumeMismatchError, match=key):
            validate_resume({**cur, key: bad}, cur)
    validate_resume(None, {**cur, "world": 1})  # pre-DDP checkpoint, single process: fine
    with pytest.raises(ResumeMismatchError):
        validate_resume(None, cur)
