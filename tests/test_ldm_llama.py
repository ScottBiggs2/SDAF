"""Llama-3.2-1B LDM port: conditioner, key trimming, DiT sizes, DDP, checkpoint policy, W&B guards.

Tiny random :class:`LlamaConfig` models stand in for the (unavailable) real checkpoint. Tests that need the
GPT-2 mini fixtures use the default family; family constants (16 blocks, mask 128002) are checked in a
subprocess with ``SPECDEC_FAMILY=llama32_1b``.

  1. :class:`LlamaPrefixEncoder` layers == HF ``LlamaModel`` (causal flag, llama3 RoPE scaling on); bidirectional
     by default; bucketed pass == full-W masked pass; non-key slots are exactly 0 and cannot influence keys.
  2. [MASK] slots use the learned vector (grad flows, table is frozen / not checkpointed); checkpoint round trip.
  3. ``context_keys`` (trim) + LatentLDM end to end; null rows do not depend on T.
  4. Static batches shard by rank; DDP (gloo, 2 processes) keeps ranks in sync and refuses a geometry change.
  5. Training smoke with the Llama conditioner + checkpoint policy (milestones, rotation, manifest); resume.
  6. ``check_wandb_login``; ``save_sample_image``; DIT_SIZES["L"]; family constants in a subprocess.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from specdec_af.ldm.data import ConditionConfig, ConditionSampler, StaticLatentBatches, LatentTable
from specdec_af.ldm.dit import DiTConfig, LatentDiT, LatentLDM, context_keys, count_params
from specdec_af.ldm.prefix_block import LlamaPrefixEncoder
from specdec_af.ldm.train_ldm import (
    DIT_SIZES,
    LDMTrainConfig,
    build_ldm,
    check_wandb_login,
    flow_weights,
    load_ldm_checkpoint,
    save_sample_image,
    train_ldm,
)

REPO = Path(__file__).resolve().parents[1]
TINY = dict(vocab_size=300, d_model=64, n_heads=8, n_kv_heads=2, d_ff=128, n_layers=2, d_cond=16, mask_id=299)
SCALING = {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
           "original_max_position_embeddings": 64}
# the GPT-2 mini fixtures' vocabulary: ids < 50257, [MASK] = 50257
FIX_ENC = dict(type="llama_layers", init="random", vocab_size=50258, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64,
               n_layers=2, d_cond=8, mask_id=50257, seed=0, lr_mult=0.1)


def _enc(**kw) -> LlamaPrefixEncoder:
    return LlamaPrefixEncoder.random(seed=1, **{**TINY, **kw})


def _keys(B: int, W: int, seed: int = 0) -> torch.Tensor:
    """Random suffix key spans (always ending at the last slot) incl. a 1-slot and a full row."""
    g = torch.Generator().manual_seed(seed)
    first = torch.randint(0, W, (B,), generator=g)
    first[0], first[1] = W - 1, 0
    return torch.arange(W)[None] >= first[:, None]


# ----------------------------------------------------------------------
# 1-2. Conditioner
# ----------------------------------------------------------------------

def test_layers_match_hf_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=512,
                      rope_theta=500000.0, rope_scaling=SCALING)
    torch.manual_seed(0)
    hf = LlamaForCausalLM(cfg).eval()
    enc = LlamaPrefixEncoder.from_hf(hf, n_layers=2, d_cond=16, mask_id=299)
    ids = torch.randint(0, 290, (3, 20))
    with torch.no_grad():
        ref = hf.model(input_ids=ids, output_hidden_states=True).hidden_states[2]
        x = enc.embed_table[ids].float()
        ang = torch.outer(torch.arange(20).float(), enc.inv_freq)
        for layer in enc.layers:
            x = layer(x, ang.cos(), ang.sin(), None, causal=True)
    torch.testing.assert_close(x, ref, atol=1e-3, rtol=0)   # table is bf16: Llama's own storage dtype


def test_bidirectional_and_bucketing_exact():
    enc = _enc(bucket_caps=(4, 9, 16))
    ids = torch.randint(0, 290, (6, 24))
    km = _keys(6, 24)
    with torch.no_grad():
        a = enc(ids, km)
        b = enc(ids, km, bucket=False)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
        # not causal: a later token changes an earlier slot's output
        ids2 = ids.clone()
        ids2[2, -1] = (ids2[2, -1] + 1) % 290
        assert (enc(ids2, km)[2, -3] - a[2, -3]).abs().max() > 1e-6 or not km[2, -3]
        # non-key slots: exactly 0, and their ids cannot influence anything
        assert (a[~km] == 0).all()
        ids3 = ids.clone()
        ids3[~km] = 7
        torch.testing.assert_close(enc(ids3, km), a, atol=0, rtol=0)
        # full-span key mask and no mask agree
        torch.testing.assert_close(enc(ids), enc(ids, torch.ones_like(km)), atol=0, rtol=0)


def test_mask_vector_and_checkpoint_state():
    enc = _enc()
    assert "embed_table" not in enc.state_dict() and not any(n.startswith("embed") for n, _ in enc.named_parameters())
    ids = torch.randint(0, 290, (3, 12))
    ids[:, 3:6] = enc.mask_id
    enc(ids).square().sum().backward()
    assert enc.mask_embed.grad is not None and enc.mask_embed.grad.abs().sum() > 0
    assert enc.embed_table.grad is None
    g = enc.lr_groups()
    assert len(g["layers"]) == len(list(enc.layers.parameters())) and len(g["new"]) == 4
    # the mask id's table row is never read: changing it changes nothing
    with torch.no_grad():
        y = enc(ids)
        enc.embed_table[enc.mask_id] += 5
        torch.testing.assert_close(enc(ids), y, atol=0, rtol=0)
    # frozen layers: only the head + [MASK] vector train
    fr = _enc(trainable=False)
    assert not any(p.requires_grad for p in fr.layers.parameters()) and fr.mask_embed.requires_grad
    # round trip
    other = _enc()
    other.load_checkpoint_state({k: v + 1 for k, v in enc.checkpoint_state().items()})
    torch.testing.assert_close(other.mask_embed, enc.mask_embed + 1)
    with pytest.raises(ValueError, match="vocabulary"):
        LlamaPrefixEncoder(**{**TINY, "mask_id": 300})


def test_pretrained_loader_reads_only_needed_tensors(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=8, num_key_value_heads=2, tie_word_embeddings=True)
    hf = LlamaForCausalLM(cfg).eval()
    hf.save_pretrained(tmp_path / "snap")
    enc = LlamaPrefixEncoder.from_pretrained(path=tmp_path / "snap", n_layers=2, d_cond=16, mask_id=299)
    ref = LlamaPrefixEncoder.from_hf(hf, n_layers=2, d_cond=16, mask_id=299)
    assert enc.source["init"] == "pretrained" and enc.n_layers == 2
    torch.testing.assert_close(enc.layers.state_dict()["1.mlp.down_proj.weight"],
                               ref.layers.state_dict()["1.mlp.down_proj.weight"])
    assert (enc.embed_table == ref.embed_table).all()


# ----------------------------------------------------------------------
# 3. Keys + LatentLDM
# ----------------------------------------------------------------------

def test_context_keys_trim():
    W = 8
    vis = torch.zeros(3, W, dtype=torch.bool)
    vis[0, 5:] = True              # suffix m = 2
    vis[1, 2] = vis[1, 7] = True   # holes
    T = torch.tensor([20, 20, 3])  # row 2 is null (nothing visible)
    null = ~vis.any(-1)
    k = context_keys(T, null, vis, W, trim_hidden_prefix=True)
    assert k.tolist() == [[False] * 5 + [True] * 3, [False] * 2 + [True] * 6, [False] * 7 + [True]]
    # default (D18): pre-start slots only; null rows keep every slot
    d = context_keys(T, null, vis, W)
    assert d[0].all() and d[2].all()
    assert context_keys(T, null, vis, W, mask_prestart=False) is None


def test_ldm_with_llama_encoder_end_to_end():
    W, n, d = 16, 4, 6
    enc = _enc()
    dit = LatentDiT(DiTConfig(d_latent=d, n_tokens=n, depth=2, d_model=32, n_heads=4, d_cond=16, n_positions=64,
                              ctx_len=W, trim_hidden_prefix=True))
    for p in dit.parameters():     # un-zero the adaLN-Zero / output layers so the check is not vacuous
        torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else None
    ldm = LatentLDM(enc, dit, mask_id=299)
    B = 5
    vis = _keys(B, W)
    vis[2] = False                 # a null row
    ids = torch.where(vis, torch.randint(0, 290, (B, W)), torch.full((B, W), 299))
    cond = {"ids": ids, "visible": vis, "T": torch.tensor([30, 30, 30, 4, 30])}
    z, t = torch.randn(B, n, d), torch.rand(B)
    v = ldm(z, t, cond)
    assert v.shape == (B, n, d) and torch.isfinite(v).all()
    # null rows model the unconditional prior: T and the (all-mask) window content cannot matter
    c2 = {**cond, "T": torch.tensor([30, 30, 50, 4, 30])}
    torch.testing.assert_close(ldm(z, t, c2)[2], v[2], atol=1e-5, rtol=0)
    # trimming is exact: leading hidden slots carry nothing (changing their ids changes nothing)
    ids2 = ids.clone()
    ids2[~vis & (torch.arange(W)[None] < 3)] = 5
    torch.testing.assert_close(ldm(z, t, {**cond, "ids": ids2}), v, atol=1e-5, rtol=0)
    # sample() runs through encode / null_cond
    x = ldm.sample(cond, torch.randn(B, n, d), steps=2, cfg_w=1.5)
    assert x.shape == (B, n, d)
    # encoder gradients arrive through the DiT's cross-attention
    ldm(z, t, cond).square().sum().backward()
    assert enc.out_proj.weight.grad is not None


def test_cross_attention_buckets_exact():
    W, n, d, B = 24, 4, 6, 7
    mk = lambda caps: LatentDiT(DiTConfig(d_latent=d, n_tokens=n, depth=2, d_model=32, n_heads=4, d_cond=16,
                                          n_positions=64, ctx_len=W, trim_hidden_prefix=True, bucket_ctx_caps=caps))
    a, b = mk(None), mk((4, 9, 16))
    for dit in (a, b):
        torch.manual_seed(0)
        for p in dit.parameters():
            torch.nn.init.normal_(p, std=0.05)
    vis = _keys(B, W)
    T, null = torch.full((B,), 30), ~vis.any(-1)
    ctx = torch.randn(B, W, 16)
    z, t = torch.randn(B, n, d), torch.rand(B)
    with torch.no_grad():
        torch.testing.assert_close(b(z, t, ctx, T, null, visible=vis), a(z, t, ctx, T, null, visible=vis),
                                   atol=1e-5, rtol=0)
    b(z, t, ctx, T, null, visible=vis).square().sum().backward()   # grads flow through the bucketed path
    assert b.blocks[0].cross.k.weight.grad is not None


def test_plain_dit_sizes_and_param_counts():
    assert DIT_SIZES["L"] == {"depth": 24, "d_model": 1024, "n_heads": 16}
    for name, want in (("B", (160e6, 170e6)), ("L", (555e6, 570e6))):
        dit = LatentDiT(DiTConfig.from_dict(DIT_SIZES[name], d_latent=512, d_cond=1024, n_tokens=16))
        assert want[0] < count_params(dit) < want[1], (name, count_params(dit))


def test_flow_weights_terminal_key():
    cfg = LDMTrainConfig(latents_dir="x", loss_weights={"block": {0: 4.0, "terminal": 4.0}})
    ldm = LatentLDM(_enc(), LatentDiT(DiTConfig(d_latent=4, n_tokens=6, depth=1, d_model=16, n_heads=2, d_cond=16,
                                                n_positions=8, ctx_len=8)), mask_id=299)
    w = flow_weights(cfg, ldm)
    assert w[0, 0] == w[5, 0] and w[0, 0] > w[1, 0]


def test_llama_family_constants_subprocess():
    code = ("from specdec_af.ldm.data import MASK_ID, ConditionConfig\n"
            "from specdec_af.ldm.dit import DiTConfig\n"
            "from specdec_af.models.chunk_index import TERMINAL_BLOCK\n"
            "assert MASK_ID == 128002 and DiTConfig().n_tokens == 16 and TERMINAL_BLOCK == 15\n"
            "try:\n    ConditionConfig(mask_id=128256)\nexcept ValueError: pass\nelse: raise SystemExit('no vocab check')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                       env={**os.environ, "SPECDEC_FAMILY": "llama32_1b", "PYTHONPATH": str(REPO)})
    assert r.returncode == 0, r.stderr


def test_sampler_rejects_mask_id_in_text():
    s = ConditionSampler(ConditionConfig(W=16, mask_id=50257))
    seq = torch.randint(0, 100, (2, 20))
    seq[0, 3] = 50257
    with pytest.raises(ValueError, match="occurs in the token stream"):
        s.sample(seq, torch.tensor([10, 10]), generator=torch.Generator().manual_seed(0))


# ----------------------------------------------------------------------
# 4. Sharding + DDP
# ----------------------------------------------------------------------

def test_static_batches_shard_by_rank(ldm_latents, trained_run):
    table = LatentTable(ldm_latents, trained_run["cache_dir"])
    rows = table.train_rows()
    one = StaticLatentBatches(table, rows, batch_size=8, seed=0)
    r0 = StaticLatentBatches(table, rows, batch_size=4, seed=0, rank=0, world=2)
    r1 = StaticLatentBatches(table, rows, batch_size=4, seed=0, rank=1, world=2)
    assert r0.batches_per_epoch == one.batches_per_epoch
    a, b0, b1 = next(iter(one)), next(iter(r0)), next(iter(r1))
    assert torch.equal(torch.cat([b0["row"], b1["row"]]), a["row"])


def _cfg(ldm_latents, trained_run, **kw) -> LDMTrainConfig:
    base = dict(latents_dir=str(ldm_latents), vae_checkpoint=str(trained_run["checkpoint"]), data_source="static",
                batch_size=4, lr=1e-3, lr_warmup_steps=2, ema_decay=0.9, n_steps=6, val_every_steps=0,
                val_positions=16, val_max_positions=16, checkpoint_every_steps=0, log_every=1, seed=0,
                condition={}, encoder=FIX_ENC, dit=dict(depth=2, d_model=32, n_heads=4), flow={"p_token_t": 0.3})
    base.update(kw)
    return LDMTrainConfig(**base)


def _ddp_worker(rank, world, rdv, cfg_dict, cache_dir, out_dir, q):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"file://{rdv}", rank=rank, world_size=world)
    try:
        cfg = LDMTrainConfig(**cfg_dict)
        s = train_ldm(cfg, Path(cache_dir), Path(out_dir), device=torch.device("cpu"))
        ck = load_ldm_checkpoint(Path(out_dir) / "checkpoints" / "final.pt")
        flat = torch.cat([p.flatten() for p in ck["ema"].parameters()])
        # EMA and weights must be identical on every rank (checked on the live objects through the saved copy)
        gathered = [torch.zeros_like(flat) for _ in range(world)]
        dist.all_gather(gathered, flat)
        q.put((rank, s["n_steps_completed"], s["global_batch"], all(torch.equal(gathered[0], g) for g in gathered)))
        dist.barrier()
        if rank == 0:   # resume geometry: a different world must be refused
            pass
    finally:
        dist.destroy_process_group()


def test_ddp_two_ranks_sync_and_geometry(ldm_latents, trained_run, tmp_path):
    cfg = _cfg(ldm_latents, trained_run, n_steps=4, checkpoint={"policy": True, "every_minutes": 0.0,
                                                                "milestone_fracs": [0.5]})
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    from dataclasses import asdict
    mp.spawn(_ddp_worker, args=(2, str(tmp_path / "rdv"), asdict(cfg), str(trained_run["cache_dir"]),
                                str(tmp_path / "run"), q), nprocs=2, join=True)
    res = sorted(q.get(timeout=30) for _ in range(2))
    assert [r[1] for r in res] == [4, 4] and [r[2] for r in res] == [8, 8] and all(r[3] for r in res)
    assert (tmp_path / "run" / "milestones" / "step_00000002.pt").exists()  # ceil(0.5 × 4)
    assert (tmp_path / "run" / "manifest.json").exists()
    ck = load_ldm_checkpoint(tmp_path / "run" / "checkpoints" / "final.pt")
    geo = ck["raw"]["geometry"]   # the geometry also carries the elastic-resume fields (cursor semantics)
    assert {k: geo[k] for k in ("world", "per_rank_batch", "global_batch")} == {"world": 2, "per_rank_batch": 4, "global_batch": 8}
    assert geo["elastic"] is False and geo["chunk_offset"] == 0 and "steps_per_epoch" in geo
    with pytest.raises(ValueError, match="geometry"):   # world 1 vs the world-2 checkpoint
        train_ldm(_cfg(ldm_latents, trained_run, n_steps=8), trained_run["cache_dir"], tmp_path / "run",
                  device=torch.device("cpu"), resume_from="auto")


# ----------------------------------------------------------------------
# 5. Training smoke with the Llama conditioner + policy
# ----------------------------------------------------------------------

def test_train_llama_encoder_policy_and_resume(ldm_latents, trained_run, tmp_path):
    dev = torch.device("cpu")
    pol = {"policy": True, "every_minutes": 0.0, "keep_last": 2, "milestone_fracs": [0.25, 0.5]}
    cfg = _cfg(ldm_latents, trained_run, n_steps=8, val_every_steps=4, checkpoint=pol, precision="bf16",
               loss_weights={"block": {0: 4.0, "terminal": 4.0}, "terminal_logit_kl": 0.0})
    s = train_ldm(cfg, trained_run["cache_dir"], tmp_path / "run", device=dev)
    ck_dir = tmp_path / "run" / "checkpoints"
    assert s["complete"] and (ck_dir / "final.pt").exists() and (tmp_path / "run" / "milestones" / "step_00000002.pt").exists()
    assert (tmp_path / "run" / "milestones" / "step_00000004.pt").exists() and len(list(ck_dir.glob("step_*.pt"))) <= 2
    assert (tmp_path / "run" / "manifest.json").exists()
    ck = load_ldm_checkpoint(ck_dir / "final.pt")
    assert isinstance(ck["ldm"].encoder, LlamaPrefixEncoder) and ck["ldm"].dit.cfg.trim_hidden_prefix
    assert ck["raw"]["encoder"] is not None and "embed_table" not in ck["raw"]["encoder"]
    assert s["n_params_encoder_trainable"] > 0 and ck["raw"]["geometry"]["world"] == 1
    mile = load_ldm_checkpoint(tmp_path / "run" / "milestones" / "step_00000004.pt")
    assert mile["train_state"] is None and mile["step"] == 4
    # resume (exact, like the MDLM path): 8 == 4 + resume + 4
    train_ldm(_cfg(ldm_latents, trained_run, n_steps=4, loss_weights=cfg.loss_weights), trained_run["cache_dir"],
              tmp_path / "b", device=dev)
    train_ldm(_cfg(ldm_latents, trained_run, n_steps=8, loss_weights=cfg.loss_weights), trained_run["cache_dir"],
              tmp_path / "b", device=dev, resume_from="auto")
    b = load_ldm_checkpoint(tmp_path / "b" / "checkpoints" / "final.pt")
    assert b["step"] == 8


def test_build_ldm_llama_sets_dims():
    cfg = LDMTrainConfig(latents_dir="x", encoder=FIX_ENC, dit=dict(depth=1, d_model=32, n_heads=4),
                         condition={"W": 16, "mask_id": FIX_ENC["mask_id"]})  # default mask_id is family-dependent
    ldm = build_ldm(cfg, d_latent=6, n_positions=16)
    assert ldm.dit.cfg.d_cond == FIX_ENC["d_cond"] and ldm.dit.cfg.trim_hidden_prefix and ldm.mask_id == 50257


# ----------------------------------------------------------------------
# 6. W&B guard + sample image
# ----------------------------------------------------------------------

def test_require_wandb(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))      # no ~/.netrc
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    check_wandb_login("proj", False)                  # not required
    check_wandb_login(None, True)                     # no project
    with pytest.raises(SystemExit, match="no W&B login"):
        check_wandb_login("proj", True)
    monkeypatch.setenv("WANDB_MODE", "offline")
    check_wandb_login("proj", True)
    monkeypatch.delenv("WANDB_MODE")
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    check_wandb_login("proj", True)


def test_sample_image(tmp_path):
    pytest.importorskip("matplotlib")
    W, n, d = 16, 4, 6
    ldm = LatentLDM(_enc(), LatentDiT(DiTConfig(d_latent=d, n_tokens=n, depth=1, d_model=32, n_heads=4, d_cond=16,
                                                n_positions=64, ctx_len=W, trim_hidden_prefix=True)), mask_id=299)
    vis = _keys(4, W)
    batch = {"z0": torch.randn(4, n, d), "ids": torch.randint(0, 290, (4, W)), "visible": vis,
             "T": torch.full((4,), 30), "m": torch.zeros(4, dtype=torch.long), "regime": torch.ones(4, dtype=torch.long)}
    out = save_sample_image(ldm, ldm.dit, batch, tmp_path / "s" / "x.png", steps=2)
    assert out is not None and out.stat().st_size > 1000
