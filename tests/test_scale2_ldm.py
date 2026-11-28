"""Scale-2 DiT changes (specdec_af.ldm.dit / prefix_block / train_ldm / flow).

  1. LatentInterface: identity by default; fit standardizes every dim (no dead-dim mask since
     2026-11-28) and round-trips; a legacy (pre-11-28) ``keep`` mask still pins / decodes to the mean.
  2. Weighted flow loss: all-ones weights = the plain mean; block weights act per block.
  3. MDLM encoder with n_blocks = 2 equals the full model's block-1 output; block 0 unchanged.
  4. Training with the latent interface, block weights, cosine LR and a trainable 2-block encoder:
     runs, saves the interface, samples come back in raw coordinates.
  5. The regression baseline trains and samples deterministically (noise-independent).
  6. The options removed on 2026-11-28 (``drop_dead``, ``dead_kl``, DiT ``terminal_logit_kl`` > 0) are
     refused; their false / zero values (older configs) are accepted.
"""
from __future__ import annotations

import csv

import numpy as np
import pytest
import torch

from specdec_af.ldm.dit import LatentInterface
from specdec_af.ldm.flow import rf_loss
from specdec_af.ldm.prefix_block import MDLMBlock0Encoder, MDLMFull, load_mdlm_state
from specdec_af.ldm.train_ldm import LDMTrainConfig, flow_weights, load_ldm_checkpoint, train_ldm

from tests.test_ldm_prefix import SMALL, _fake_checkpoint


def test_latent_interface_fit_and_roundtrip():
    lat = LatentInterface(2, 4)
    z = torch.randn(5, 2, 4)
    assert lat.is_identity and torch.equal(lat.encode(z), z) and torch.equal(lat.decode(z), z)
    g = torch.Generator().manual_seed(0)
    mu = 3.0 + 2.0 * torch.randn(4000, 2, 4, generator=g)
    mu[:, 1, 2] = 0.01 * torch.randn(4000, generator=g)  # a near-prior dim: still kept and standardized
    summ = lat.fit(mu)
    assert lat.keep.all() and summ["dims"] == 8 and summ["n_rows"] == 4000 and summ["n_std_clamped"] == 0
    x = lat.encode(mu[:2000])
    assert float(x.mean(0).abs().max()) < 0.15 and float((x.std(0) - 1).abs().max()) < 0.15
    torch.testing.assert_close(lat.decode(x), mu[:2000], rtol=1e-5, atol=1e-5)
    # Legacy checkpoint: a False entry in ``keep`` (written before 11-28) pins x to 0 and decodes to the mean.
    lat.keep[1, 2] = False
    x = lat.encode(mu[:100])
    assert torch.all(x[:, 1, 2] == 0)
    assert torch.allclose(lat.decode(x)[:, 1, 2], lat.mean[1, 2].expand(100))


def test_weighted_rf_loss():
    g = torch.Generator().manual_seed(1)
    v, z0, eps = (torch.randn(3, 12, 8, generator=g) for _ in range(3))
    torch.testing.assert_close(rf_loss(v, z0, eps, torch.ones(12, 8)), rf_loss(v, z0, eps))
    w = torch.zeros(12, 8)
    w[11] = 1.0
    only11 = (v[:, 11] - (eps[:, 11] - z0[:, 11])).pow(2).mean(-1)
    torch.testing.assert_close(rf_loss(v, z0, eps, w), only11)


def test_encoder_two_blocks_matches_full_model(tmp_path):
    path = tmp_path / "model.safetensors"
    _fake_checkpoint(path)
    one = MDLMBlock0Encoder.from_pretrained(path=path, n_heads=SMALL["n_heads"])
    two = MDLMBlock0Encoder.from_pretrained(path=path, n_heads=SMALL["n_heads"], n_blocks=2, trainable=True)
    assert all(p.requires_grad for p in two.parameters()) and two.source["n_blocks"] == 2
    ids = torch.randint(0, SMALL["vocab_size"], (3, 11))
    full = MDLMFull.from_state(load_mdlm_state(path=path), **SMALL, n_blocks=2)
    _, hs = full(ids)
    torch.testing.assert_close(two(ids), hs[2], rtol=0, atol=1e-6)
    torch.testing.assert_close(one(ids), hs[1], rtol=0, atol=0)
    r1, r2 = MDLMBlock0Encoder.random(seed=3, **SMALL), MDLMBlock0Encoder.random(seed=3, n_blocks=2, **SMALL)
    assert all(torch.equal(a, b) for a, b in zip(r1.block.state_dict().values(), r2.block.state_dict().values()))
    with pytest.raises(ValueError):
        MDLMBlock0Encoder(**SMALL, n_blocks=0)


def _cfg(ldm_latents, trained_run, **kw) -> LDMTrainConfig:
    base = dict(latents_dir=str(ldm_latents), vae_checkpoint=str(trained_run["checkpoint"]), data_source="static",
                z_source="mu", max_train_rows=12, batch_size=8, lr=1e-3, lr_warmup_steps=2, ema_decay=0.9,
                n_steps=6, val_every_steps=3, val_positions=16, val_max_positions=16, checkpoint_every_steps=0,
                log_every=1, seed=0, condition={},
                encoder=dict(init="random", vocab_size=50258, hidden_dim=32, n_heads=4, cond_dim=8),
                dit=dict(depth=2, d_model=32, n_heads=4))
    base.update(kw)
    return LDMTrainConfig(**base)


def test_train_scale2_dit(ldm_latents, trained_run, tmp_path):
    cfg = _cfg(ldm_latents, trained_run, lr_schedule="cosine", lr_min_ratio=0.1,
               latent_interface={"standardize": True, "fit_rows": 40},
               loss_weights={"block": {11: 4.0}},
               encoder=dict(init="random", vocab_size=50258, hidden_dim=32, n_heads=4, cond_dim=8, n_blocks=2,
                            trainable=True, lr_mult=0.1))
    summary = train_ldm(cfg, trained_run["cache_dir"], tmp_path / "run", device=torch.device("cpu"))
    assert summary["complete"]
    with open(tmp_path / "run" / "training_log.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert "head_kl" not in rows[0] and all(np.isfinite(float(r["loss"])) for r in rows)
    lrs = [float(r["lr"]) for r in rows]
    assert lrs[-1] < lrs[2]  # cosine decay after warmup
    ck = load_ldm_checkpoint(tmp_path / "run" / "checkpoints" / "final.pt")
    ldm = ck["ldm"]
    assert not ldm.latents.is_identity and ldm.latents.keep.all()
    assert 0 < ck["raw"]["latent_interface_fit"]["n_rows"] <= 40
    assert ldm.encoder.n_blocks == 2 and ck["raw"]["encoder"] is not None
    assert ck["train_state"]["optimizer"]["param_groups"][1]["lr"] == pytest.approx(
        ck["train_state"]["optimizer"]["param_groups"][0]["lr"] * 0.1)
    w = flow_weights(ck["config"], ldm)
    assert w is not None and float(w[11].max()) > float(w[0].max())
    cond = {"ids": torch.full((2, ck["config"].condition["W"]), 50257), "T": torch.tensor([40, 50])}
    cond["visible"] = torch.zeros_like(cond["ids"], dtype=torch.bool)
    z = ldm.sample(cond, torch.randn(2, 12, ldm.dit.cfg.d_latent), steps=2, dit=ck["ema"])
    assert z.shape == (2, 12, ldm.dit.cfg.d_latent) and torch.isfinite(z).all()


def test_train_regress_baseline(ldm_latents, trained_run, tmp_path):
    cfg = _cfg(ldm_latents, trained_run, objective="regress", latent_interface={"standardize": True})
    train_ldm(cfg, trained_run["cache_dir"], tmp_path / "run", device=torch.device("cpu"))
    ck = load_ldm_checkpoint(tmp_path / "run" / "checkpoints" / "final.pt")
    ldm = ck["ldm"]
    assert ldm.objective == "regress"
    W = ck["config"].condition["W"]
    cond = {"ids": torch.randint(0, 50257, (2, W)), "visible": torch.ones(2, W, dtype=torch.bool),
            "T": torch.tensor([W - 1, W - 1])}
    a = ldm.sample(cond, torch.randn(2, 12, ldm.dit.cfg.d_latent), dit=ck["ema"])
    b = ldm.sample(cond, torch.randn(2, 12, ldm.dit.cfg.d_latent), dit=ck["ema"])
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("kw", [dict(latent_interface={"standardize": True, "drop_dead": True}),
                                dict(latent_interface={"standardize": True, "dead_kl": 0.11}),
                                dict(loss_weights={"block": {11: 4.0}, "terminal_logit_kl": 0.1})])
def test_removed_options_refused(ldm_latents, trained_run, tmp_path, kw):
    with pytest.raises(ValueError, match="removed 2026-11-28"):
        train_ldm(_cfg(ldm_latents, trained_run, **kw), trained_run["cache_dir"], tmp_path / "run",
                  device=torch.device("cpu"))


def test_removed_options_zero_accepted():
    from specdec_af.ldm.train_ldm import check_removed_options
    check_removed_options(LDMTrainConfig(latents_dir="unused", latent_interface={"standardize": True, "drop_dead": False},
                                         loss_weights={"block": {11: 4.0}, "terminal_logit_kl": 0.0,
                                                       "head_t_power": 2.0}))
