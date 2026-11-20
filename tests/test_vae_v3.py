"""VAE v3 (residual towers + FiLM decoder) and checkpoint-format compatibility, default (GPT-2) family."""
from __future__ import annotations

import pytest
import torch

from specdec_af.models.chunk_index import D_CHUNK
from specdec_af.models.chunk_norm import ChunkNorm
from specdec_af.models.vae import TraceVAE
from specdec_af.training.checkpoint import FORMAT_VERSION, load_vae_checkpoint, save_vae_checkpoint

SMALL = dict(d_latent=16, hidden=32, n_res_blocks=2)


def test_legacy_architecture_unchanged():
    """n_res_blocks=0 keeps today's parameter names and count (GPT-2 checkpoints load as before)."""
    vae = TraceVAE(d_latent=128)
    keys = list(vae.state_dict())
    assert keys[0] == "encoder.tower.0.weight" and "decoder.block_embed.weight" in keys
    assert not any(".blocks." in k or ".inp." in k for k in keys)
    assert vae.param_counts()["total"] == sum(p.numel() for p in vae.parameters())
    assert vae.arch["n_res_blocks"] == 0 and vae.arch["hidden"] == 0


def test_v3_shapes_and_all_params_get_grad():
    vae = TraceVAE(**SMALL)
    ids = torch.tensor([0, 5, 11, 3])
    out = vae(torch.randn(4, D_CHUNK), ids)
    assert out["recon"].shape == (4, D_CHUNK) and out["mu"].shape == out["logvar"].shape == (4, 16)
    (out["recon"].pow(2).mean() + out["mu"].pow(2).mean() + out["logvar"].pow(2).mean()).backward()
    # FiLM weights start at zero, so only the film *bias/weights* gradient path matters: all must be reached.
    missing = [n for n, p in vae.named_parameters() if p.grad is None]
    assert not missing, missing


def test_v3_block_conditioning_at_input_and_each_block():
    vae = TraceVAE(**SMALL)
    z = torch.randn(1, 16).expand(2, 16)
    r = vae.decode(z, torch.tensor([1, 2]))
    assert not torch.allclose(r[0], r[1])
    # FiLM is identity at init (zero-init): the block index acts only through the input at step 0 ...
    for blk in vae.decoder.blocks:
        assert blk.film.weight.abs().sum() == 0 and blk.film.bias.abs().sum() == 0
    # ... and, once the FiLM weights are non-zero, through every residual block.
    base = vae.decode(z, torch.tensor([1, 1]))
    for blk in vae.decoder.blocks:
        torch.nn.init.normal_(blk.film.weight, std=0.5)
    after = vae.decode(z, torch.tensor([1, 1]))
    assert not torch.allclose(base, after)
    assert vae.encoder.blocks[0].film is None  # the encoder stays block-agnostic


def test_v3_generator_noise_is_rank_distinct_and_reproducible():
    vae = TraceVAE(**SMALL)
    x, ids = torch.randn(3, D_CHUNK), torch.tensor([0, 1, 2])
    outs = []
    for seed in (1, 1, 2):
        g = torch.Generator().manual_seed(seed)
        outs.append(vae(x, ids, generator=g)["z"])
    torch.testing.assert_close(outs[0], outs[1])
    assert not torch.allclose(outs[0], outs[2])


def test_param_and_flop_accounting():
    vae = TraceVAE(**SMALL)
    pc, fl = vae.param_counts(), vae.flops_per_item()
    assert pc["total"] == pc["encoder"] + pc["decoder"]
    lin = sum(m.weight.numel() for m in vae.modules() if isinstance(m, torch.nn.Linear))
    assert fl["fwd"] == 2 * lin and fl["fwd_bwd"] == 3 * fl["fwd"]


def _chunk_norm() -> ChunkNorm:
    return ChunkNorm(n_layers=12)


def test_checkpoint_roundtrip_records_arch(tmp_path):
    vae = TraceVAE(**SMALL)
    save_vae_checkpoint(tmp_path / "c.pt", vae=vae, chunk_norm=_chunk_norm(), mode="option_d", step=7)
    ld = load_vae_checkpoint(tmp_path / "c.pt")
    assert ld["vae"].arch == vae.arch and ld["vae"].d_latent == 16
    z, b = torch.randn(2, 16), torch.tensor([0, 4])
    torch.testing.assert_close(ld["vae"].decoder(z, b), vae.decoder(z, b))
    raw = torch.load(tmp_path / "c.pt", weights_only=True)
    assert raw["format_version"] == FORMAT_VERSION == 4 and raw["family"] == "gpt2"
    assert not list(tmp_path.glob("*.tmp"))


def test_old_v3_checkpoint_still_loads(tmp_path):
    """A format_version-3 file (no arch, no family) loads as the legacy tower."""
    vae = TraceVAE(d_latent=32)
    p = tmp_path / "old.pt"
    save_vae_checkpoint(p, vae=vae, chunk_norm=_chunk_norm(), mode="option_d", step=3)
    s = torch.load(p, weights_only=True)
    s["format_version"] = 3
    s.pop("family")
    s["vae"].pop("arch")
    torch.save(s, p)
    ld = load_vae_checkpoint(p)
    assert ld["vae"].arch["n_res_blocks"] == 0 and ld["step"] == 3
    z, b = torch.randn(2, 32), torch.tensor([1, 2])
    torch.testing.assert_close(ld["vae"].decoder(z, b), vae.decoder(z, b))


def test_checkpoint_of_other_family_is_refused(tmp_path):
    vae = TraceVAE(d_latent=16)
    p = tmp_path / "x.pt"
    save_vae_checkpoint(p, vae=vae, chunk_norm=_chunk_norm(), mode="option_d", step=1)
    s = torch.load(p, weights_only=True)
    s["family"] = "llama32_1b"
    torch.save(s, p)
    with pytest.raises(RuntimeError, match="llama32_1b"):
        load_vae_checkpoint(p)
