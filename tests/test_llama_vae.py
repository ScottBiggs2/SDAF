"""Llama-family checks of the VAE package (losses, ChunkNorm, VAE v3, checkpoint).

The family is fixed at import time (``SPECDEC_FAMILY``), so the Llama assertions run in a subprocess;
everything else in the suite stays on the default GPT-2 family.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_SCRIPT = textwrap.dedent('''
    import sys, tempfile
    from pathlib import Path
    import torch
    import torch.nn as nn

    from specdec_af.models.chunk_index import D_CHUNK, N_LAYERS_DEFAULT, SLOT_NAMES, SLOT_OFFSETS, TERMINAL_BLOCK
    from specdec_af.models.chunk_norm import ChunkNorm, build_mask
    from specdec_af.models.vae import TraceVAE
    from specdec_af.training import losses as L
    from specdec_af.training.checkpoint import load_vae_checkpoint, save_vae_checkpoint

    assert (D_CHUNK, N_LAYERS_DEFAULT, TERMINAL_BLOCK) == (31744, 16, 15)
    assert "qkv_out" in SLOT_NAMES and "c_attn_out" not in SLOT_NAMES

    # --- loss weights: family slot names, default n_layers from the family
    grid, summ = L.resolve_loss_weights({"block": {0: 4.0, 15: 4.0}, "slot": {"qkv_out": 0.5}, "terminal_logit_kl": 0.1})
    assert grid.shape == (16, D_CHUNK) and set(summ["slot"]) == set(SLOT_NAMES)
    m = build_mask(16)
    assert m.sum().item() == 16 * D_CHUNK - 2 * 15 * 2048
    assert abs(float(grid.sum() / m.sum()) - 1.0) < 1e-5
    try:
        L.resolve_loss_weights({"slot": {"c_attn_out": 0.5}})
        raise SystemExit("c_attn_out must be rejected for llama")
    except ValueError:
        pass

    # --- ChunkNorm fit at 31,744 wide, 16 blocks; robust floor is optional and only raises std
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 16, D_CHUNK, generator=g) * 3.0
    bi, bo = SLOT_OFFSETS["boundary_in"], SLOT_OFFSETS["boundary_out"]
    x[:, 1:, bi[0]:bi[1]] = 0.0
    x[:, :15, bo[0]:bo[1]] = 0.0
    DIM = SLOT_OFFSETS["ln_2_out"][0] + 5; x[:, 3, DIM] = 1.0  # a near-constant active dim
    a = ChunkNorm(16); a.fit([x[:3], x[3:]])
    assert torch.isfinite(a.std).all() and (a.std >= a.eps).all()
    b = ChunkNorm(16); b.fit([x], std_floor_rel=0.5)
    assert (b.std >= a.std - 1e-6).all() and b.std[3, DIM] > a.std[3, DIM] * 10
    assert abs(float(b.std[1, bi[0]]) - a.eps) < 1e-9  # pads keep the eps clamp, no median floor

    # --- per-block diagnostics + per-slot recon over 16 blocks
    cn = a
    B = 64
    ids = torch.arange(B) % 16
    raw = x[torch.randint(0, 6, (B,)), ids]
    rec = raw + 0.1 * torch.randn(B, D_CHUNK)
    mu, lv = torch.randn(B, 8), torch.zeros(B, 8)
    d = L.per_block_diagnostics(rec, raw, ids, cn, mu, lv, mode="option_d")
    assert d["recon"].shape == (16,) and torch.isfinite(d["recon"]).all()
    ps = L.per_slot_recon(rec, raw, ids, cn, mode="option_d")
    assert set(ps) == set(SLOT_NAMES)

    # --- terminal logit KL on the 128,256-vocab head: chunked == unchunked, grads match
    head = nn.Linear(2048, 128256, bias=False)
    for p in head.parameters(): p.requires_grad_(False)
    idt = torch.full((40,), 15, dtype=torch.long)
    raw_t = torch.randn(40, D_CHUNK, generator=g) * 0.05
    rec_t = (raw_t + 0.02 * torch.randn(40, D_CHUNK, generator=g)).requires_grad_(True)
    k_chunk = L.terminal_logit_kl(rec_t, raw_t, idt, cn, head, mode="option_d", vocab_chunk_items=16)
    (gc,) = torch.autograd.grad(k_chunk, rec_t)
    k_full = L.terminal_logit_kl(rec_t, raw_t, idt, cn, head, mode="option_d", vocab_chunk_items=1000)
    (gf,) = torch.autograd.grad(k_full, rec_t)
    assert float(k_full) > 0 and abs(float(k_chunk) - float(k_full)) < 1e-4 * max(1.0, float(k_full))
    torch.testing.assert_close(gc, gf, atol=1e-6, rtol=1e-3)
    assert float(L.terminal_logit_kl(rec_t, raw_t, torch.zeros(40, dtype=torch.long), cn, head, mode="option_d")) == 0.0

    # --- VAE v3 at the Llama chunk width (tiny hidden), 16-block decoder, checkpoint round trip
    vae = TraceVAE(d_latent=32, hidden=48, n_res_blocks=2, n_blocks=16)
    out = vae(torch.randn(5, D_CHUNK), torch.tensor([0, 3, 7, 15, 15]))
    assert out["recon"].shape == (5, D_CHUNK) and out["mu"].shape == (5, 32)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "v.pt"
        save_vae_checkpoint(path, vae=vae, chunk_norm=cn, mode="option_d", step=3)
        ld = load_vae_checkpoint(path)
        assert ld["vae"].arch == vae.arch and ld["vae"].arch["n_res_blocks"] == 2 and ld["vae"].arch["n_blocks"] == 16
        torch.testing.assert_close(ld["vae"].decoder(torch.zeros(2, 32), torch.tensor([1, 2])),
                                   vae.decoder(torch.zeros(2, 32), torch.tensor([1, 2])))
    print("LLAMA_OK")
''')


def test_llama_family_vae_package():
    env = {**os.environ, "SPECDEC_FAMILY": "llama32_1b", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0 and "LLAMA_OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
