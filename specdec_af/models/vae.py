"""Trace VAE: one per-block compressor shared across all blocks of the traced LM (12 GPT-2, 16 Llama).

Each item is one block's normalized chunk (``D_CHUNK``-d: 9,984 GPT-2, 31,744 Llama; schema in
:mod:`specdec_af.models.chunk_index`). The same weights see the same
structural object once per block per token position (the chunked, shared-autoencoder
template of weight-space generative models).

Conditioning:

  - **Encoder** ``E(chunk_norm) → (mu, logvar)`` is block-agnostic: it gets no
    block index, position or prompt.
  - **Decoder** ``D(z, block_id) → chunk`` is conditioned on the block index
    and nothing else: ``Decoder.block_embed`` (``nn.Embedding(n_blocks, 64)``) is
    concatenated to ``z`` at the decoder input. ``block_id`` comes from each
    batch (``batch["block_id"]``) through ``TraceVAE.forward`` / ``decode``.

All context conditioning (the prompt) belongs to the latent generator over
``Z_trace = n_blocks × d_latent`` per position, not to this model. (The block index
is also used, without learned parameters, by ``ChunkNorm``'s per-block
statistics.)

The decoder output space follows the normalization decision (rev-7 Gate 4):

  - ``decoder_output_space="raw"`` (option D, default): the decoder emits raw
    activations; the loss σ-weights per-element MSE via
    ``ChunkNorm.loss_weight_per_item``; the terminal slot feeds ``lm_head``
    directly.
  - ``decoder_output_space="normalized"`` (option 4): the loss applies
    ``ChunkNorm.invert_per_item`` before MSE, and the terminal readout inverts
    before ``lm_head``.

The architecture is identical for the two options; only the interpretation of
the output and the loss assembly differ.

VAE v3 (Llama port, config-driven; the default GPT-2 architecture is unchanged and its
checkpoints load as before):

  - ``n_res_blocks == 0`` (default): the 3-layer Linear+LayerNorm+GELU towers.
  - ``n_res_blocks == k > 0``: wide residual towers. Encoder: ``Linear(d_chunk, hidden)``, ``k``
    pre-norm residual MLP blocks (``LayerNorm → Linear → GELU → Linear``, ``hidden`` wide), then
    ``LayerNorm + GELU`` and the ``mu`` / ``logvar`` heads (``hidden → d_latent``). The decoder
    mirrors it: ``Linear(d_latent + d_block, hidden)`` (block embedding at the input) and ``k``
    residual blocks that each get a FiLM modulation (scale/shift from the block embedding,
    zero-initialised = identity) after their LayerNorm, then ``Linear(hidden, d_chunk)``.
    The first/last layers are d_chunk-wide, so they dominate the parameter count.
    ``TraceVAE.arch`` records the architecture; the checkpoint stores it (format_version 4).
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from specdec_af.models.chunk_index import D_CHUNK, N_LAYERS_DEFAULT


D_BLOCK_DEFAULT = 64    # block_embed width: the decoder's only condition
D_LATENT_DEFAULT = 128  # per block; Z_trace = n_blocks × d_latent per token


class ResBlock(nn.Module):
    """Pre-norm residual MLP block ``x + W2·GELU(W1·LN(x))``; optional FiLM from a condition.

    ``d_cond > 0``: after the LayerNorm the activation is modulated ``(1 + γ(c)) · h + β(c)`` with
    ``γ, β = Linear(c)`` zero-initialised, so each block starts as the unmodulated one. ``W2`` is
    scaled by ``1/sqrt(2 k)`` at init (k = blocks in the tower) so the residual stream's variance
    does not grow with depth.
    """

    def __init__(self, d: int, d_cond: int = 0, n_blocks_in_tower: int = 1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.act = nn.GELU()
        with torch.no_grad():
            self.fc2.weight.mul_(1.0 / (2.0 * max(1, n_blocks_in_tower)) ** 0.5)
        self.film = None
        if d_cond > 0:
            self.film = nn.Linear(d_cond, 2 * d)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x: Tensor, cond: Tensor | None = None) -> Tensor:
        h = self.norm(x)
        if self.film is not None:
            gamma, beta = self.film(cond).chunk(2, dim=-1)
            h = h * (1.0 + gamma) + beta
        return x + self.fc2(self.act(self.fc1(h)))


class Encoder(nn.Module):
    """``chunk_norm`` → ``(mu, logvar)``. Block-agnostic and unconditioned.

    ``n_res_blocks == 0``: 3 × (Linear + LayerNorm + GELU) tower d_chunk → 2048 → 1024 → 512,
    then ``mu`` and ``logvar`` heads to ``d_latent``. ``n_res_blocks > 0``: the v3 residual
    tower (module docstring).
    """

    def __init__(
        self,
        d_chunk: int = D_CHUNK,
        d_latent: int = D_LATENT_DEFAULT,
        hidden: int = 4096,
        n_res_blocks: int = 0,
    ) -> None:
        super().__init__()
        d_in = d_chunk
        if n_res_blocks > 0:
            self.inp = nn.Linear(d_in, hidden)
            self.blocks = nn.ModuleList([ResBlock(hidden, 0, n_res_blocks) for _ in range(n_res_blocks)])
            self.tower = nn.Sequential(nn.LayerNorm(hidden), nn.GELU())
            self.mu = nn.Linear(hidden, d_latent)
            self.logvar = nn.Linear(hidden, d_latent)
            return
        self.inp = None
        self.tower = nn.Sequential(
            nn.Linear(d_in, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 1024), nn.LayerNorm(1024), nn.GELU(),
            nn.Linear(1024, 512), nn.LayerNorm(512), nn.GELU(),
        )
        self.mu = nn.Linear(512, d_latent)
        self.logvar = nn.Linear(512, d_latent)

    def forward(self, chunk_norm: Tensor) -> tuple[Tensor, Tensor]:
        if self.inp is not None:
            h = self.inp(chunk_norm)
            for blk in self.blocks:
                h = blk(h)
            h = self.tower(h)
        else:
            h = self.tower(chunk_norm)
        return self.mu(h), self.logvar(h)


class Decoder(nn.Module):
    """``concat(z, block_embed(block_id))`` → ``recon``: the block-index conditioning.

    ``n_res_blocks == 0``: 3 × (Linear + LayerNorm + GELU) tower (d_latent + d_block = 192)
    → 512 → 1024 → 2048, then linear to ``d_chunk``. No final nonlinearity.
    ``n_res_blocks > 0``: the v3 residual tower with FiLM(block embedding) in every block.
    """

    def __init__(
        self,
        d_chunk: int = D_CHUNK,
        d_latent: int = D_LATENT_DEFAULT,
        d_block: int = D_BLOCK_DEFAULT,
        n_blocks: int = N_LAYERS_DEFAULT,
        hidden: int = 4096,
        n_res_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.block_embed = nn.Embedding(n_blocks, d_block)
        d_in = d_latent + d_block
        if n_res_blocks > 0:
            self.inp = nn.Linear(d_in, hidden)
            self.blocks = nn.ModuleList([ResBlock(hidden, d_block, n_res_blocks) for _ in range(n_res_blocks)])
            self.tower = nn.Sequential(nn.LayerNorm(hidden), nn.GELU())
            self.out = nn.Linear(hidden, d_chunk)
            return
        self.inp = None
        self.tower = nn.Sequential(
            nn.Linear(d_in, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 1024), nn.LayerNorm(1024), nn.GELU(),
            nn.Linear(1024, 2048), nn.LayerNorm(2048), nn.GELU(),
        )
        self.out = nn.Linear(2048, d_chunk)

    def forward(self, z: Tensor, block_id: Tensor) -> Tensor:
        be = self.block_embed(block_id)
        x = torch.cat([z, be], dim=-1)
        if self.inp is not None:
            h = self.inp(x)
            for blk in self.blocks:
                h = blk(h, be)
            return self.out(self.tower(h))
        return self.out(self.tower(x))


class TraceVAE(nn.Module):
    """Encoder + Decoder bundled; tracks decoder_output_space for dispatch."""

    def __init__(
        self,
        decoder_output_space: Literal["normalized", "raw"] = "raw",
        d_chunk: int = D_CHUNK,
        d_latent: int = D_LATENT_DEFAULT,
        d_block: int = D_BLOCK_DEFAULT,
        n_blocks: int = N_LAYERS_DEFAULT,
        hidden: int = 4096,
        n_res_blocks: int = 0,
    ) -> None:
        super().__init__()
        if decoder_output_space not in ("normalized", "raw"):
            raise ValueError(f"unknown decoder_output_space: {decoder_output_space!r}")
        if n_res_blocks < 0:
            raise ValueError(f"n_res_blocks must be >= 0, got {n_res_blocks}")
        self.decoder_output_space = decoder_output_space
        self.d_latent = d_latent
        # Stored in checkpoints so load_vae_checkpoint rebuilds the same network. ``hidden`` is unused
        # by the legacy towers and recorded as 0 there.
        self.arch = {"d_chunk": int(d_chunk), "d_block": int(d_block), "n_blocks": int(n_blocks),
                     "hidden": int(hidden) if n_res_blocks > 0 else 0, "n_res_blocks": int(n_res_blocks)}
        self.encoder = Encoder(d_chunk, d_latent, hidden, n_res_blocks)
        self.decoder = Decoder(d_chunk, d_latent, d_block, n_blocks, hidden, n_res_blocks)

    def encode(self, chunk_norm: Tensor) -> tuple[Tensor, Tensor]:
        return self.encoder(chunk_norm)

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor, generator: torch.Generator | None = None) -> Tensor:
        std = (0.5 * logvar).exp()
        if generator is None:
            return mu + std * torch.randn_like(std)
        # DDP trainer: a per-rank generator keeps the noise rank-distinct and resume-exact.
        return mu + std * torch.randn(std.shape, device=std.device, dtype=std.dtype, generator=generator)

    def decode(self, z: Tensor, block_id: Tensor) -> Tensor:
        return self.decoder(z, block_id)

    def forward(self, chunk_norm: Tensor, block_id: Tensor,
                generator: torch.Generator | None = None) -> dict[str, Tensor]:
        mu, logvar = self.encode(chunk_norm)
        z = self.reparameterize(mu, logvar, generator)
        recon = self.decode(z, block_id)
        return {"recon": recon, "mu": mu, "logvar": logvar, "z": z}

    @torch.no_grad()
    def sample(self, block_id: Tensor) -> Tensor:
        """Prior sample path: ``z ~ N(0, I)`` then decode."""
        z = torch.randn(block_id.shape[0], self.d_latent, device=block_id.device)
        return self.decode(z, block_id)

    def init_decoder_out_for_raw_space(self, std_buf: Tensor) -> None:
        """Output-scale init for option D (raw-space decoder output).

        Default ``kaiming_uniform_`` produces unit-ish outputs at step 0, but
        option-D targets are O(σ_pop) per element (≈10 at deep blocks). Scale
        each output row of the final ``Linear`` by the average per-element σ_pop
        (averaged across blocks since the decoder is shared). At init the output
        std then matches the target raw scale element-wise, eliminating ~100
        warmup steps of large-gradient burn-in on the final layer.

        Args:
            std_buf: ``[n_layers, d_chunk]`` ``std`` buffer from a fitted ChunkNorm.
        """
        target_scale = std_buf.mean(dim=0)  # [d_chunk]
        with torch.no_grad():
            self.decoder.out.weight.mul_(target_scale.unsqueeze(-1))
            self.decoder.out.bias.mul_(target_scale)

    # ------------------------------------------------------------------
    # Size accounting (planning numbers; no autograd involved)
    # ------------------------------------------------------------------

    def param_counts(self) -> dict[str, int]:
        enc = sum(p.numel() for p in self.encoder.parameters())
        dec = sum(p.numel() for p in self.decoder.parameters())
        return {"encoder": enc, "decoder": dec, "total": enc + dec}

    def flops_per_item(self) -> dict[str, float]:
        """Matmul FLOPs per item: forward = 2 × (Linear weight elements); fwd+bwd = 3 × forward.
        Embeddings, LayerNorm, GELU and the FiLM broadcast are < 0.1 % and ignored."""
        fwd = 2.0 * sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Linear))
        return {"fwd": fwd, "fwd_bwd": 3.0 * fwd}
