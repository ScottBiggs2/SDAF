"""External SAE baseline: EleutherAI ``sae-Llama-3.2-1B-131k`` (TopK SAEs on each layer's MLP output).

Repo layout (``sparsify`` format; root ``config.json`` read 2026-12-02): hookpoints ``layers.0.mlp`` ..
``layers.15.mlp``, ``num_latents`` 131,072 (32x), ``k`` 32, trained on ``meta-llama/Llama-3.2-1B`` (BASE, not
Instruct), RPJ-v2 sample, ctx 2048. The hooked tensor is the output of ``layers[N].mlp``, i.e. ``down_proj``'s
output = our ``mlp_proj_out`` slot, so the like-for-like comparison is the ``mlp`` slot group of
:mod:`specdec_af.analysis.fidelity` (replace m_b only, a_b live).

Forward (as in ``sparsify.SparseCoder``)::

    pre   = relu(W_enc (x - b_dec) + b_enc)
    acts, idx = topk(pre, k)
    x_hat = sum_i acts_i W_dec[idx_i] + b_dec

Each hookpoint folder holds ``sae.safetensors`` (``encoder.weight [n, d]``, ``encoder.bias [n]``, ``W_dec [n, d]``,
``b_dec [d]``) and usually a ``cfg.json``; the root ``config.json`` supplies ``k`` when ``cfg.json`` is absent.
Download (login node; ~2.1 GB per layer in fp32)::

    huggingface-cli download EleutherAI/sae-Llama-3.2-1B-131k --local-dir $SAE_DIR
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

REPO = "EleutherAI/sae-Llama-3.2-1B-131k"


class TopKSAE(torch.nn.Module):
    def __init__(self, W_enc: Tensor, b_enc: Tensor, W_dec: Tensor, b_dec: Tensor, k: int) -> None:
        super().__init__()
        self.register_buffer("W_enc", W_enc)   # [n, d]
        self.register_buffer("b_enc", b_enc)   # [n]
        self.register_buffer("W_dec", W_dec)   # [n, d]
        self.register_buffer("b_dec", b_dec)   # [d]
        self.k = int(k)

    @property
    def d_in(self) -> int:
        return self.W_dec.shape[1]

    @torch.no_grad()
    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        pre = F.relu(F.linear(x.to(self.W_enc.dtype) - self.b_dec.to(self.W_enc.dtype), self.W_enc,
                              self.b_enc))
        acts, idx = pre.topk(self.k, dim=-1, sorted=False)
        return acts, idx

    @torch.no_grad()
    def decode(self, acts: Tensor, idx: Tensor) -> Tensor:
        # gather the k active decoder rows: [N, k, d]; fp32 accumulation
        rows = self.W_dec[idx].float()
        return (acts.float().unsqueeze(-1) * rows).sum(-2) + self.b_dec.float()

    @torch.no_grad()
    def forward(self, x: Tensor, *, micro: int = 4096) -> Tensor:
        """``x [..., d]`` → reconstruction ``[..., d]`` in fp32 (micro-batched over rows)."""
        shp = x.shape
        flat = x.reshape(-1, shp[-1])
        out = [self.decode(*self.encode(flat[s:s + micro])) for s in range(0, flat.shape[0], micro)]
        return torch.cat(out).reshape(shp) if out else flat.float().reshape(shp)


def _pick(sd: dict, *names: str) -> Tensor:
    for n in names:
        if n in sd:
            return sd[n]
    raise KeyError(f"none of {names} in SAE state dict (keys: {sorted(sd)[:8]}...)")


def load_sae(root: Path | str, layer: int, *, device="cpu", dtype: torch.dtype = torch.float32) -> TopKSAE:
    """One hookpoint (``layers.{layer}.mlp``) of a sparsify-format SAE directory."""
    from safetensors.torch import load_file
    root = Path(root)
    hp = root / f"layers.{layer}.mlp"
    files = sorted(hp.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors under {hp} (download {REPO} to {root})")
    sd = load_file(str(files[0]), device=str(device))   # straight to the device: no 34 GB host staging
    k = None
    for cfg_path in (hp / "cfg.json", root / "config.json"):
        if cfg_path.exists():
            c = json.loads(cfg_path.read_text())
            k = c.get("k") or (c.get("sae") or {}).get("k")
            if k:
                break
    if not k:
        raise ValueError(f"k not found in {hp}/cfg.json or {root}/config.json")
    W_enc = _pick(sd, "encoder.weight", "W_enc")
    W_dec = _pick(sd, "W_dec", "decoder.weight")
    if W_dec.shape != W_enc.shape:  # some exports store W_dec as [d, n]
        W_dec = W_dec.T.contiguous()
    sae = TopKSAE(W_enc.to(dtype), _pick(sd, "encoder.bias", "b_enc").to(dtype), W_dec.to(dtype),
                  _pick(sd, "b_dec").to(dtype), int(k))
    if "W_skip" in sd:
        raise ValueError(f"{hp} has a skip connection (transcoder); this loader handles plain SAEs only")
    return sae.to(device).eval()


def load_all(root: Path | str, n_layers: int, *, device="cpu", dtype: torch.dtype = torch.float32) -> list[TopKSAE]:
    return [load_sae(root, l, device=device, dtype=dtype) for l in range(n_layers)]
