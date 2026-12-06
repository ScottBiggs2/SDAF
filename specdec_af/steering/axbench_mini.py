"""AxBench-mini: steering generations for a small Concept500 subset (T2 of ``steering_plan_1204.md``).

Protocol (AxBench, arXiv 2501.17148; deviations marked *):
  - Concepts: the first ``--concepts`` text-genre concepts of Concept500 ``2b/l20`` (descriptions + 72 positive
    (instruction, response) pairs each; the 216 shared negatives). *The texts were written for Gemma-2; only the text is
    used here, the activations are Llama-3.2-1B-Instruct's.
  - Instructions: 10 Alpaca-Eval instructions per concept (seeded draw), split 5 / 5: ``A`` selects the factor,
    ``B`` is held out.
  - Generation: Llama-3.2-1B-Instruct chat template (fixed date string), 128 new tokens, temperature 1.0. Steering
    acts on the generation positions (the last prompt token on); positions < 32 are never acted on (none occur:
    the chat header alone is 35 tokens).
  - ``prompt`` baseline: ``STEER_TEMPLATE`` prepended to the user message. *AxBench uses a gpt-4o-mini-written
    steering prompt per concept; ours is a fixed template.
  - DiffMean: response-token means, positives vs the shared negatives, residual after block L (one block) or the
    per-block MLP write (several blocks); unit direction x mean residual norm, so alpha is GLP's r.
    *AxBench scales factors by the max activation over its detection data.
  - The counterfactual window x' for the DiT methods inserts ``STEER_TEMPLATE`` (``instr``) or the first 32 tokens of
    a positive response (``exemplar``) at the start of the user message. x'(``instr``) is exactly the ``prompt``
    baseline's input, so ``contrast_instr`` is "what the prompt would do", written in activation space.

Writes ``<out>/generations.jsonl`` (one line per generated row) and ``<out>/manifold_c<id>.npz`` (per-item prior
loss, VAE round-trip error and rate; subsampled residuals for FD). The judge runs on the laptop
(:mod:`specdec_af.steering.judge`).

    SPECDEC_FAMILY=llama32_1b python -m specdec_af.steering.axbench_mini --data .../axbench_mini \\
        --ldm-checkpoint .../dit_L_plain/checkpoints/final.pt --out .../steer/axb --methods clean prompt diffmean@B7 \\
        rcontrast_instr@B7 contrast_instr@F --concept-range 0 5

Method names (``name@scope``; scope B<l> | S<a-b-c> | P<l> | F): ``clean``, ``prompt``, ``diffmean``,
``rcontrast_{instr,exemplar}`` / ``rtangent_*`` (residual injection at B<l>), ``contrast_*`` / ``tangent_*`` (one write
per block in scope), ``projc_{x,null}`` (consistent GLP projection), ``proj_{x,null}`` (12-04 single-slot projection,
kept for the record), ``path_*``, ``sub_*``.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from specdec_af.steering import sources as S
from specdec_af.steering.fit import class_means, diffmean_source, fit_diffmean
from specdec_af.steering.hooks import GenConfig, SteerHooks, generate, teacher_forced
from specdec_af.steering.manifold import ManifoldRecorder, prior_loss

DATE = "26 Jul 2024"
STEER_TEMPLATE = "In your response, make sure to incorporate {concept}.\n\n"
EXEMPLAR_TOKENS = 32
GRIDS = {   # default strength grids (pruned after the G2 smoke)
    "rel": [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8],   # DiffMean / projections: multiples of the residual norm
    #                                     (laptop smoke 12-04: 0.5 already garbles, 1.0 is word salad at B7)
    "raw": [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0],           # contextual DiT writes: multiples of the DiT's own delta
    "path": [0.25, 0.5, 0.75, 1.0, 1.5],                   # path parameter s
}


# ----------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------

class Chat:
    """Chat-template prompts as ``head + user + tail`` token pieces, so insertions land at a known index."""

    def __init__(self, tok) -> None:
        self.tok = tok
        s = tok.apply_chat_template([{"role": "user", "content": "XQXQ"}], add_generation_prompt=True,
                                    tokenize=False, date_string=DATE)
        head, tail = s.split("XQXQ")
        self.head = tok(head, add_special_tokens=False).input_ids
        self.tail = tok(tail, add_special_tokens=False).input_ids

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def prompt(self, instruction: str, prefix: list[int] = ()) -> torch.Tensor:
        return torch.tensor(self.head + list(prefix) + self.ids(instruction) + self.tail)

    def pair(self, instruction: str, response: str) -> tuple[torch.Tensor, int]:
        """(prompt + response ids, index of the first response token) for DiffMean fitting."""
        p = self.prompt(instruction)
        return torch.cat([p, torch.tensor(self.ids(response))]), p.shape[0]

    @property
    def at(self) -> int:
        return len(self.head)


# ----------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------

def parse_scope(tag: str, n_layers: int) -> list[int]:
    """``B7`` | ``S3-7-11`` | ``P7`` (blocks 0..7) | ``F`` (all)."""
    if tag == "F":
        return list(range(n_layers))
    if tag[0] == "B":
        return [int(tag[1:])]
    if tag[0] == "P":
        return list(range(int(tag[1:]) + 1))
    if tag[0] == "S":
        return sorted(int(x) for x in tag[1:].split("-"))
    raise ValueError(f"block scope {tag!r}")


def build(method: str, *, prior, fit: dict, cf: dict, n_layers: int, args) -> tuple[object | None, list[float]]:
    """``method@scope`` -> (source, alpha grid). ``clean`` / ``prompt`` have no source."""
    name, _, scope = method.partition("@")
    if name in ("clean", "prompt"):
        return None, [0.0]
    blocks = parse_scope(scope or "B7", n_layers)
    if name == "diffmean":
        return diffmean_source(fit, blocks), _grid(method, args.grid_rel, args)
    if name.startswith("projc_"):         # projc_x / projc_null: GLP analogue, consistent version (12-05)
        if len(blocks) != 1:
            raise ValueError("projc_* takes one block (B<l>)")
        L = blocks[0]
        v = fit["resid"][L] / fit["resid"][L].norm().clamp_min(1e-12) * fit["rnorm"][L]
        return S.ProjectConsequence(prior, v, L, t0=args.t0, cond=name[6:]), _grid(method, args.grid_rel, args)
    if name.startswith("proj_"):          # proj_x / proj_null, GLP analogue (one block)
        if len(blocks) != 1:
            raise ValueError("proj_* takes one block (B<l>)")
        L = blocks[0]
        v = fit["resid"][L] / fit["resid"][L].norm().clamp_min(1e-12) * fit["rnorm"][L]
        return S.ProjectInpaint(prior, v, L, t0=args.t0, cond=name[5:], ref=args.proj_ref), _grid(method, args.grid_rel, args)
    kind, _, form = name.partition("_")
    c = cf[form]
    if kind in ("contrast", "rcontrast"):
        inj = "resid" if kind == "rcontrast" else "blocks"
        return S.Contrast(prior, c, blocks, inject=inj), _grid(method, args.grid_raw, args)
    if kind in ("tangent", "rtangent"):
        inj = "resid" if kind == "rtangent" else "blocks"
        return S.Tangent(prior, c, blocks, t_s=args.t_s, inject=inj), _grid(method, args.grid_raw, args)
    if kind == "path":
        return S.PathSteer(prior, c, blocks, t_star=args.t0, denoise_cond=args.path_cond), _grid(method, args.grid_path, args)
    if kind == "sub":
        return S.Substitute(prior, c, blocks), [1.0]
    raise ValueError(f"unknown method {method!r}")


def _grid(method: str, default: list[float], args) -> list[float]:
    """``--grid method=v1,v2,...`` overrides the family default for that exact method string."""
    return args.grid_over.get(method, default)


def parse_grid_over(items: list[str] | None) -> dict[str, list[float]]:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise ValueError(f"--grid expects method=v1,v2,...; got {it!r}")
        out[k] = [float(x) for x in v.split(",")]
    return out


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------

class NormProbe:
    """Wraps a source and records, per row, the mean over acted-on positions of sum_l ||da_l + dm_l|| / rnorm_l
    (write size relative to a typical residual; ``sub`` sources are skipped)."""

    def __init__(self, src, rnorm: torch.Tensor) -> None:
        self.src, self.rnorm = src, rnorm
        self.needs_live, self.mode = src.needs_live, src.mode
        self.acc, self.n = None, 0
        if hasattr(src, "probe_writes"):
            self.probe_writes = src.probe_writes

    def writes(self, ctx):
        w = self.src.writes(ctx)
        if self.mode == "add":
            tot = 0
            for l, (da, dm) in w.items():
                v = dm if da is None else da + dm
                tot = tot + v.norm(dim=-1).mean(1).cpu() / float(self.rnorm[l])
            self.acc = tot if self.acc is None else self.acc + tot
            self.n += 1
        return w

    def per_row(self) -> list[float] | None:
        return None if self.acc is None else (self.acc / self.n).tolist()

@torch.no_grad()
def teacher_nll(model, hooks, prompt: torch.Tensor, gen: torch.Tensor, eos: tuple) -> list[float]:
    """Mean NLL of each row's generated tokens (up to and including the first EOS) under the clean model."""
    out = []
    for row in gen:
        stop = next((i for i, t in enumerate(row.tolist()) if t in eos), len(row) - 1)
        ids = torch.cat([prompt, row[:stop + 1]])[None]
        lg = teacher_forced(model, hooks, ids, torch.zeros(1), None, min_pos=10_000)["logits"][0]
        P = prompt.shape[0]
        lp = torch.log_softmax(lg[P - 1:-1].double(), -1)
        tgt = ids[0, P:].to(lp.device)
        out.append(float(-lp.gather(-1, tgt[:, None]).mean()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="output of scripts/steering/prep_axbench_mini.py")
    ap.add_argument("--ldm-checkpoint", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", default=["clean", "prompt", "diffmean@B7", "contrast_instr@B7"])
    ap.add_argument("--concept-range", nargs=2, type=int, default=[0, 20], help="[lo, hi) indices into concepts.json")
    ap.add_argument("--instructions", nargs="+", default=None, help="instruction indices (default: all 10)")
    ap.add_argument("--n-new", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dit-steps", type=int, default=20, help="g* SDE steps (12-05: 20 for every DiT-L run, as GLP)")
    ap.add_argument("--t0", type=float, default=0.5, help="SDEdit level for proj_* and path_*")
    ap.add_argument("--t-s", type=float, default=0.2, help="noise level of the tangent nudge")
    ap.add_argument("--path-cond", default="x", choices=["x", "cf", "null"])
    ap.add_argument("--proj-ref", default="live", choices=["live", "paired"])
    ap.add_argument("--grid-rel", nargs="+", type=float, default=GRIDS["rel"])
    ap.add_argument("--grid-raw", nargs="+", type=float, default=GRIDS["raw"])
    ap.add_argument("--grid-path", nargs="+", type=float, default=GRIDS["path"])
    ap.add_argument("--grid", nargs="+", default=None, dest="grid_list",
                    help="per-method grid overrides: method=v1,v2,... (exact method string, e.g. rcontrast_instr@B7=0,1,2)")
    ap.add_argument("--grid-file", type=Path, default=None, help="JSON {method: [alphas]} (sbatch-safe: no commas in env)")
    ap.add_argument("--fd-layers", nargs="+", type=int, default=[8, 15], help="residual after these blocks (FD)")
    ap.add_argument("--fd-stride", type=int, default=8, help="keep every k-th acted-on position for FD")
    ap.add_argument("--no-manifold", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    a.grid_over = parse_grid_over(a.grid_list)
    if a.grid_file is not None:      # JSON {method: [alphas]}; --grid entries win
        a.grid_over = {**{k: [float(x) for x in v] for k, v in json.loads(a.grid_file.read_text()).items()},
                       **a.grid_over}

    from transformers import AutoTokenizer

    from specdec_af.data.stream import load_frozen_llama
    from specdec_af.models.family import SPEC
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    name = a.model or SPEC.hf_name
    model = load_frozen_llama(name, device=dev, dtype=torch.float32)
    model.set_attn_implementation("eager")
    tok = AutoTokenizer.from_pretrained(name)
    chat = Chat(tok)
    hooks = SteerHooks(model)
    prior = None
    if a.ldm_checkpoint is not None:
        from specdec_af.steering.prior import DiTPrior
        prior = DiTPrior.load(a.ldm_checkpoint, device=dev, steps=a.dit_steps, seed=a.seed)
    needs_prior = [m for m in a.methods if m.partition("@")[0] not in ("clean", "prompt", "diffmean")]
    if needs_prior and prior is None:
        raise SystemExit(f"methods {needs_prior} need --ldm-checkpoint")

    data = json.loads((a.data / "concepts.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({**{k: (str(v) if isinstance(v, Path) else v)
                                                      for k, v in vars(a).items()},
                                                   "prior": getattr(prior, "meta", None),
                                                   "steer_template": STEER_TEMPLATE, "date": DATE}, indent=1))
    eos = (128001, 128008, 128009)
    neg_path = a.out / "neg_means.pt"
    if neg_path.exists():
        neg = torch.load(neg_path)
    else:
        neg = class_means(model, hooks, [chat.pair(r["input"], r["output"]) for r in data["negatives"]])
        torch.save(neg, neg_path)
    lo, hi = a.concept_range
    gen_f = (a.out / "generations.jsonl").open("a")
    for ci, concept in enumerate(data["concepts"][lo:hi], start=lo):
        t_c = time.time()
        desc = concept["description"]
        fit = fit_diffmean(model, hooks, [chat.pair(r["input"], r["output"]) for r in concept["positives"]], [],
                           neg_means=neg)
        steer_ids = chat.ids(STEER_TEMPLATE.format(concept=desc))
        ex_ids = chat.ids(concept["positives"][0]["output"])[:EXEMPLAR_TOKENS] + chat.ids("\n\n")
        cf = {"instr": S.Counterfactual(insert=tuple(steer_ids), at=chat.at),
              "exemplar": S.Counterfactual(insert=tuple(ex_ids), at=chat.at)}
        mani: dict[str, list] = {}
        idx = a.instructions or range(len(concept["instructions"]))
        for ii in map(int, idx):
            inst = concept["instructions"][ii]
            x = chat.prompt(inst["text"])
            for method in a.methods:
                src, grid = build(method, prior=prior, fit=fit, cf=cf, n_layers=hooks.L, args=a)
                if src is not None:
                    src = NormProbe(src, fit["rnorm"])
                prompt = chat.prompt(inst["text"], steer_ids) if method == "prompt" else x
                cfg = GenConfig(n_new=a.n_new, temperature=a.temperature, seed=a.seed * 1000 + ii, eos_ids=eos,
                                stop_at_eos=True)
                rec = None if (src is None and a.no_manifold) or prior is None else ManifoldRecorder(
                    prior, fd_layers=a.fd_layers)
                t0 = time.time()
                out = generate(model, hooks, prompt, torch.tensor(grid, dtype=torch.float32), src, cfg, recorder=rec)
                nll = teacher_nll(model, hooks, x, out["tokens"], eos)
                row_stats = [{} for _ in grid]
                if rec is not None and rec.rows:
                    res = rec.result()
                    full = torch.cat([prompt[None].expand(len(grid), -1), out["tokens"]], 1)
                    loss = prior_loss(prior, res["mu"], full, res["row"], res["pos"])
                    for b in range(len(grid)):
                        m = res["row"] == b
                        row_stats[b] = {"prior_loss": float(loss[m].mean()), "vae_rel": float(res["rel"][m].mean()),
                                        "rate": float(res["rate"][m].mean())}
                    keep = (res["pos"] - res["pos"].min()) % a.fd_stride == 0
                    key = method
                    mani.setdefault(f"{key}|row", []).append(res["row"].numpy())
                    mani.setdefault(f"{key}|instr", []).append(np.full(len(res["row"]), ii))
                    mani.setdefault(f"{key}|loss", []).append(loss.half().numpy())
                    mani.setdefault(f"{key}|rel", []).append(res["rel"].half().numpy())
                    mani.setdefault(f"{key}|rate", []).append(res["rate"].half().numpy())
                    for l, r in res["resid"].items():
                        mani.setdefault(f"{key}|resid{l}", []).append(r[keep].half().numpy())
                        mani.setdefault(f"{key}|resid{l}_row", []).append(res["row"][keep].numpy())
                dr = src.per_row() if src is not None else None
                if dr is not None:
                    for b in range(len(grid)):
                        row_stats[b]["delta_rel"] = dr[b]
                dg = src.src.diag_per_row() if src is not None and hasattr(src.src, "diag_per_row") else None
                if dg is not None:      # projection diagnostic: relative latent shift per block before denoising
                    for b in range(len(grid)):
                        row_stats[b]["dmu_rel"] = [round(float(x), 5) for x in dg[b]]
                for b, alpha in enumerate(grid):
                    toks = out["tokens"][b].tolist()
                    stop = next((i for i, t in enumerate(toks) if t in eos), len(toks))
                    gen_f.write(json.dumps({
                        "concept_idx": ci, "concept_id": concept["concept_id"], "concept": desc,
                        "instruction_idx": ii, "instruction": inst["text"], "split": inst["split"],
                        "method": method, "alpha": alpha, "text": tok.decode(toks[:stop], skip_special_tokens=True),
                        "n_tokens": stop, "finished": bool(out["finished"][b]), "nll_teacher": nll[b],
                        "prompt_len": int(prompt.shape[0]), "ids": toks[:stop + 1], **row_stats[b]}) + "\n")
                gen_f.flush()
                print(f"[axb] c{ci} i{ii} {method:24s} rows={len(grid)} {time.time() - t0:6.1f}s", flush=True)
        if mani:
            np.savez_compressed(a.out / f"manifold_c{ci}.npz", **{k: np.concatenate(v) for k, v in mani.items()})
        print(f"[axb] concept {ci} done in {time.time() - t_c:.0f}s", flush=True)
    gen_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
