"""Free-running decoding alignment under a substitution (the generative counterpart of the teacher-forced metrics).

For prompts of ``prompt_len`` tokens (the first window positions of a fidelity set), greedy-decode ``n_new`` tokens
with the clean teacher and with each treatment (any ``@all`` forward condition of
:mod:`specdec_af.analysis.fidelity`, or a ``T`` readout). At every step the treated model sees its OWN prefix; the
substitution covers every eligible position (>= ``sub_min``), the prompt included. DiT sources sample each new
position from the current prefix (generated tokens included) and reuse the cached samples of earlier positions.

Per prompt and treatment:
  - ``match``:      fraction of the ``n_new`` steps where the treated token equals the teacher's token at that step
  - ``first_div``:  index of the first step where they differ (``n_new`` if never)
  - ``nll_teacher``: the teacher's mean NLL of the treated continuation (how plausible the teacher finds it), next to
                    the teacher's NLL of its own greedy continuation
  - along the treated trajectory, per step: KL(P_teacher(prefix) || Q_treated(prefix)) and top-1 agreement
    (both models read the same, treated, prefix: the free-running analogue of the teacher-forced KL / top-1)

    SPECDEC_FAMILY=llama32_1b python -m specdec_af.analysis.decode_align --sets-dir ... --set wikitext \\
      --ldm-checkpoint ... --out .../decode_align --conditions vae.B7 vae.F vae_tf.F dit.F dit.T
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from specdec_af.analysis import fidelity as fid
from specdec_af.analysis.stats import cluster_bootstrap
from specdec_af.analysis.substitution import _inner
from specdec_af.utils.precision import readout


@torch.no_grad()
def greedy(engine: fid.Engine, prompts: torch.Tensor, n_new: int, cond: fid.Cond, *, sub_min: int, key: int) -> dict:
    """Greedy continuation of ``prompts [B, P]`` under ``cond`` (``clean`` = the teacher)."""
    dev = engine.dev
    cur = prompts.to(dev)
    B = cur.shape[0]
    cache: dict = {}
    kl, agree = [], []
    for step in range(n_new):
        t = cur.shape[1]
        if cond.scope == "clean":       # the teacher: a plain forward, no bank
            h = _inner(engine.model)(input_ids=cur, use_cache=False).last_hidden_state[:, -1]
            nxt = readout(engine.model.lm_head, h).argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt], 1)
            kl.append(torch.zeros(B))
            agree.append(torch.ones(B))
            continue
        bank = engine.prepare(cur, torch.full((B,), t, device=dev), torch.arange(B), sub_min=sub_min, conds=[cond],
                              batch_key=key * 10_000 + step, z_cache=cache, minimal=True)
        cache = bank["z_dense"]
        p_logits = bank["last_logits"]
        q_logits = p_logits if cond.scope == "clean" else engine.run(bank, cond)["last_logits"]
        lp, lq = F.log_softmax(p_logits.double(), -1), F.log_softmax(q_logits.double(), -1)
        kl.append((lp.exp() * (lp - lq)).sum(-1).float().cpu())
        agree.append((lp.argmax(-1) == lq.argmax(-1)).float().cpu())
        cur = torch.cat([cur, lq.argmax(-1, keepdim=True)], 1)
        del bank
    return {"tokens": cur[:, prompts.shape[1]:].cpu(), "kl": torch.stack(kl, 1), "agree": torch.stack(agree, 1)}


@torch.no_grad()
def teacher_nll(model, prompts: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
    """Mean NLL per row of ``cont`` given ``prompts`` under the clean teacher."""
    dev = next(model.parameters()).device
    ids = torch.cat([prompts, cont], 1).to(dev)
    h = _inner(model)(input_ids=ids, use_cache=False).last_hidden_state
    P = prompts.shape[1]
    logits = readout(model.lm_head, h[:, P - 1:-1])
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).double(), ids[:, P:].reshape(-1), reduction="none")
    return nll.view(ids.shape[0], -1).mean(1).float().cpu()


def run(engine: fid.Engine, prompts: torch.Tensor, conds: list[fid.Cond], *, n_new: int, sub_min: int,
        batch_size: int, log=print) -> dict:
    t0 = time.time()
    out: dict = {}
    teacher = {"tokens": [], "kl": [], "agree": []}
    for bi, s in enumerate(range(0, prompts.shape[0], batch_size)):
        g = greedy(engine, prompts[s:s + batch_size], n_new, fid.parse_cond("clean", engine.L), sub_min=sub_min, key=bi)
        for k in teacher:
            teacher[k].append(g[k])
    t_tok = torch.cat(teacher["tokens"])
    t_nll = teacher_nll_batched(engine.model, prompts, t_tok, batch_size)
    out["teacher"] = {"nll_teacher": float(t_nll.mean())}
    log(f"  teacher done {time.time() - t0:.0f}s", flush=True)
    per_prompt: dict = {"teacher/tokens": t_tok.numpy(), "teacher/nll": t_nll.numpy()}
    for c in conds:
        acc = {"tokens": [], "kl": [], "agree": []}
        for bi, s in enumerate(range(0, prompts.shape[0], batch_size)):
            g = greedy(engine, prompts[s:s + batch_size], n_new, c, sub_min=sub_min, key=bi)
            for k in acc:
                acc[k].append(g[k])
        tok = torch.cat(acc["tokens"])
        kl, agree = torch.cat(acc["kl"]), torch.cat(acc["agree"])
        same = (tok == t_tok)
        first = torch.where(same.all(1), torch.full((tok.shape[0],), n_new),
                            (~same).float().argmax(1))
        nll = teacher_nll_batched(engine.model, prompts, tok, batch_size)
        ones = torch.ones(tok.shape[0])
        out[c.name] = {"match": cluster_bootstrap(same.float().mean(1), ones),
                       "first_div": cluster_bootstrap(first.float(), ones),
                       "first_div_median": float(first.float().median()),
                       "nll_teacher": cluster_bootstrap(nll, ones),
                       "dnll_teacher": cluster_bootstrap(nll - t_nll, ones),
                       "traj_kl": cluster_bootstrap(kl.mean(1), ones),
                       "traj_top1": cluster_bootstrap(agree.mean(1), ones),
                       "traj_kl_by_step": kl.mean(0).tolist(), "traj_top1_by_step": agree.mean(0).tolist()}
        per_prompt[f"{c.name}/tokens"] = tok.numpy()
        per_prompt[f"{c.name}/kl"] = kl.numpy()
        log(f"  {c.name}: match {out[c.name]['match']['est']:.3f}, first div median "
            f"{out[c.name]['first_div_median']:.0f}  [{time.time() - t0:.0f}s]", flush=True)
    out["_per_prompt"] = per_prompt
    return out


def teacher_nll_batched(model, prompts, cont, batch_size):
    return torch.cat([teacher_nll(model, prompts[s:s + batch_size], cont[s:s + batch_size])
                      for s in range(0, prompts.shape[0], batch_size)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets-dir", type=Path, required=True)
    ap.add_argument("--set", default="wikitext")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", default=["vae.B7", "vae.F", "vae_tf.F", "dit.B7", "dit.F", "dit.T",
                                                         "sae.B7:mlp"])
    ap.add_argument("--n-prompts", type=int, default=256)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--n-new", type=int, default=64)
    ap.add_argument("--sub-min", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--calib", type=Path, default=None, help="calib.pt of a fidelity run (needed for meanabl / noise)")
    # engine arguments (same as fidelity)
    ap.add_argument("--vae-checkpoint", default=None)
    ap.add_argument("--ldm-checkpoint", default=None)
    ap.add_argument("--sae-dir", default=None)
    ap.add_argument("--sae-dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dit-steps", type=int, default=50)
    ap.add_argument("--dit-cfg-w", type=float, default=1.0)
    ap.add_argument("--dit-weights", choices=["ema", "raw"], default="ema")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro", type=int, default=512)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    for k, v in {"teacher_bf16": False, "probe_per_seq": 0, "single_per_seq": 0, "fd_per_seq": 1, "no_attn": True,
                 "no_drift": True}.items():
        setattr(a, k, v)
    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    eng, meta = fid.build_engine(a, device)
    eng.cfg.consistency = False
    if a.calib is not None:
        eng.calib = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in torch.load(a.calib).items()}
    sd = fid.load_set(a.sets_dir / a.set)
    ok = sd["lengths"] >= a.prompt_len
    prompts = sd["tokens"][ok][:a.n_prompts, :a.prompt_len]
    conds = [fid.parse_cond(n, eng.L) for n in a.conditions]
    for c in conds:
        if c.single or c.scope not in ("B", "P", "T"):
            raise ValueError(f"{c.name}: decoding alignment takes @all B / P / T conditions")
    res = run(eng, prompts, conds, n_new=a.n_new, sub_min=a.sub_min, batch_size=a.batch_size)
    a.out.mkdir(parents=True, exist_ok=True)
    pp = res.pop("_per_prompt")
    np.savez_compressed(a.out / "per_prompt.npz", **pp)
    res["meta"] = meta | {"set": a.set, "n_prompts": int(prompts.shape[0]), "prompt_len": a.prompt_len,
                          "n_new": a.n_new, "sub_min": a.sub_min}
    (a.out / "decode_align.json").write_text(json.dumps(res, indent=1, default=float))
    lines = ["| condition | match [CI] | first div (median) | teacher NLL of continuation | Δ vs teacher's own | "
             "trajectory KL | trajectory top-1 |", "|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['est']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
    for c in conds:
        r = res[c.name]
        lines.append(f"| `{c.name}` | {f(r['match'])} | {r['first_div_median']:.0f} | {f(r['nll_teacher'])} | "
                     f"{f(r['dnll_teacher'])} | {f(r['traj_kl'])} | {f(r['traj_top1'])} |")
    md = (f"# Decoding alignment: `{a.set}`, {prompts.shape[0]} prompts x {a.prompt_len} tokens, {a.n_new} greedy steps\n\n"
          f"Teacher NLL of its own greedy continuation: {res['teacher']['nll_teacher']:.4f}\n\n" + "\n".join(lines) + "\n")
    (a.out / "summary.md").write_text(md)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
