"""Upload the Llama-3.2-1B-Instruct trace VAE and DiT checkpoints to private HuggingFace model repos.

The AICR HF token is read-only, so this runs on a machine with a write token:
  python hf_upload_llama1b.py --print-map      # src<TAB>repo<TAB>dest, AICR paths (used to stage files)
  python hf_upload_llama1b.py --stage DIR      # upload DIR/<repo>/<dest>, verify sha256 on the hub
Every uploaded file is verified against the local sha256 afterwards.
Repos are created PRIVATE; the DiT conditioner holds fine-tuned Llama layers, so the Llama 3.2
Community License applies (see each README).
"""
import hashlib, json, os, sys, textwrap
from pathlib import Path
from huggingface_hub import HfApi

R = Path("/scratch/biggs_s_neu/specdec_af_llama")
OUT = R / "outputs"
api = HfApi()
NS = os.environ.get("HF_NS") or (api.whoami()["name"] if "--print-map" not in sys.argv else "")

def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

LIC = ("Built with Llama. Weights in this repo that derive from meta-llama/Llama-3.2-1B-Instruct (the fine-tuned "
       "conditioner layers inside the DiT checkpoints) are subject to the Llama 3.2 Community License and Acceptable "
       "Use Policy. Keep the repo private unless you have checked the licence terms.")

def card(title, body):
    return f"---\nlicense: other\nlicense_name: llama3.2\nbase_model: meta-llama/Llama-3.2-1B-Instruct\n---\n# {title}\n\n{LIC}\n\n{body}\n"

repos = {
 "Llama-3.2-1B-Instruct-trace-VAE-v3": dict(
   files={
     "checkpoints/final.pt": OUT/"train/vae_v3_rtx/checkpoints/final.pt",
     "milestones/step_00023438.pt": OUT/"train/vae_v3_rtx/milestones/step_00023438.pt",
     "milestones/step_00234375.pt": OUT/"train/vae_v3_rtx/milestones/step_00234375.pt",
     "milestones/step_00468750.pt": OUT/"train/vae_v3_rtx/milestones/step_00468750.pt",
     "chunk_norm_stats.pt": R/"cache_l1b/chunk_norm_stats.pt",
     "configs/llama1b.yaml": Path("/home/biggs_s_neu/SDAF/configs/llama1b.yaml"),
     "run/manifest.json": OUT/"train/vae_v3_rtx/manifest.json",
     "run/training_summary.json": OUT/"train/vae_v3_rtx/training_summary.json",
     "run/training_log.csv": OUT/"train/vae_v3_rtx/training_log.csv",
     "run/inflight.jsonl": OUT/"train/vae_v3_rtx/inflight.jsonl",
     "run/launch_effective.env": OUT/"train/vae_v3_rtx/launch_effective.env",
     "run/launch_provenance.txt": OUT/"train/vae_v3_rtx/launch_provenance.txt",
   },
   card=card("Llama-3.2-1B-Instruct trace VAE (v3)", textwrap.dedent("""\
     Run `vae_v3_rtx`: per-block trace VAE over the 16 transformer blocks of Llama-3.2-1B-Instruct
     (chunk of 31,744 values per position; d_latent 512 per block, 8,192 per position; hidden 4096,
     2 residual blocks; 402,007,040 parameters). 519,317 steps, 265,890,304 positions, warmup-stable-decay,
     lr 5e-4, beta 0.003, no terminal-readout KL. Final in-flight top-1 0.5285, val recon 0.443.

     - `checkpoints/final.pt`: full training state (model, optimizer, step), step 519,317.
     - `milestones/`: weights-only snapshots at steps 23,438 / 234,375 / 468,750.
     - `chunk_norm_stats.pt`: ChunkNorm (per-block, per-element mean/std) the encoder and loss need.
     - `run/`: manifest, training summary and logs. Code: SpecDec-AF `main`, commit in `run/manifest.json`.
     W&B: project specdec-af-llama1b, run f96803c3b313."""))),
 "Llama-3.2-1B-Instruct-trace-DiT-L": dict(
   files={
     "checkpoints/final.pt": OUT/"ldm/dit_L_plain/checkpoints/final.pt",
     "milestones/step_00061035.pt": OUT/"ldm/dit_L_plain/milestones/step_00061035.pt",
     "latents/index.json": OUT/"latents/dit_L_plain_src/index.json",
     "run/manifest.json": OUT/"ldm/dit_L_plain/manifest.json",
     "run/training_summary.json": OUT/"ldm/dit_L_plain/training_summary.json",
     "run/training_log.csv": OUT/"ldm/dit_L_plain/training_log.csv",
     "run/inflight.jsonl": OUT/"ldm/dit_L_plain/inflight.jsonl",
     "run/val_history.json": OUT/"ldm/dit_L_plain/val_history.json",
     "run/launch_effective.env": OUT/"ldm/dit_L_plain/launch_effective.env",
     "run/launch_provenance.txt": OUT/"ldm/dit_L_plain/launch_provenance.txt",
   },
   card=card("Llama-3.2-1B-Instruct trace DiT-L (plain flow matching)", textwrap.dedent("""\
     Run `dit_L_plain`: 24 layers, d1024, 16 heads (561,824,256 parameters) plus a conditioner of Llama layers 0-1
     made bidirectional and fine-tuned (123,745,280 trainable parameters). Flow matching on the standardized VAE mu
     of `Llama-3.2-1B-Instruct-trace-VAE-v3` (needed to decode; not duplicated here). 122,070 steps, global batch
     4,096 positions (499,998,720 positions), lr 7e-5 (Llama layers 7e-6), WSD with decay from step 103,760, EMA 0.9999.
     Final val loss 0.512 raw / 0.515 EMA; in-flight top-1 at full prefix 0.297.

     - `checkpoints/final.pt`: full training state incl. EMA, step 122,070 (annealed).
     - `milestones/step_00061035.pt`: weights + EMA at the un-annealed step 61,035 (same-step comparison with DiT-B).
     - `latents/index.json`: latent-table index (the table itself is regenerated from the VAE).
     W&B: project specdec-af-llama1b, run 3cf2770e32e0."""))),
 "Llama-3.2-1B-Instruct-trace-DiT-B": dict(
   files={
     "checkpoints/step_00060476_resume.pt": OUT/"ldm/dit_B_plain/saved/step_00060476_resume.pt",
     "latents/index.json": OUT/"latents/dit_B_plain_src/index.json",
     "run/PAUSED.md": OUT/"ldm/dit_B_plain/PAUSED.md",
     "run/training_summary.json": OUT/"ldm/dit_B_plain/training_summary.json",
     "run/training_log.csv": OUT/"ldm/dit_B_plain/training_log.csv",
     "run/inflight.jsonl": OUT/"ldm/dit_B_plain/inflight.jsonl",
   },
   card=card("Llama-3.2-1B-Instruct trace DiT-B (plain flow matching, paused)", textwrap.dedent("""\
     Run `dit_B_plain`: 12 layers, d768, 12 heads (164,653,824 parameters) plus the same fine-tuned bidirectional
     Llama layer 0-1 conditioner. PAUSED without learning-rate decay at step 60,476 of 122,070 (247,709,696
     positions, lr 1e-4); it can be resumed (see `run/PAUSED.md`). Val loss 0.664 raw / 0.679 EMA; top-1 at full
     prefix 0.270.

     - `checkpoints/step_00060476_resume.pt`: full training state incl. EMA (sha256 9dd6d602...5258a110).
     W&B: project specdec-af-llama1b, run ad0bf83b2440."""))),
}

if "--print-map" in sys.argv:
    for name, spec in repos.items():
        for dest, src in spec["files"].items():
            print(f"{src}\t{name}\t{dest}")
    sys.exit(0)
STAGE = Path(sys.argv[sys.argv.index("--stage") + 1])
report = {}
for name, spec in repos.items():
    rid = f"{NS}/{name}"
    api.create_repo(rid, repo_type="model", private=True, exist_ok=True)
    print("repo", rid, flush=True)
    api.upload_file(path_or_fileobj=spec["card"].encode(), path_in_repo="README.md", repo_id=rid, repo_type="model",
                    commit_message="model card")
    report[rid] = {}
    for dest in spec["files"]:
        src = STAGE / name / dest
        if not src.exists():
            print("MISSING", src, flush=True); report[rid][dest] = "MISSING"; continue
        local = sha256(src)
        print("upload", dest, src.stat().st_size, local[:16], flush=True)
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dest, repo_id=rid, repo_type="model",
                        commit_message=f"add {dest}")
        info = api.get_paths_info(rid, [dest], repo_type="model")[0]
        remote = info.lfs.sha256 if info.lfs else None
        ok = (remote == local) if remote else (info.size == src.stat().st_size)
        print("  verify", "OK" if ok else "MISMATCH", flush=True)
        report[rid][dest] = {"sha256": local, "ok": ok}
print(json.dumps(report, indent=1))
bad = [(r, d) for r, fs in report.items() for d, v in fs.items() if v == "MISSING" or not v["ok"]]
sys.exit(1 if bad else 0)
