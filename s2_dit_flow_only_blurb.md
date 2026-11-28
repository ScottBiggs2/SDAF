# Scale-2: add a flow-only DiT arm next to S2-ldm256-B

**Goal.** Get two DiT-B v2 runs on the same VAE v2 latents, differing in exactly one setting: the decode-through-head KL.

| Run | `terminal_logit_kl` | Purpose |
|---|---|---|
| `S2-ldm256-B` (already queued: 11553961 + continuation 11553962) | 0.1 (from `scale2.yaml`) | Downstream task metrics: shows the system works |
| `S2-ldm256-B-flow` (new) | **0** | Clean theoretical analysis: v is the pure conditional-expectation target |

**Why.** The head-KL term pulls the block-11 x̂₀ estimate toward a readout-matching point, which is not the posterior mean. That biases v on block 11, mostly at intermediate t. The concept-algebra work reads v as E[ε − Z | Z_t, c]; with the score identity, the Girsanov/I-MMSE integrals and the posterior martingale, that only holds with the term off. Every other scale-2 DiT change keeps the optimum, so it stays as is:
- per-block flow weights;
- the standardized, dead-pinned latent interface;
- the trainable 2-block MDLM conditioner;
- the cosine LR.

## Instructions

1. **Leave the queued head-KL jobs alone.** Do not cancel or modify 11553961, 11553962 or the regress baseline 11553963.
2. **Mirror the S2-ldm256-B submission exactly.** Recover its env from the job log, `scontrol show job 11553961`, or the echo lines at the top of its stdout. That covers:
   - `CONFIG=configs/scale2.yaml`;
   - the latents dir and VAE checkpoint (the S2-vae256 export);
   - the DiT size preset and seed;
   - `N_STEPS`, `PRECISION`;
   - the partition, GPU and time;
   - the continuation pattern.

   Change only:
   - `RUN_NAME=S2-ldm256-B-flow`
   - `OBJECTIVE=flow`
   - `TERMINAL_LOGIT_KL=0`

   Submit through `scripts/slurm/submit_train_ldm.sh`, with the continuation chained by `--dependency=afterany:<first jobid>` as the head-KL run is.
3. **Make no code or config edits.** `TERMINAL_LOGIT_KL` is already wired to the `--terminal-logit-kl` override. Keep `ldm.loss_weights.block {0: 4, 11: 4}` and `head_t_power` as they are. `head_t_power` is inert when λ=0.
4. **Verify at startup.** The training log's config line must show `terminal_logit_kl=0.0`, and the latent-interface summary must match S2-ldm256-B's: the same dead-dim count and fit rows. If either differs, cancel and report; do not fix it silently.
5. **Log both arms in `outputs/scale1_joblog.md`** under the Scale-2 Phase B/C chain table, with job IDs and the one-knob difference.
6. **Evals.** When each run finishes, queue the same eval set on both checkpoints:
   - LDM suite (`submit_eval_ldm.sh`);
   - substitution, dit mode (`submit_substitution.sh`);
   - benchmarks (`submit_benchmarks.sh`).

   Use identical eval settings so the head-KL cost/benefit is a clean A/B. Do not queue any concept-algebra analysis yet; that comes later on request.

**Report back:**
- the new job IDs;
- confirmation of the startup checks;
- any env value you had to infer rather than copy.
