# Overnight plan — 2026-07-29

User is asleep. Standing instruction: **always keep a checkpoint saved**, and
**if training converges, run DMD inference on 3D-CORE object completion** using
the API keys in `.env` (both verified working: Gemini and `gpt-5-mini` return OK).

## Invariant that must never be violated

**There must always be at least one complete checkpoint on disk.** This has been
broken twice by my own code and cost ~15 h in total:

1. the supervisor's OOM cleanup deleted a good `iter_500` (fixed: the OOM grep is
   scoped to the current attempt, and it never deletes the last one);
2. the pruner's low-disk mode shed 6 consecutive checkpoints to zero (fixed:
   `MIN_KEEP=1` hard floor).

If a save cannot fit, **let the save fail** — that costs one save interval. Never
free space by removing the last checkpoint.

## Convergence criterion (so this is decidable, not a judgement call)

Training loss is flow-matching loss at a random timestep: per-step values are
useless (spread >2000x). Use `scripts/lyra/loss_trend.py`, which block-averages
and regresses.

Call it **converged** when, over the most recent ~1000 iterations:

* the block-averaged loss shows **no significant downward slope** (p > 0.05), and
* the last three block means agree to within ~5%.

At iteration 1550 it was **not** converged (overall p < 0.0001, −20.0%), but
blocks 4-7 had been flat at 0.040-0.041 for ~800 iterations. Watch whether that
persists past ~2000.

Also record `grad_norm` (−35.5% at 1550) — it corroborates but is not the gate.

## Sequence once converged

Generation needs the GPUs training is using, so training must stop first.

1. **Confirm a complete checkpoint exists** and note its iteration. Never proceed
   without one.
2. **Stop training** cleanly (kill the supervisor first so it does not relaunch,
   then the trainer).
3. **Finish the Phase A0 export** — `bash scripts/lyra/run_export.sh obj_comp <gpu>`.
   Currently **1043/2589 steps**. Generation cannot start without it. Running now
   on GPU 0.
4. **Build the Lyra inputs**: `build_lyra_trajectories.py --inputs
   outputs/spmem_inputs/obj_comp --out outputs/lyra_inputs/obj_comp
   --num-frames 81` (obj_comp is one chunk; 161 was for obj_perm).
5. **RUN THE CONVENTION GATE FIRST — this is not optional.** Its offline checks
   pass but it has never seen a real generation. If the pose convention is
   mirrored, every generated frame is geometrically wrong and every metric is
   meaningless, and we would only find out after an 8 h sweep.
   `validate_conventions.py prepare` → `run_lyra_generation.py stage/generate` →
   `validate_conventions.py report`. Gate C must pass (it detects a mirrored
   convention 7-0 vs 0-7 on GT frames). **Do not generate at scale until it does.**
6. **Measure one chunk** at 35 steps and with `--use_dmd` before committing to the
   sweep. The ~35 s/chunk DMD figure is from Lyra's README and has never been
   verified here; the whole 8 h estimate rests on it.
7. **Generate** all 2,589 obj_comp steps with `--use_dmd`, sharded across the free
   GPUs.
8. **Evaluate**: `SEED=4242 bash scripts/rollouts/reasoning.sh obj_comp_lyra2_vggt`
   then `scripts/calculate_metrics/obj_comp_metrics.py` unmodified. Report
   retained-episode counts per row — the script silently drops episodes whose last
   step fails `bev_iou > 0.3 and iou_3d > 0.3`, per-model.

## Do not

* Do not start the sweep before the convention gate passes.
* Do not delete the last checkpoint for any reason.
* Do not take GPUs that SpMem is using (`spmem_gpus()` excludes them dynamically).
* Do not report metrics without stating the adaptation budget (iterations x global
  batch, and epochs over the 4,402-clip corpus) — neither this run nor SpMem's
  reaches its upstream recipe's sample budget.
