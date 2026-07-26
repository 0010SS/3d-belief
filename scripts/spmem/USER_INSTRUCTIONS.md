# Standing instructions for the SpMem-on-3D-CORE work

Operator instructions given during this effort. **Re-read at the start of every
session.** Referenced from `CLAUDE.md` so it loads with the project context.

## Compute

1. **Use GPUs 0–3 only.** Do not run anything on GPUs 4–7 — they belong to other
   jobs. All launcher scripts default to `0 1 2 3`; pass `GPUS`/`GPU_IDS`
   explicitly if a script needs a subset.
2. **Killing other jobs:** only `3d-belief` training jobs
   (`splat_belief/experiment/train.py`) may be killed, and only when GPUs are
   actually needed. Never kill anything else. Confirm identity via
   `/proc/<pid>/cmdline` before killing.
3. **Notify the operator when the full finetuning starts.**
4. **Keep the disk clean.** The volume is ~99% full and shared. Reclaim space
   often — see `scripts/spmem/cleanup_disk.sh`. Check `df -h /` before and after
   any job that writes tens of GB.

## Method

5. **Adapt SpMem the same way DFoT was adapted.** The adaptation corpus is the
   plain SPOC re-rendered train split. Do **not** filter or select clips to match
   3D-CORE's motion profile — `dfot_finetune_spoc.ckpt` got no such treatment, and
   eval-informed corpus tuning would break the "differ only in the video
   generator" fairness invariant. See SPMEM.md §10.6b.
6. **No zero-shot row.** Only the finetuned model is of interest. (Zero-shot
   generation is still used as the *reference* in the overfit check, because a
   finetuned result is uninterpretable without it — that is a diagnostic, not a
   reported row.)
7. **The single-scene overfit is a wiring check only** — it answers "can we
   adapt SpMem on SPOC at all?". If it adapts, proceed to the full finetune.
   Do not use it to investigate anything else.
8. **Operator visually confirms the overfit before the full finetune.** Always
   present the contact sheet image alongside the numbers.

## Paths

9. Data: `/home/ubuntu/jhu-tianmin/yyin34/3d-belief/data`
   Checkpoints: `/home/ubuntu/jhu-tianmin/yyin34/3d-belief/checkpoints`
   (both symlinked into the repo as `data/` and `checkpoints/`).
10. Node-specific paths live in `scripts/spmem/node_env.sh` — edit that one file,
    not individual scripts.
