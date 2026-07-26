# Standing instructions for the Lyra-2 work

Re-read this at the start of every work cycle. Written 2026-07-26; the user is
asleep and I am operating autonomously within the authority granted below.

## Authority granted

- **Proceed without asking**: single-scene overfit → validate → **start the full
  finetune with checkpointing**. No go-ahead needed once the overfit validates.
- Launch jobs on **GPUs 4–7 only**.
- I may kill **3d-belief training** jobs on 4–7. I may **not** assume anything
  else is mine to kill — SpMem jobs (`render_spoc_clips.py`,
  `check_overfit.py`, AI2-THOR) belong to a collaborator. Ask first.

## Sharing the node with collaborators

- My jobs **may be killed** by collaborators. **Do not fight it, do not
  immediately relaunch.** Let the collaborator finish.
- **Poll every ~20 minutes.** If the GPUs are clean, resume.
- A collaborator may take only **one** GPU. Then resume on the remaining GPUs
  within 4–7 rather than waiting for all four.

## Order of work

1. Single-scene overfit test (one SPOC clip).
2. **Validate it with things I can actually measure** — not vibes. Loss must
   fall; the sampler must visibly converge onto the training clip
   (`outputs/lyra_train/overfit_progress.png`).
3. Iterate on the overfit until it validates.
4. Then launch the SPOC finetune **with checkpointing**.

## Hard constraints on this node

| constraint | detail |
|---|---|
| **Disk** | ~200 GB free. **One checkpoint is 31 GB.** Cap `save_iter` and prune old checkpoints, or the disk fills. The trainer also writes a checkpoint on OOM — delete those. |
| **DNS** | Fails intermittently for huggingface.co *and* github.com. `RES_OPTIONS="timeout:1 attempts:1"` + `HF_HUB_OFFLINE=1` + pre-cached assets. |
| **Hostname** | `192-222-52-157` is not in `/etc/hosts`, so c10d's startup lookup hangs ~25 s and wedges the launcher. `RES_OPTIONS` fixes it. |
| **1,444 interfaces** | Pin `NCCL_SOCKET_IFNAME=lo`, `GLOO_SOCKET_IFNAME=lo`, `NCCL_IB_DISABLE=1`. |
| **`~/.local` shadowing** | `PYTHONNOUSERSITE=1` everywhere. `pip` **and** `torchrun` on PATH are the system ones — always use `python -m pip` / `python -m torch.distributed.run`. |
| **Ports** | Never a fixed master port; a dead run's rendezvous server holds it. `--master-port 0` picks a free one. |
| **Memory** | 17.0 B params. FSDP shards weights but **not** activations — with `batch_size=1` each rank holds a full sample, so adding GPUs alone does not fix OOM. `--context-parallel` is the lever that divides activation memory. `block_wise` activation checkpointing is already on by default. |

## Shell hazards I have already tripped

- `pkill -f <pattern>` / `pgrep -f <pattern>` **match my own shell's command
  line** and kill it (exit 144). Use `pgrep -f "scripts[.]train"`-style
  bracketed patterns, or kill by PID.
- Backgrounding with `| tail` swallows the exit code and buffers all output.
  Redirect to a log file and append `echo "EXIT=$?"` instead.

## Environment

```bash
source scripts/lyra/node_env.sh          # all of the above env fixes
conda env: lyra2   (python -m ..., never bare pip/torchrun)
```

## Don'ts

- Don't relaunch into a collaborator's job.
- Don't claim the overfit passed without looking at the contact sheet.
- Don't leave OOM checkpoints on disk.

## Measured facts (append as learned)

- Sequence length for an 81-frame 480x832 clip is **38246 tokens**. Divisible by
  2, **not** by 4 — so `--context-parallel 2` is the maximum. CP=4 asserts
  `Token length 38246 must be divisible by cp_size 4`.
- 1 GPU OOMs by ~750 MB; 3 GPUs (DP only) still OOM because DP does not divide
  activations. Working config: **4 GPUs, CP=2** (DP=2 x CP=2).
- One training step is roughly 60 s at CP=1.
- **Context parallelism is unusable here.** 38246 = 2 x 13 x 1471, so CP=2
  leaves an odd 19123 per GPU and transformer_engine asserts "Sequence length
  per GPU needs to be divisible by 2". CP would need total divisible by 2*CP.
  Fall back to plain DP and cut memory another way.
- **Working training config (2026-07-26 18:00):** 4 GPUs (4-7), plain DP=4,
  `--context-parallel 1`, lr 1e-4. ~75-81 GB/GPU, no OOM. **~35 s/iteration.**
  Loss is diffusion loss at a randomly sampled timestep, so it is very noisy
  step to step — judge it by trend over tens of iterations, and rely on the
  visual contact sheet as the primary gate.

## Overfit validation (how to judge it)

`python scripts/lyra/score_overfit.py` — the quantitative gate. The viz grid is
5 vertical 480px blocks: **block 0 is the generated sample**, blocks 1-4 are
condition states (they barely change between iterations; block 0 is the one that
moves). The sample is 177 frames vs the 81-frame clip because it carries
framepack history in front, so align from the END: `sample[-81:] <-> train`.

First measured result (4 GPUs, DP=4, lr 1e-4):

| iter | align | psnr |
|---:|---:|---:|
| 1 | 0.383 | 16.42 dB |
| 20 | 0.485 | 17.11 dB |

Rising on both => the training path is correct. Do NOT use the training loss as
the gate; it is sampled at a random diffusion timestep and is far too noisy.
