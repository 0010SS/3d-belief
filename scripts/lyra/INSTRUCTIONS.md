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

## Decision log

- **2026-07-27, user:** the adaptation corpus must match DFoT / 3D-Belief coverage
  **exactly — exclude nothing.** DFoT was finetuned on the full SPOC train split
  including the 42 houses that appear in 3D-CORE, so excluding them handicapped
  Lyra rather than making it fair. Build with `--allow-contaminated`. Pool is
  31,428 episodes (>=81 frames), 330 of them in 3D-CORE houses. **Report this**
  wherever the adapted row appears: neither DFoT nor adapted-Lyra is
  contamination-free; that is parity, not cleanliness.
- **2026-07-27:** clip storage cut 22 MB -> 1.0 MB by storing one depth plane
  (`inds == [-1]`, broadcast by `patches/radym_static_depth.patch`) and
  hard-linking the identical T5 caption. Corpus size is no longer disk-bound.

## Speed levers — all measured, all closed (2026-07-27)

Do not re-litigate these without new evidence.

| lever | verdict | evidence |
|---|---|---|
| larger batch size | **no** | ~490 MiB free of 81,559 MiB per GPU at steady state; and 100% util / 38 s steps means compute-bound, so 2x batch = 2x step time, no throughput gain |
| LoRA | **no** | `Lyra2Model.build_net` never calls `maybe_inject_lora_to_net`; enabling `lora_config` gives the side effects without adapters. ~5% gain (optimizer + all-reduce on 4.2B, out of a step that is 58% data prep) for a change at the FSDP/DCP-load boundary + re-running the validated overfit gate |
| freeze more modules | **already on** | 4,195,532,800 / 16,394,878,784 trainable (25.6%), **all of it self_attn**. cam_encoder/buffer_encoder/clean_patch_embeddings/patch_embedding resolve to None under this config (wan2pt1_lyra2.py:100,115) |
| context parallelism | **no** | 38246 tokens = 2 x 13 x 1471; TE needs per-GPU length divisible by 2 |
| fewer iterations | **yes, applied** | max_iter 4000 -> 500 |

**Never drop self_attn from `framepack_trainable_modules`** — the remaining four
entries match zero parameters, so it would train nothing and emit a "finetuned"
checkpoint identical to the base model. `run_finetune.sh` now waits for 4 GPUs
rather than falling back.

Step-time breakdown (measured over 230 iterations): VAE encode + tokenize 14.2 s,
camera/plucker conditioning 7.8 s, self-aug 3.9 s, model fwd/bwd + optimizer ~12 s.
58% is data prep, which is why parameter-side tricks do not help.

## 2026-07-27 ~05:00 — convergence over speed

User: "don't need to rush ... first just make sure that it converges", and will
signal when to generate. So `max_iter` went 500 -> **4000**.

Rationale, with the arithmetic that forced it:

| iters | samples (global batch 4) | epochs over 4,402 clips | hours |
|---:|---:|---:|---:|
| 250 | 1,000 | 0.23 | 2.6 |
| 500 | 2,000 | 0.45 | 5.3 |
| 1500 | 6,000 | 1.36 | 15.8 |
| 4000 | 16,000 | 3.63 | 42.2 |

At 500 iterations most clips are seen once or not at all — "has it converged"
is not answerable there, and a flat loss curve would carry no information. 4000
is the first setting where the question is fair. A high cap is cheap because
checkpoints land every 250 iterations: stop as soon as the block-averaged trend
flattens and use the last checkpoint.

**Do not start generation until the user asks.** Convergence first.

## 2026-07-27 16:30 — GPU scavenging

User: "keep looking for spare GPUs and launch your training. Don't use the GPUs
that SpMem is using."

`run_finetune.sh` now:
* polls **all 8 GPUs** (`CANDIDATE_GPUS` default `0..7`), not a fixed subset;
* **excludes any GPU hosting a SpMem process** — `spmem_gpus()` matches
  `envs/spmem|scripts/spmem|spmem_` in the cmdline of every process on the card.
  This is a *dynamic* check, not a hardcoded list: SpMem's renderers cycle their
  allocation, so a low memory reading is not evidence the card is free;
* polls every **300 s** instead of 1200 s, to catch a window as soon as it opens;
* still requires **4** GPUs (3 OOMs, and the reduced-trainable fallback would
  train zero parameters — see the speed-levers table above).

It logs which GPUs SpMem holds on every wait, so the reason for waiting is
always visible in `outputs/lyra_train/finetune.log`.

## Resumability + disk (audited 2026-07-28)

**Resume is now structural, not pointer-based.** A checkpoint counts as complete
only if it contains all of `model/ optim/ scheduler/ trainer/`. Earlier code
picked `ls iter_* | tail -1`, which after a crash returns a half-written
directory (a 96 GB save takes ~13 min, so that window is wide) and resume then
fails. Unit-tested, 4 cases:

| scenario | behaviour |
|---|---|
| complete 250 + partial 500 from a crash | purge 500, resume from 250 |
| pointer names a deleted dir, good 250 on disk | **keep 250, resume from it** |
| only a partial checkpoint exists | purge it, start from base |
| two complete checkpoints | resume from the newest |

Case 2 is the one that cost us ~5 h: never delete a checkpoint you cannot prove
is bad.

**A failed save is survivable.** The pruner only deletes checkpoints *older* than
`latest_checkpoint.txt`, and that file is written only after a successful save.
So if a save dies mid-write, the previous checkpoint is untouched and the partial
is purged on the next launch. Worst case is losing `SAVE_ITER` iterations
(2.6 h), never the run.

**Disk.** One checkpoint is **96 GB** (32 model + 64 optimizer); the checkpointer
has no option to skip optimizer state. With `KEEP_CKPTS=1`:

| | free |
|---|---:|
| steady state, 1 checkpoint | 130 GB |
| **during a save (old + new coexist)** | **34 GB** |

`disk_ok()` refuses to launch below 111 GB. The live risk is the neighbouring
`outputs/spmem_train`, which has swung between **37 GB and 118 GB** — an 81 GB
range. If it peaks while we are saving, that save fails. Survivable (see above)
but it costs 2.6 h, so keep an eye on headroom.
