# Lyra-2.0 on 3D-CORE — Design Doc

Design for adding [Lyra-2.0](https://github.com/nv-tlabs/lyra/tree/main/Lyra-2)
("Project Lyra: Open Generative 3D World Models", NVIDIA Toronto AI Lab) as a
generative-scene-reconstruction baseline on the 3D-CORE benchmark, comparable to the rows in
[RESULTS.md](RESULTS.md).

Companion to [SPMEM.md](SPMEM.md). Sections 1 (what 3D-CORE requires of a world model) and
5.3–5.4 (metric-script filtering, reproducing the reference row) of that document apply here
verbatim and are not repeated. This file covers what is specific to Lyra-2.

**Status:** in progress. Phase B, the input builder, the generation driver and the convention
gate are implemented and unit-tested; see [§8](#8-measured-facts) for what has been verified
against the real data and [§9](#9-status) for what has not.

1. [What Lyra-2 is](#1-what-lyra-2-is)
2. [Why it fits 3D-CORE better than SpMem](#2-why-it-fits-3d-core-better-than-spmem)
3. [Mismatches and resolutions](#3-mismatches-and-resolutions)
4. [Design](#4-design)
5. [Fairness protocol](#5-fairness-protocol)
6. [SPOC adaptation](#6-spoc-adaptation)
7. [Compute, disk and feasibility](#7-compute-disk-and-feasibility)
8. [Measured facts](#8-measured-facts)
9. [Status](#9-status)

---

## 1. What Lyra-2 is

Given **one image**, a **camera trajectory** and **per-chunk text captions**, Lyra-2 generates a
camera-controlled video, optionally reconstructed into 3D Gaussians. It targets two failure
modes of long-horizon generation:

- **spatial forgetting** — regions hallucinate differently when revisited after leaving the
  temporal context. Lyra-2 keeps per-frame 3D geometry and uses it *only for information
  routing* (retrieving relevant past frames, establishing correspondences with the target
  view), leaving appearance to the generative prior.
- **temporal drift** — autoregressive error accumulation. Trained with self-augmented
  histories so the model sees its own degraded outputs and learns to correct rather than
  propagate.

Inference (`lyra_2/_src/inference/lyra2_custom_traj_inference.py`) consumes:

| input | form |
|---|---|
| first frame | one image, resized to `--resolution` (default `480,832`) |
| trajectory | `.npz` with `w2c (N,4,4)`, `intrinsics (N,3,3)`, `image_height`, `image_width` |
| captions | `.json` mapping chunk-start frame index → caption |
| depth | **estimated internally** by DA3, optionally rescaled to MoGe, from the first frame only, then replicated across all N frames |

`N` must be `1 + 80k`. Generation is autoregressive in 80-frame chunks.

---

## 2. Why it fits 3D-CORE better than SpMem

The harness resets the world model before every observation and hands it a single observed RGB
frame plus every remaining ground-truth pose (`SPMEM.md` §1.2, §1.4). Lyra-2's native input
signature is *exactly* that: one image + a pose list + intrinsics.

Consequences, versus the SpMem integration:

- No conditioning workaround. SpMem needed the observed frame replicated 5× to satisfy
  `(cond_frames - 1) % 4 == 0` (`SPMEM.md` M6); Lyra-2 needs nothing.
- No memory point cloud to build and render. SpMem required a PyTorch3D tracking-map render of
  a VGGT cloud; Lyra-2 estimates its own geometry internally.
- **Two of the three tasks have zero translation** ([§8.1](#81-benchmark-shape)), so Lyra-2's
  monocular-depth scale normalisation — its most dangerous mismatch — is a no-op there.
- `obj_perm` is a full 360° in-place spin. Its last scored keyframe is the *opening view
  revisited*, in the second generated chunk, after it has left the temporal context. That is
  precisely the spatial-forgetting case Lyra-2 claims to fix and DFoT structurally cannot. It
  is also the one task that needs **no API keys**.

The Phase A0 export written for SpMem (`scripts/spmem/export_spmem_inputs.py`) is
generator-agnostic and is **reused verbatim** — both baselines therefore consume bit-identical
observations, poses and keyframe indices.

---

## 3. Mismatches and resolutions

| # | Mismatch | Resolution |
|---|---|---|
| L1 | **Dependency conflict.** Lyra-2 pins torch 2.7.1/cu128, `flash-attn==2.6.3`, `transformer_engine`, `diffusers 0.35.2`, `transformers 4.57.1`, plus vendored CUDA extensions (`vipe`, `depth_anything_3`). `3d-belief` has torch 2.10.0+cu128, transformers 4.49; `spmem` has diffusers 0.32. | A third conda env, `lyra2`, and the same two-phase split SpMem uses (`SPMEM.md` §4.2). 3D-CORE is open-loop, so generation lifts cleanly out of the rollout. |
| L2 | **Lyra-2 emits RGB only.** `obj_comp` needs metric depth; `room_comp`/`obj_perm` need a point cloud. | Lift the generated keyframes with the same SPOC-finetuned VGGT the baselines use, by inheriting `DFoTVGGTModel._imagine_along_path` unchanged. |
| L3 | **Input is anisotropically stretched.** Lyra resizes the input with a plain `cv2.resize` to 480×832 (`lyra2_zoomgs_inference.py:67`) — not a letterbox. A raw 240² frame would be distorted to a 1.73 aspect while our intrinsics claimed otherwise. | Pre-fit the frame to 480×832 ourselves so Lyra's resize is the identity. Default `letterbox` (240² → central 480×480, mid-grey bars) preserves the ~104° FOV; `stretch` is the ablation. Both keep the principal point at the canvas centre, so neither depends on off-centre `cx`/`cy` handling. |
| L4 | **`num_frames` must be `1 + 80k`,** but only 8 keyframes are ever scored. | Resample the GT path to 81 or 161 frames with the frame budget distributed *between* consecutive keyframes, so every keyframe lands on an integer output index carrying its **exact** GT pose. Not round-to-nearest: verified max error 5.7e-08 ([§8.2](#82-conventions)). |
| L5 | **Arbitrary world scale.** Lyra expresses translations in the units of the mono-depth it estimates from the first frame, and `--pose_scale` defaults to **1.1**, which would silently stretch every path by 10%. | Always pass `--pose_scale 1.0`. For the rotation-only tasks nothing needs scaling (asserted: `|t| < 0.2 m`). For `room_comp`, `run_lyra_generation.py stage --align-scale` computes r = median(Lyra's own DA3/MoGe depth over the content region) / median(VGGT-SPOC depth) and bakes it into the staged translations. VGGT-SPOC, not GT depth — the baseline's information budget is preserved. |
| L6 | **Text prompt.** Lyra conditions on per-chunk captions; the baselines have no text input. | One caption per episode, reused across chunks. A fixed indoor prompt is the default and the per-episode VLM caption is the ablation, so the headline row carries no extra information the baselines lack. |
| L7 | **Codec loss.** Lyra saves an H.264 mp4; re-decoding it would bake compression artifacts into the exact eight frames the benchmark scores. | Patch `save_img_or_video` at its source module before running, and write the keyframe PNGs straight from the lossless float tensor. The mp4 is still emitted for inspection. |
| L8 | **Pad depth is hallucinated — measured, and worse than expected.** DA3 runs on the letterboxed canvas and invents depth in the bars, which then feeds the warp. On a real `obj_perm` frame it returns **1.007 in the pad vs 2.650 in the content region** — the grey bars read as a wall roughly 2.6× closer than the actual scene. Because the benchmark camera rotates in place, that fake near-geometry rotates *into* view. | Not solved. Mitigated by mid-grey (rather than black) bars and by masking the pad out of the scale statistic. This measurement promotes `stretch` (pad-free, but anisotropically distorted) from "ablation" to a serious contender; the convention gate ([§8.2](#82-conventions)) decides between them empirically before any production run. |

---

## 4. Design

### 4.1 Phase B — one replay path shared with SpMem

`CachedGenReplayModel` (`wm_baselines/world_model/cached_gen_model.py`) subclasses
`DFoTVGGTModel` and overrides only `_predict_key_video_autoregressive`, the sole method that
produces pixels (`dfot_vggt_model.py:596`). Everything downstream — the VGGT pass,
`_depth_scale_from_intrinsics`, `_make_pcd_from_pointmap`, `RenderOutput` packing — is
inherited unchanged.

`SpMemReplayModel` and `Lyra2ReplayModel` are thin subclasses that name the generator and keep
their historical kwarg spellings. Both cached baselines therefore run through **one**
byte-identical eval path; the only remaining difference between a Lyra row and the DFoT-VGGT
row is the generated RGB.

Steps are matched to their cached generation by SHA-hashing the observed RGB frame, so a
cache/episode mismatch is impossible to miss. Missing generations raise by default rather than
returning zeros — a silent fallback would quietly corrupt the metrics.

### 4.2 Phase A — generation

```
outputs/spmem_inputs/<task>/<ep>/step_*.npz     A0, shared, 3d-belief env (existing script)
        |  scripts/lyra/build_lyra_trajectories.py       (pure geometry, any env)
outputs/lyra_inputs/<task>/<ep>/<step>/{first_frame.png, trajectory.npz, captions.json, meta.json}
        |  scripts/lyra/run_lyra_generation.py stage     (+ --align-scale for room_comp)
outputs/lyra_staging/<task>/{images,trajectories,captions}/<ep>__<step>.{png,npz,json}
        |  scripts/lyra/run_lyra_generation.py generate  (lyra2 env)
outputs/lyra_gen/<tag>/<task>/<ep>/<step>/keyframe_{0..7}.png
```

**The generator is driven, not reimplemented.** `lyra2_custom_traj_inference.py` already loads
the checkpoint once and loops over a directory of images with per-image `<base>.npz`
trajectories and `<base>.json` captions, skipping samples whose output exists. So the driver
stages every (episode, step) as one such "image" and executes that module unmodified via
`runpy`. We therefore run Lyra exactly as its authors do — no forked sampling loop to drift out
of sync, resume for free, and the 97 GB checkpoint is paid for once rather than once per step.

`num_frames` is a Lyra-internal hyperparameter (analogous to SpMem's 49-frame chunk), chosen per
task: **81** for `obj_comp` (54° path, one chunk) and **161** for `obj_perm`/`room_comp` (two
chunks, which is what exercises the cross-chunk memory routing). Ablated on `obj_perm`.

### 4.3 Files

```
wm_baselines/world_model/cached_gen_model.py                 CachedGenReplayModel (shared)
wm_baselines/world_model/lyra2_vggt_model.py                 Lyra2ReplayModel
wm_baselines/world_model/spmem_vggt_model.py                 now a shim over the shared base
wm_baselines/config/agent/world_model/lyra2_vggt_model.yaml
wm_baselines/config/spoc_{obj_completion,room_completion,obj_permanence}_lyra2_vggt_workspace.yaml
wm_baselines/workspace/{obj_comp,room_comp,obj_perm}/spoc_*_lyra2_vggt_workspace.py
scripts/lyra/{setup_env.sh,node_env.sh,download_weights.sh}
scripts/lyra/build_lyra_trajectories.py                      A0 npz -> Lyra inputs
scripts/lyra/run_lyra_generation.py                          stage / generate
scripts/lyra/validate_conventions.py                         offline / prepare / report
```

Plus three `case` arms in `scripts/rollouts/reasoning.sh`
(`{obj_comp,room_comp,obj_perm}_lyra2_vggt`).

---

## 5. Fairness protocol

1. **Generator-only difference.** `Lyra2ReplayModel` overrides one method; geometry and metrics
   are inherited. Asserted mechanically: the only overrides below `DFoTVGGTModel` are
   `__init__`, `_build_dfot_model`, `update_observation` (records the frame hash, then
   delegates) and `_predict_key_video_autoregressive`.
2. **Identical inputs.** Lyra and DFoT consume the same Phase A0 export — same observed frame,
   same `imagine_poses`, same `key_indices` from the same 30°/1.0 m keyframe policy.
3. **Config-level equality.** `vggt_model_checkpoint`, `obs_occupancy`, `belief_occupancy`,
   `adjacent_angle`, `adjacent_distance`, `camera` and every `embodied_task` field are verified
   equal between the DFoT and Lyra workspaces for all three tasks.
4. **No GT depth anywhere.** Scale alignment uses the VGGT-SPOC cloud; the adaptation corpus
   uses DA3 depth, the same backend Lyra uses at inference.
4b. **Adaptation coverage matches the baselines exactly — nothing is excluded.**
   `dfot_finetune_spoc.ckpt` was finetuned on the *full* SPOC re-rendered train split, which
   includes the 42 houses that also appear in 3D-CORE. An earlier revision of this document
   excluded those houses from Lyra's corpus; that was reversed by explicit decision, because
   denying Lyra data the baseline was given is a handicap, not a fairness measure. The corpus
   is now drawn from all **31,428** episodes with ≥81 frames, of which **330 lie in 3D-CORE
   houses** (1.05%) and are kept.

   **The consequence must be stated wherever these rows are reported:** neither the DFoT row
   nor the adapted Lyra row is contamination-free. Both models may have seen ~1% of the
   evaluation houses during adaptation. This is *parity*, not cleanliness. The zero-shot Lyra
   row has no such exposure at all, which makes the zero-shot-vs-adapted gap the cleaner
   internal comparison. Note this differs from SpMem's choice (`SPMEM.md` §10.2 point 3), which
   excludes the overlapping houses and is therefore stricter than both.
5. **Seed 4242** everywhere (the `RESULTS.md` value; `scripts/rollouts/reasoning.sh` defaults to
   42, so `SEED=4242` must be exported explicitly).
6. **Reproduce the DFoT-VGGT row locally** before comparing — see `SPMEM.md` §5.3–5.4 for why
   the published numbers are not a valid comparison target (per-model episode filtering plus
   two VLMs in the metric path).
7. **Report zero-shot and adapted as separate rows**, with the achieved training budget stated
   next to the adapted one.
8. **No text advantage.** The headline row uses a fixed indoor prompt, so Lyra receives no
   scene-specific information the baselines lack. The VLM-caption variant is reported as an
   ablation.

---

## 6. SPOC adaptation

Every baseline in `RESULTS.md` is SPOC-finetuned, so a zero-shot Lyra row would be pessimistic.

`data/all_rerendered_root/train` **is present in this tree** (822 GB, 49,346 episodes, 4,691
houses) — the corpus `dfot_finetune_spoc.ckpt` was tuned on. Adapting Lyra on it removes the
train-vs-val corpus asymmetry that `SPMEM.md` §10.2 had to document as a known limitation.

- **Coverage: the full train split, unfiltered.** Drawn from all **31,428** episodes with
  ≥81 frames, including the **330** that lie in 3D-CORE houses — matching what
  `dfot_finetune_spoc.ckpt` was trained on. `build_lyra_train_clips.py --allow-contaminated`
  selects this; the contamination guard is retained in the script and is what the zero-shot
  and ablation corpora would use. See fairness invariant 4b for the consequence.
- **Clip length.** Lyra's `TRAINING.md` describes >1000-frame web video, but the dataloader
  takes a configurable `sample_n_frames` and pads short clips. **65.4%** of SPOC train episodes
  have ≥81 frames (~32,000), so a one-chunk corpus is plentiful; 31.7% have ≥161.
- **No authoring trick needed.** SpMem had to fabricate 49 copies of the observed frame to
  reproduce the eval protocol (`SPMEM.md` §10.3). For Lyra a single 81-frame chunk *already*
  conditions on only the first frame, which is exactly the 3D-CORE protocol. SpMem's converted
  clips are therefore **not** reusable: wrong length (45), wrong format, and a duplication trick
  Lyra does not want.
- **Depth source: DA3, not GT.** At inference Lyra warps with DA3(+MoGe) depth estimated from
  the first frame. Training on GT metric depth would give train-time geometry that eval can
  never have. GT depth from `all_depths.npz` is the ablation.
- **Budget.** `TRAINING.md` cites ~5,000 iterations on **64 B200**. That does not fit here, so
  the plan is: gate on a single-scene overfit first, then a fixed wall-clock budget on 8× H100,
  reporting the iteration count reached and explicitly *not* claiming convergence against the
  reference recipe. LoRA is the fallback if full finetuning is unstable at this batch size
  (the inference path already supports `--lora_paths`).

Registration is a patch under `scripts/lyra/patches/` (duplicate `lyra2_sample_data` in
`config_dataverse.py`, override the dataset in `experiment.py`), since `third_party/lyra` is
gitignored.

---

## 7. Compute, disk and feasibility

Per-chunk cost is quoted by the README as ~9 min / 80 frames at 35 steps on one H100, or ~35 s
with the DMD 4-step LoRA. **These are the authors' figures, not ours** — the pilot in
[§9](#9-status) exists to replace them with measurements.

| Task | Chunks | Frames | Full 35-step | DMD 4-step |
|---|---:|---:|---:|---:|
| `obj_perm` | 473 | 161 | ~142 GPU-h | ~9 GPU-h |
| `room_comp` | 163 | 161 | ~49 GPU-h | ~3 GPU-h |
| `obj_comp` | ~2,320 | 81 | ~348 GPU-h | ~23 GPU-h |

Plan: full 35-step for `obj_perm` and `room_comp`. Before committing ~348 GPU-h to `obj_comp`,
run a measured 35-step-vs-DMD head-to-head on ~20 episodes and report both; fall back to DMD
only if the gap is inside run-to-run VLM noise, and to a **fixed subset shared by every method**
only as a last resort.

**Disk is the binding constraint**, not compute. `download_weights.sh` fetches ~83 GB of the
97 GB checkpoint repo: `recon/` (13.4 GB) is the 3DGS head, which the VGGT-lift row never calls,
and two of the three LoRAs are cosmetic. The script refuses to start without 20 GB of slack.

---

## 8. Measured facts

Everything here was verified against this checkout and this node.

### 8.1 Benchmark shape

| Task | Episodes | GT frames | Path |
|---|---:|---:|---|
| `obj_comp` | 232 | 10 | in-place rotation, 6°/step, ≤54° total, Δt ≤ 0.06 m |
| `room_comp` | 163 | 21 | cross-room: 6.6 m travelled, 330° turned |
| `obj_perm` | 473 | 61 | **full 360°** in-place spin, 6°/step, Δt ≤ 0.135 m |

`obj_comp` iterates ~10 steps per episode; the other two are single-step.

### 8.2 Conventions

- `path_c2w[0]` is the identity — the exported trajectory is already in the observed camera's
  frame, which is the frame Lyra expects. Asserted per step rather than assumed.
- Letterbox intrinsics: `K = [[187.2, 0, 416], [0, 184.8, 240], [0, 0, 1]]` at 480×832.
  Reprojection agreement with the 240² camera: **1.1e-13**. Principal point exactly at the
  canvas centre. Round-trip MAE **1.10** (bicubic 240→480→240).
- Keyframe landing, `obj_perm` at 161 frames:
  `key_indices [0, 6, 12, 24, 30, 42, 48, 60] → key_frames [0, 16, 32, 64, 80, 112, 128, 160]`,
  max pose error **5.7e-08**. Total yaw sweep **360.0°**.
- Lossless keyframe extraction verified against a synthetic frame-indexed video: all 8 frames
  recovered exactly at 240×240.
- The direction gate was validated *against itself*: fabricating generations from GT frames at
  the true indices scores 7–0 PASS, and at the mirrored indices 0–7 FAIL. The gate can detect a
  flipped handedness.

### 8.3 Depth, scale and the letterbox pad

Measured with Lyra's own DA3 (+MoGe) path on `obj_perm` episode
`5_2_house_index_2_obj_GarbageCan_2_3`, at 480×832 letterbox:

| quantity | value |
|---|---|
| DA3 median depth, content region | 2.650 |
| DA3 median depth, **pad** region | **1.007** |
| VGGT-SPOC median depth (metres) | 1.966 |
| scale ratio r = DA3 / VGGT | **1.348** |

Two conclusions. First, **Lyra's depth is not metric** (r ≈ 1.35 on this frame), confirming L5 —
`--pose_scale 1.0` plus per-episode alignment is mandatory for `room_comp`, and irrelevant for
the two rotation-only tasks. Second, the pad hallucination in L8 is real and substantial.

DA3 load takes ~103 s (cached afterwards); depth inference is ~1.7 s per frame.

### 8.4 Environment

- Node: **8× H100 80GB**, CUDA 12.8, 1.7 TB RAM, 208 cores — Lyra-2's tested configuration.
- The backbone is **Wan2.1-I2V-14B** under FSDP (`net: wan2pt1_14B_i2v_lyra2`,
  `use_mp_policy_fsdp=True`), with training restricted to `cam_encoder, buffer_encoder,
  self_attn, clean_patch_embeddings, patch_embedding`. Adaptation will not fit on one H100.
- `INSTALL.md` **does not work as written on this node**. Six fixes, all encoded in
  `scripts/lyra/setup_env.sh` and `node_env.sh`:
  1. `conda install cuda` needs `-c conda-forge`; otherwise the solver only sees `gxx_linux-64`
     from defaults (5.4/7.2/11.2/14.3/15.2), none matching the `gxx 13.3.0` from step 1. The
     host CUDA is not a substitute — it ships `nvcc` and headers but no dev libraries.
  2. conda's `activate-gcc_linux-64.sh` hook dies under `set -u` (`SYS_SYSROOT: unbound`).
  3. `~/.local/bin/pip` shadows the env's pip and installs into the system python. Use
     `python -m pip`, and set `PYTHONNOUSERSITE=1` — `~/.local/lib/python3.10/site-packages`
     holds packages with broken metadata that otherwise break the resolve.
  4. `CPATH` must include `$SITE/nvidia/nvtx/include`; the nvtx headers ship with torch's pip
     wheels, not with conda's cuda package. Without it transformer_engine fails on
     `nvtx3/nvToolsExt.h`.
  5. `transformer_engine[pytorch]` unpinned now resolves to 2.17.0, whose `ep.cpp` includes
     `torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp` — a path that only exists from
     torch 2.8. Pinned to **2.5.0**.
  6. `requirements.txt` is installed `--no-deps`, so hatchling arrives without `pathspec` et al.
     and the `--no-build-isolation` vipe/DA3 builds fail. Installed explicitly.
- The `[gs]` extra on `depth_anything_3` is **dropped**: it builds `gsplat` from git for 3DGS
  rendering, which the VGGT-lift row never calls (`infer_gs=False`).
- **DNS on this node fails intermittently** (`Temporary failure in name resolution` for both
  huggingface.co and github.com). Every network step is wrapped in a retry, and the checkpoint
  downloader was rewritten on curl with resume and a stall abort — `snapshot_download` has no
  per-socket timeout and silently parked at 17/83 GB and 0 B/s.

### 8.4 Adaptation corpus

- `data/all_rerendered_root/train`: 49,346 episodes, 4,691 houses, 822 GB. Per episode:
  `rgb_trajectory.mp4`, `all_poses.npz` (`poses (N,4,4)` c2w, `steps`), `all_depths.npz`
  (`depths (N,240,240)` float32 metric), `trajectory_metadata.json`.
- 3D-CORE spans 211 house ids; **42** overlap the train split → 4,649 clean houses, 48,856 clean
  episodes.
- Frame counts (800-episode sample): median 113, min 15, max 851. ≥81 frames: **65.4%**;
  ≥161: 31.7%.

---

## 9. Status

**Adaptation data path — verified against Lyra's own `Radym`/`DepthWarpDataset`**

A one-clip corpus built by `build_lyra_train_clips.py` loads back through the stock dataloader
with every convention intact:

| check | result |
|---|---|
| `video` | `(3, 81, 480, 832)` float32 in [-1, 1] |
| resolution after `Resize`+`CenterCrop` | 480×832 — the transform is the **identity** on pre-fitted clips |
| `intrinsics[0]` | `fx 187.2, fy 184.8, cx 416.0, cy 240.0` — the eval-time letterbox camera, un-restretched |
| `camera_w2c[0]` | identity, so the clip origin matches eval where `path_c2w[0] = I` |
| `depth` | all 81 planes bit-identical — the first-frame replication inference performs |
| `t5_chunk_embeddings` | `(1, 512, 4096)` |

Corpus census from the same run: **31,098 usable episodes** (490 episodes dropped as
contaminated across 210 3D-CORE house ids, 17,758 dropped for `< 81` frames). Storage came out
at **24 MB/clip**, not the 54 MB estimated.

**Single-scene overfit gate — PASSED**

Trained on exactly one SPOC clip and watched the sampler converge onto it
(`scripts/lyra/check_overfit.py`, scored by `scripts/lyra/score_overfit.py`).

| iter | align | PSNR |
|---:|---:|---:|
| 1 | 0.383 | 16.42 dB |
| 20 | 0.485 | 17.11 dB |
| 40 | 0.719 | 19.84 dB |
| 60 | **0.750** | **20.40 dB** |

Monotonic on both measures: **+0.367 align, +3.98 dB** in 60 iterations. Visually
(`outputs/lyra_train/overfit_progress_VALIDATED.png`) the sample goes from
undifferentiated fog at iteration 1 to the training scene's stone wall, orange
floor and wall-mounted TV by iteration 60 — and, importantly, **learns to respect
the letterbox**: at iteration 1 content bleeds across the full 832 px canvas, by
iteration 40 the grey side bars are reproduced. The model is picking up our
camera convention, not just texture statistics.

This gate covers the whole adaptation path at once: clip layout, pose and
intrinsics conventions, the DA3 depth channel, the T5 caption embeddings, the
trainable-module selection and the FSDP configuration.

Note the training loss is *not* a usable gate — it is evaluated at a randomly
sampled diffusion timestep each step and bounces between 0.011 and 0.056 with no
visible trend over the same window.

**Training configuration that works on this node**

- **4 GPUs, plain DP=4**, ~75–81 GB/GPU, ~35–48 s/iteration, 17.0 B parameters.
- **3 GPUs OOMs.** FSDP shards weights but not activations; with `batch_size=1`
  each rank still holds a full sample, so data parallelism alone does not buy
  activation headroom. The 4th rank helps only via extra optimizer-state
  sharding, and it is enough — the 3-GPU run missed by 374 MB.
- **Context parallelism is unavailable.** The sequence is 38246 tokens
  (= 2 × 13 × 1471). CP=2 leaves an odd 19123 per rank and transformer_engine
  asserts `Sequence length per GPU needs to be divisible by 2`; CP=4 fails the
  outer divisibility check. So CP cannot be used to cut activation memory here.
- `block_wise` selective activation checkpointing is already on by default.

**Done and verified**

- `CachedGenReplayModel` extracted; `SpMemReplayModel` shimmed onto it with no behaviour change;
  `Lyra2ReplayModel` added. Override set asserted.
- Three workspaces, three workspace configs, one world-model config, three `reasoning.sh` arms.
  All compose under Hydra; the config-level fairness gate passes for all three tasks.
- `build_lyra_trajectories.py` — exact keyframe landing, both fits, scale-mode classification.
  Verified on real `obj_perm` exports.
- `run_lyra_generation.py` — staging verified on real data; lossless keyframe extraction
  verified against a synthetic video.
- `validate_conventions.py` — gate A passes for both fits; gate C proven able to detect a
  mirrored convention.

**Not yet done**

- `lyra2` env build and the ~83 GB checkpoint download (in progress).
- The convention gate has **not** been run against the real model. Until it passes, no
  generated number means anything.
- No generation, no eval numbers, no locally reproduced DFoT-VGGT reference row.
- Adaptation corpus builder and training patch not written.

**Blockers**

- `GEMINI_API_KEY` and `OPENAI_API_KEY` are unset. `wm_baselines/agent/vlm/object_detection.py:17`
  raises at *import* time without the Gemini key, and `obj_comp` Recognition needs `gpt-5-mini`.
  Phases A/C run with a placeholder; `obj_comp` and `room_comp` metrics cannot be computed until
  real keys exist. **`obj_perm` is unblocked today** — geometric occupancy plus local
  SigLIP/LPIPS.
- Phase A0 is exported for a handful of `obj_perm` episodes only, and the directory is being
  rewritten by a concurrent SpMem job. Re-export for all three tasks once that settles.
- All 8 GPUs are currently occupied by `splat_belief` training runs (3 at ~66 GB, 5 at ~12 GB).

---

## 10. Convention gate — PASSED, and it measured the adaptation

Run 2026-07-29 on `obj_perm` episode `0_33_house_index_33_obj_DiningTable_3_0`
(360° in-place spin, 61 GT frames), 161 frames, 35 sampling steps.

**Gate A (letterbox/intrinsics):** PASS — reprojection error 1.1e-13, principal
point exactly centred, round-trip MAE 0.84.

**Gate B (identity trajectory):** PASS — similarity to the observed frame is
**1.000 on all 8 keyframes**. Told to hold still, the generator holds perfectly
still. This isolates and clears the letterbox, the intrinsics and the depth
conditioning.

**Gate C (handedness):** PASS. At keyframe 1 (36° of rotation, before drift sets
in) the generation matches the **true** GT index at **0.807** against **0.021**
at the mirrored index — a 40× margin. A mirrored convention would have inverted
that.

The first version of this gate reported FAIL. It was wrong: it voted on
true-vs-mirror at every keyframe, including ones where the generation had drifted
so far that both similarities were noise, and four such coin-flips outvoted the
two real matches. The vote now requires an actual match to count, and weights by
match strength. **Lesson: a gate that cannot distinguish "wrong" from "no signal"
will manufacture a wrong answer.**

### Adaptation measured on the same gate

Identical inputs, base checkpoint vs `iter_000001500`:

| keyframe | yaw | base | adapted | Δ |
|---:|---:|---:|---:|---:|
| 1 | 36° | 0.807 | 0.828 | +0.021 |
| 2 | 72° | 0.433 | 0.286 | −0.147 |
| 3 | 144° | −0.144 | −0.081 | +0.063 |
| 4 | 180° | −0.558 | −0.507 | +0.051 |
| 5 | 252° | 0.158 | 0.405 | +0.247 |
| 6 | 288° | 0.053 | 0.115 | +0.062 |
| 7 | **360°** | **0.037** | **0.495** | **+0.458** |
| | **mean** | **0.112** | **0.220** | **+0.108** |

**Adaptation nearly doubles fidelity to the true trajectory (1.96×), and improves
the 360° loop-closure keyframe by 13.4×.** That last row is the case Lyra-2's
spatial memory exists for — returning to a view after it has left the temporal
context — and it is the clearest evidence so far that adapting on SPOC transfers
to this domain.

### What it also shows: zero-shot quality on AI2-THOR is poor

4 of 8 keyframes match no GT frame at all. The model produces coherent indoor
scenes that are **not the scene it was conditioned on** — it invents a different
room once rotation exceeds ~70°. Adaptation reduces but does not eliminate this.

**This matters less for `obj_comp` than the numbers suggest.** The 360° spin is a
worst case; `obj_comp`'s path is **54° of rotation**, which lands between keyframe
1 (36°, similarity 0.828) and keyframe 2 (72°, 0.286) — the regime where the
generation still tracks the real scene. The obj_comp row should therefore be
substantially better than this stress test implies.

### Measured generation cost

**~350 s per 80-frame chunk at 35 sampling steps** on one H100 (351.9 and 344.9
s/it across two chunks) — faster than the README's ~9 min, but still 254 GPU-h
for the 2,589 obj_comp steps, i.e. ~64 h on 4 GPUs. DMD's 4-step sampling is what
makes the sweep feasible and its speed is the next thing to measure.

---

## 11. The geometry metrics were silently dead — upstream Gemini API change

Found 2026-07-30 while scoring the first full obj_comp sweep. **This affects every
generative baseline in this repo, not just Lyra-2, and it is why `RESULTS.md`'s
geometry columns do not reproduce on this node.**

### Symptom

Across 95 scored episodes: `metric_bev_iou` and `metric_iou_3d` were **exactly
0.0 in every one**, while SigLIP (0.759) and recognition (0.684) looked healthy
and chamfer looked merely bad (2.24 m).

### Chain of causation

1. As of 2026-07, `gemini-2.5-flash` no longer returns a segmentation mask as a
   base64 PNG data URI. It returns a codebook token sequence:
   `"mask": "<start_of_mask><seg_93><seg_14><seg_20>..."`. Verified directly
   against the API: `has data:image: False`, `seg_tok: True`.
2. `supervision 0.29.1`'s `Detections.from_vlm(VLM.GOOGLE_GEMINI_2_5, ...)` still
   expects the PNG. It finds no payload and returns an **all-zero mask** — while
   parsing `box_2d` correctly. **Nothing raises.** The call reports
   `Object 'sofa' detected by VLM`, `n=1`, `mask_none=False`, `mask.sum()==0`.
3. `_masked_depth_to_world_pcd` intersects that empty mask with a *perfectly
   valid* depth map and returns an empty point cloud. Instrumented:
   `depth(240,240) finite=57600 min=0.73 max=11.38 | mask true=0 | valid=0`.
4. So `rendered_bbox_3d` is None and both IoUs take the `0.0` guard branch, and
   `metric_chamfer` silently substitutes `default_chamfer_from_gt`. **The 2.24 m
   chamfer was never a measurement — it was the default penalty.**

Tally over the sweep: **299 detections, 299 empty point clouds, 0 centres.**

### It is not a Lyra-2 problem

A DFoT-VGGT control on the same episode reproduced it exactly: 4 detections,
4 empty point clouds, 0 centres. Two false leads were eliminated first — VGGT's
depth scale (`s_depth` 0.38-0.43, scaled depth median 1.2-2.2 m, `frac <= 1e-6`
= 0.0000, i.e. the depth was always fine) and the letterbox unpad (the cached
keyframes are correctly cropped 240x240 with no residual pad bars).

**Plan invariant 6 — "reproduce the DFoT-VGGT row locally before comparing" — is
the only reason this was caught rather than shipped as a Lyra-2 result.**

### No clean restoration exists

* `gemini-2.0-flash` and `gemini-2.5-flash-lite`: **404** for this key.
* Prompting explicitly for a base64 PNG: still returns `<seg_>` tokens.
* The repo's own `_extract_mask_seeded` is **dead code** — nothing calls it, and
  `_calculate_rendered_metrics` accepts a `seed=` argument it never uses.

### What we do instead, and what it costs

`_repair_empty_masks_from_boxes` (in `wm_baselines/agent/vlm/object_detection.py`)
fills an all-zero mask from its `box_2d` rectangle, **opt-in via
`WM_MASK_FROM_BOX=1`**. Opt-in because it changes what the metric means, and it
must be enabled for **every row in a comparison or none**.

A box is looser than an instance mask: it admits background pixels at other
depths and inflates the object's 3D extent. So:

> **The geometry columns (BEV IoU, 3D IoU, Chamfer) produced under
> `WM_MASK_FROM_BOX=1` are NOT comparable to the published `RESULTS.md` rows.**
> They are valid only between rows scored the same way. SigLIP and Recognition
> are unaffected, because they read the RGB crop and never touch the mask.

This makes a locally-run DFoT-VGGT reference row **mandatory** rather than
optional, reversing the earlier decision to skip it: without it there is no valid
comparison partner for the Lyra-2 row at all.

Sanity check after the fix, episode `110_30_Sofa|2|0`, all 10 steps now scoring:
BEV IoU 0.23-0.48, 3D IoU 0.22-0.34, chamfer **0.084-0.24** (real, replacing the
2.24 default), SigLIP up to 0.992. Same regime as the published DFoT row
(0.372 / 0.242 / 0.189 at visibility 0.95), which is the expected order of
magnitude.

---

## 12. The `>0.3` episode filter is a no-op — and it decides the conclusion

`scripts/calculate_metrics/obj_comp_metrics.py::_discover_metric_files` has a
docstring promising it keeps *"only ... episodes whose **last** metrics file has
both `metric_bev_iou` and `metric_iou_3d` > 0.3"*, and the body carries the
comment `# Must have both metrics and both strictly > 0.3`. The code does this:

```python
bev   = data.get("metric_bev_iou", None)
iou3d = data.get("metric_iou_3d", None)
if bev is None or iou3d is None:
    continue
try:
    bev_val = float(bev); iou3d_val = float(iou3d)
except (TypeError, ValueError):
    continue
files.extend(metrics_files)      # <- no comparison to 0.3 ever happens
```

`bev_val` and `iou3d_val` are bound and never used. **Every episode with
parseable metrics is included.** Measured on the Lyra-2 row: the script reports
**232** episodes "Included"; only **16** actually clear >0.3 on their final step.

A second, independent discrepancy in the same function: it picks the "last"
metrics file with `sorted(glob(...))`, which is **lexicographic**, so
`metrics_10.json` sorts before `metrics_2.json`. For the 17 episodes here with
more than 10 steps, the "last" file is not the final step.

### Why this is not a footnote

The two populations are not comparable, and the filtered one is by construction
the subset where the model already succeeded:

| variant | eps | vis | BEV IoU | 3D IoU | Chamfer | SigLIP | Recog |
|---|---:|---:|---:|---:|---:|---:|---:|
| no filter | 232 | 0.95 | 0.205 | 0.103 | 0.205 | 0.775 | 0.678 |
| **>0.3 filter** | **16** | 0.95 | **0.556** | **0.374** | **0.059** | **0.955** | **0.864** |
| *DFoT-VGGT published* | ? | 0.95 | *0.372* | *0.242* | *0.189* | *0.857* | *0.838* |

**Unfiltered, Lyra-2 is below the published DFoT row. Filtered, it beats it on
every metric.** Which variant produced `RESULTS.md` is not knowable from this
code, because the filter that would distinguish them does not run.

Consequence: **no comparison against the published row is defensible**, on either
protocol. `scripts/lyra/binned_table.py` prints both variants side by side rather
than silently choosing, and the locally-run DFoT-VGGT reference row — scored with
the same code, same seed 4242, same 232 episodes, same `WM_MASK_FROM_BOX=1` — is
the only valid comparison partner.

## 13. Other pre-existing defects found while scoring

Both are in inherited code and hit every row, and both are fixed symmetrically
(Lyra-2 *and* DFoT-VGGT workspaces) so retention rules stay identical:

1. **`UnboundLocalError` kills a whole shard.** The per-episode
   `except: continue` calls `self.save(ep_save_path)`, but `ep_save_path` is
   assigned only *after* `env_interface.reset()` and `agent.reset()`. An AI2-THOR
   `CreateHouse` timeout in `reset()` therefore makes the handler itself raise,
   which escapes the per-episode `try` and terminates the run. Observed: one
   shard lost its remaining ~30 episodes. Fixed by pre-binding
   `ep_save_path = None` (already a supported value for `save()`).

2. **Zero-size GT crop crashes the save path.** `_step_assets_save` →
   `to_pil(gt_bbox_image)` → `np.nanmax` on an empty array raises
   `ValueError: zero-size array to reduction operation fmax`. Episode
   `96_27_ObjaSock|5|35` hits this reproducibly and cannot complete, so it is
   dropped from both rows (231/232 scored). Not fixed — it is in the
   visualisation path, downstream of the metrics, and dropping it symmetrically
   is cleaner than editing shared save code.

3. **`make_comparison_table.py` reported "1 episode retained"** because
   `obj_comp_metrics.py` fills `episode_id` from the wrong path component — it is
   the literal string `"trace"` on every row. Now derived from the metrics path.

## 14. Operational notes

* **GPUs 0/1/2 wedge in AI2-THOR init on this node** — three shards sat 54
  minutes without starting an episode while GPUs 4-7 ran normally. The same GPUs
  misbehaved during the Phase A0 export (one shard timed out in `CreateHouse`).
  Use **4-7** for rollouts.
* **Orphaned renderers starve new ones.** `thor-CloudRendering` survives its
  parent python and re-parents to init; 11 orphans from killed runs blocked new
  `CreateHouse` calls. `run_eval_row.sh` reaps them before each pass, and shard
  launches are staggered 25 s (5 s was not enough).
* Eval throughput with the above: **~5 episodes/min across 7 shards**, so the
  full 232-episode Lyra-2 row scores in well under an hour once it is not
  fighting itself.
