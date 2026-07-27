# SpMem on 3D-CORE — Design Doc

Design for adding [SpMem](https://github.com/spmem/spmem) ("Video World Models with Long-term
Spatial Memory", NeurIPS 2025) as a generative-scene-reconstruction baseline on the 3D-CORE
benchmark, comparable to the rows in [RESULTS.md](RESULTS.md).

**Status:** in progress. Pipeline implemented; see [§10 Measured facts and decisions](#10-measured-facts-and-decisions)
for what has been verified against the real data and which choices were made as a result.

1. [What 3D-CORE requires of a world model](#1-what-3d-core-requires-of-a-world-model)
2. [What SpMem is](#2-what-spmem-is)
3. [Mismatches and resolutions](#3-mismatches-and-resolutions)
4. [Proposed design](#4-proposed-design)
5. [Fairness protocol](#5-fairness-protocol)
6. [Compute cost and feasibility](#6-compute-cost-and-feasibility)
7. [Prerequisites](#7-prerequisites)
8. [Implementation order](#8-implementation-order)
9. [Open questions and risks](#9-open-questions-and-risks)

---

## 1. What 3D-CORE requires of a world model

3D-CORE has three tasks — object completion (`obj_comp`), room completion (`room_comp`), and object
permanence (`obj_perm`) — driven by `wm_baselines/workspace/{obj_comp,room_comp,obj_perm}/`.

### 1.1 The loop is open-loop

Observations and camera paths come from pre-recorded episodes under `data/3d-core/*`. The world
model's output never affects which observation comes next; the only environment interaction is a
`TeleportFull` used to compute ground truth
(`spoc_obj_completion_task_manager.py:303`). This is what makes the two-phase execution in
[§4.2](#42-two-phase-execution) possible.

### 1.2 The interface

Each reasoning agent (`wm_baselines/agent/{obj_comp,room_comp,obj_perm}_reasoning_agent.py`) calls
exactly three world-model methods:

```python
world_model.reset()
assets = world_model.update_observation(obs, force_update)
(key_output, full_output, colored_pcd), exe_time = world_model._imagine_along_path(
    imagine_poses=<remaining GT poses>,
    return_full_video=True,
    return_colored_pcd=True,
    query_label=<target object / room name>,
)
```

- `obs` = `{"rgb": (240,240,3) uint8, "depth": (240,240) float m, "pose": (4,4) c2w, "semantic": ...}`.
  `pose` is in AI2-THOR world coordinates, OpenCV convention after
  `SpocObjCompletionTaskManager._convert_pose` (`spoc_obj_completion_task_manager.py:224`).
- `imagine_poses` = every remaining GT pose from the current step to the end of the episode
  (`spoc_obj_completion_task_manager.py:73`).
- `key_output` is a `RenderOutput` dataclass (`wm_baselines/utils/data_classes.py`) with
  `rgb`, `depth`, `semantic`, `pose` lists.
- `_imagine_along_path` is wrapped in `@with_timing`, so it returns `(result, elapsed_seconds)`.

### 1.3 What is actually consumed

| Task | Consumed assets | Reference |
|---|---|---|
| `obj_comp` | `key_output.rgb[-1]`, `key_output.depth[-1]` | `spoc_obj_completion_task_manager.py:380` |
| `room_comp` | `key_output.rgb[-1]`, `colored_pcd` | `spoc_room_completion_task_manager.py:343` |
| `obj_perm` | `key_output.rgb[-1]`, `colored_pcd` | `spoc_obj_permanence_task_manager.py:445` |

`export_scene` is optional — the agents fall back to writing the plain Open3D cloud when a world
model inherits the `BaseWorldModel` stub (`obj_comp_reasoning_agent.py:181`).

Frame conventions for the consumed assets:

- `key_output.depth[-1]` is back-projected with the **GT** `camera.intrinsics` and the **GT** final
  pose (`spoc_obj_completion_task_manager.py:502`), so the imagined depth must be **metric** and
  aligned to the 240×240 intrinsics (`fx=93.6, fy=92.4, cx=cy=120`, from
  `wm_baselines/config/spoc_obj_completion_dfot_vggt_workspace.yaml`).
- `colored_pcd` is integrated into an `OccupancyMap` at identity pose
  (`spoc_room_completion_task_manager.py:347`) and compared against a GT map built relative to
  `imagination_poses[0]`. So the cloud must be expressed in the **first imagination pose's frame** —
  the same convention `DFoTVGGTModel` produces ("first VGGT frame coords").

### 1.4 Two non-obvious behaviours

**`reset()` runs before every `update_observation`.** See `obj_comp_reasoning_agent.py:40`. Each
step therefore wipes the model's history, and `DFoTVGGTModel` imagines from a **single observed
RGB frame**. That is the baselines' information budget.

**`room_comp` and `obj_perm` are single-step.** Both set `self.done = True` after one
`get_observation` (`spoc_room_completion_task_manager.py:84`,
`spoc_obj_permanence_task_manager.py:127`), and `room_comp` asserts `_current_step <= 1`. Only
`obj_comp` iterates, running until visibility reaches 1.0 or `max_steps = oracle_length`.

### 1.5 The published table

The 3D-CORE table in [RESULTS.md](RESULTS.md) is the **object-completion** task. Its columns map to
the metric keys written by `ObjCompletionReasoningAgent.calculate_metrics`:

| RESULTS.md column | Metric key |
|---|---|
| BEV IoU | `metric_bev_iou` |
| 3D IoU | `metric_iou_3d` |
| Chamfer | `metric_chamfer` |
| SigLIP | `siglip_similarity` |
| Recognition | `vlm_obj_recognition` |

The `Visibility` rows (0.05 / 0.55 / 0.95) are bins 0, 5 and 9 of the default 10 equal-width
visibility bins produced by `scripts/calculate_metrics/obj_comp_metrics.py`.

`room_comp` and `obj_perm` have their own metric scripts (occupancy mIoU / coverage, plus furniture
precision/recall/F1 for `room_comp`) but no published row; they are secondary targets here.

---

## 2. What SpMem is

From `infer_stream.py` in the SpMem repo, one generation chunk is:

1. **Depth + pose** — Depth-Anything-3 (`DA3NESTED-GIANT-LARGE`) over the input frames.
2. **Spatial memory** — TSDF fusion of the RGB-D frames into a coloured point cloud
   (`SpatialMemoryCache`, `tsdf/demo_da3.py:run_tsdf_fusion`).
3. **Tracking maps** — PyTorch3D point-cloud render of that cloud along the query camera
   trajectory (`render_tracking_maps_from_cache`).
4. **Reference retrieval** — up to `ref_frames` past frames chosen by greedy frustum-overlap
   coverage of the query trajectory (`select_keyframe_indices`).
5. **Generation** — CogVideoX-5B I2V variant (`CogVideoXTransformer3DModelTrackingRef`) producing
   **49 frames at 480×720**, conditioned on 5 history frames + tracking maps + reference frames +
   a Qwen2.5-VL caption. 50 denoising steps, dynamic CFG, guidance 6.0.
6. **Memory update** — re-run DA3 over the accumulated video and rebuild the TSDF cache.

Checkpoint `ysmikey/spmem_ckpt` is a full diffusers pipeline (VAE + T5 text encoder + transformer,
4 shards).

---

## 3. Mismatches and resolutions

| # | Mismatch | Resolution |
|---|---|---|
| M1 | **Dependency conflict.** SpMem pins `torch==2.7.1+cu126`, `diffusers==0.32.0`, `transformers==4.51.3`, `pytorch3d==0.7.9`, `flash_attn`. The `3d-belief` env has torch 2.10.0+cu128, diffusers 0.36.0, transformers 4.49.0, no pytorch3d. | Separate `spmem` conda env + two-phase execution ([§4.2](#42-two-phase-execution)) — the pattern already used for Gen3C ([GEN3C.md](GEN3C.md)). |
| M2 | **SpMem emits RGB only.** `obj_comp` needs metric depth; `room_comp`/`obj_perm` need a point cloud. | Lift the generated frames with the same SPOC-finetuned VGGT the baselines use, by reusing `DFoTVGGTModel._imagine_along_path` unchanged. |
| M3 | **Arbitrary world scale.** DA3's reconstruction is up to an unknown similarity transform; benchmark poses are metric AI2-THOR. | Do not use DA3 for pose. Build the memory directly from the observed frame's depth + its GT pose, so query poses are already in the memory's frame and no sim3 alignment is needed. |
| M4 | **Resolution / FOV.** Benchmark is 240×240 at ≈104° FOV; SpMem trains at 480×720 on natural-FOV web video. | Letterbox the 240² frame into the central 480×480 of a 480×720 canvas and scale `fx,fy` by 2. The PyTorch3D renderer hardcodes the principal point to `(W/2, H/2)` (`tsdf/demo_da3.py:188`), which is exactly correct for a centred pad. Ablate against anisotropic resize. |
| M5 | **49 frames vs 8 keyframes.** Baselines lift 8 generated keyframes through VGGT. | Subsample the 49 generated frames at the 8 keyframe poses chosen by `_downsample_key_frame_indices` before the VGGT lift, so the lift sees the same number of views. |
| M6 | **Cond-frame constraint.** SpMem requires `(cond_frames - 1) % 4 == 0` and the harness supplies one observed frame. | Replicate the single observation 5× as the conditioning frames, and set `cam_c2w_chunk[0:5]` to the current pose (static) with `[5:49]` the resampled imagination path. |
| M7 | **Text prompt.** SpMem conditions on a Qwen2.5-VL caption; the baselines have no text input. | Caption once per episode from the observed frame and reuse across steps. Record the captions; consider a fixed indoor prompt as an ablation. |

---

## 4. Proposed design

### 4.1 `SpMemVGGTModel` — subclass `DFoTVGGTModel`, override one method

`DFoTVGGTModel._imagine_along_path` (`wm_baselines/world_model/dfot_vggt_model.py:707-828`) already
performs keyframe selection → generation → VGGT depth lift → intrinsics-based depth rescale →
`RenderOutput` packing → coloured point cloud. The **only** method that produces pixels is
`_predict_key_video_autoregressive` (line 596).

Overriding just that method means SpMem and DFoT differ *only* in the video generator, with a
bit-identical geometry pipeline downstream. That is the strongest fairness property available.

```python
class SpMemVGGTModel(DFoTVGGTModel):
    def _build_dfot_model(self):        # replaced by SpMem pipeline construction
        ...
    def _predict_key_video_autoregressive(self, key_frame_poses, intrinsics_flat) -> Tensor:
        # 1. build memory cloud from self.current_rgb + observed depth at self.current_pose
        # 2. resample key_frame_poses -> 49-pose chunk (first 5 = current pose)
        # 3. render tracking maps (pytorch3d) at 480x720 with letterboxed intrinsics
        # 4. CogVideoX chunk generation
        # 5. subsample 49 -> len(key_frame_poses), unletterbox to 240x240
        # returns (1, T, 3, H, W) in [0, 1], matching the DFoT contract
```

Everything after this call — the VGGT pass, `_depth_scale_from_intrinsics`, `_make_pcd_from_pointmap`,
`RenderOutput` — is inherited unchanged.

### 4.2 Two-phase execution

Because 3D-CORE is open-loop ([§1.1](#11-the-loop-is-open-loop)), generation and evaluation can be
split across the two conda environments:

**Phase A** — `spmem` env, no AI2-THOR. `scripts/spmem/run_spmem_imaginations.py` walks episodes and
steps directly from `data/3d-core/<task>/`, reproduces the harness's pose bookkeeping (reverse
ordering, `_extract_key_poses`, relative-to-current transform), runs memory build + tracking render +
CogVideoX, and caches the generated keyframe RGBs:

```
outputs/spmem_cache/<task>/<episode_name>/step_<t>/keyframe_<i>.png
outputs/spmem_cache/<task>/<episode_name>/step_<t>/meta.json   # poses, caption, timings, seed
```

**Phase B** — `3d-belief` env. `SpMemReplayModel(DFoTVGGTModel)` overrides
`_predict_key_video_autoregressive` to load the cached PNGs instead of running a generator, then the
unmodified workspace / agent / task manager / metric code runs as usual.

Benefits: no dependency conflict, Phase A shards trivially across GPUs, Phase A is resumable, and the
metric path is provably identical to the DFoT-VGGT row.

A single-process variant (persistent SpMem subprocess speaking over a pipe) is only necessary for the
closed-loop object-navigation task — out of scope here.

### 4.3 Files to add

```
third_party/spmem/                                          # submodule (recursive: Depth-Anything-3)
wm_baselines/world_model/spmem_vggt_model.py                # SpMemVGGTModel, SpMemReplayModel
wm_baselines/config/agent/world_model/spmem_vggt_model.yaml
wm_baselines/config/spoc_obj_completion_spmem_vggt_workspace.yaml
wm_baselines/config/spoc_room_completion_spmem_vggt_workspace.yaml
wm_baselines/config/spoc_obj_permanence_spmem_vggt_workspace.yaml
wm_baselines/workspace/obj_comp/spoc_obj_completion_spmem_vggt_workspace.py
wm_baselines/workspace/room_comp/spoc_room_completion_spmem_vggt_workspace.py
wm_baselines/workspace/obj_perm/spoc_obj_permanence_spmem_vggt_workspace.py
scripts/spmem/run_spmem_imaginations.py                     # Phase A driver (runs under `spmem` env)
```

Edits: three `case` arms in `scripts/rollouts/reasoning.sh`, and `paths.yaml` entries for
`checkpoints.spmem`, `repos.spmem`.

The workspace `.py` files are copies of the DFoT-VGGT ones with only the class name changed — Hydra
resolves the config by `pathlib.Path(__file__).stem`
(`spoc_obj_completion_dfot_vggt_workspace.py:101`), so the filename carries the config binding.

### 4.4 Configuration

`spmem_vggt_model.yaml` mirrors `dfot_vggt_model.yaml`, replacing the DFoT keys:

| Key | Purpose |
|---|---|
| `spmem_repo_path` | `third_party/spmem` |
| `spmem_model_path` / `spmem_checkpoint_path` | `ckpt/spmem_ckpt` |
| `qwen_path` | `ckpt/Qwen2.5-VL-7B-Instruct` |
| `vggt_model_checkpoint` | `${paths.checkpoints.vggt}` — unchanged from DFoT-VGGT |
| `num_inference_steps` | 50 (reducible; see [§6](#6-compute-cost-and-feasibility)) |
| `gen_height` / `gen_width` | 480 / 720 |
| `letterbox` | `pad` \| `stretch` |
| `cond_frames` / `ref_frames` / `num_frames` | 5 / 10 / 49 |
| `memory_depth_source` | `vggt` \| `da3` \| `gt` |
| `history_mode` | `single` \| `full` |
| `cache_dir` | Phase A output root, read by `SpMemReplayModel` |

`obs_occupancy` / `belief_occupancy` / `adjacent_angle` / `adjacent_distance` are copied verbatim from
`dfot_vggt_model.yaml` so occupancy thresholds match the baseline.

---

## 5. Fairness protocol

### 5.1 Finetune on SPOC

Every generative baseline in [RESULTS.md](RESULTS.md) is SPOC-finetuned: `dfot_finetune_spoc.ckpt`,
`nwm_finetune_spoc.pth.tar`, and `vggt_spoc.pt` (`wm_baselines/config/paths.yaml`). A zero-shot
SpMem is therefore **not** a fair comparison — it is a pessimistic one.

Plan: report `SpMem-VGGT (zero-shot)` first, then finetune with SpMem's own recipe
(`training/cogvideox_image_to_video_sft_ref.py`, 8 GPUs, 8k steps, lr 1e-5, cosine-with-restarts,
49×480×720, `--trainable_modules transformer_blocks_copy initial_combine_linear combine_linears
perceiver_cross_attention ref_patch_embed`) on SPOC trajectories rendered into SpMem's
video/tracking/caption format. The finetuned model is the headline row.

### 5.2 Report both context budgets

The harness gives baselines one observed frame ([§1.4](#14-two-non-obvious-behaviours)). Restricting
SpMem to one frame is apples-to-apples but removes its entire premise. Report both, clearly labelled:

| Row | `history_mode` | Meaning |
|---|---|---|
| `SpMem-VGGT` | `single` | One observed frame, replicated 5×. Directly comparable to DFoT-VGGT / NWM-VGGT. |
| `SpMem-VGGT (full history)` | `full` | Memory accumulated over `observations[0..t]`. Upper bound; not comparable to the other rows. |

### 5.3 Reuse the metric scripts verbatim, and report the episode count

`scripts/calculate_metrics/obj_comp_metrics.py:63-106` silently drops any episode whose **last**
metrics file does not have both `metric_bev_iou > 0.3` **and** `metric_iou_3d > 0.3`. This filter is
per-model, so the DFoT-VGGT row and a SpMem row are averaged over **different episode subsets**.

Consequences:

- Run the same script unmodified for SpMem — do not reimplement the aggregation.
- Report the number of retained episodes alongside every row, so a difference in subset size is
  visible rather than hidden.
- Consider an additional unfiltered table as a supplementary result.

### 5.4 Reproduce the DFoT-VGGT row locally

Do not compare SpMem numbers against the published DFoT-VGGT numbers directly. Two VLMs sit inside
the metric path — Gemini-2.5-Flash for segmentation
(`wm_baselines/agent/vlm/object_detection.py:28`) and `gpt-5-mini` for the recognition score
(`vlm_model_name` in the workspace config) — and RESULTS.md itself notes run-to-run variance.

There is also a seed discrepancy to resolve: RESULTS.md states seed 4242, but
`scripts/rollouts/reasoning.sh` defaults to `SEED=42` and `scripts/rollouts/object_searching.sh`
hardcodes `+seed=42`. Fix the seed explicitly and use the same value for every row.

### 5.5 Also report SpMem's native configuration

`SpMem-DA3` (DA3 for both the memory cloud and the depth lift) shows SpMem as its authors built it,
rather than only through a VGGT lens. It is not comparable to the `-VGGT` rows but belongs in the
table as a diagnostic.

### 5.6 Hold everything else constant

Same episodes, same seed, same `imagine_poses`, same keyframe policy (`num_key_frames=8`,
`adjacent_angle=30°`, `adjacent_distance=1.0 m`), same VLMs, same occupancy parameters, same
`obj_comp_metrics.py` invocation.

---

## 6. Compute cost and feasibility

This is the main practical risk.

- **Per chunk:** CogVideoX-5B, 49 frames @ 480×720, 50 steps, bf16 with VAE tiling/slicing on an
  L40S (46 GB) — estimated 6–12 min. VGGT lift (~1 s) and PyTorch3D render (~seconds) are negligible.
- **`room_comp` / `obj_perm`:** one chunk per episode. Cheap.
- **`obj_comp`:** one chunk **per step**, ~`oracle_length` steps per episode. This dominates.

Mitigations, in the order I would apply them:

1. Benchmark one episode end-to-end before launching any sweep. The per-chunk time and the
   episode/step counts in `data/3d-core/object_completion` are currently unmeasured.
2. Reduce `num_inference_steps` 50 → 25 with the DPM++ scheduler; ablate on one episode.
3. Consider 480×480 instead of 480×720 (fewer tokens, and the padded region carries no signal from
   a single-frame memory anyway).
4. Caption once per episode rather than per step, and unload Qwen before building the pipeline.
5. Shard episodes across GPUs in Phase A; the cache layout makes this embarrassingly parallel.

If `obj_comp` still exceeds budget, the honest fallback is a **fixed episode subset used for every
method**, stated explicitly in the results table — not a reduced subset for SpMem alone.

---

## 7. Prerequisites

Not yet satisfied in this checkout:

- **Episode data.** `data/` currently holds only `2023_07_28` and `houses_2023_07_28`. Need
  `data/3d-core/` (and `data/spoc_trajectories_val` if the nav task is ever added) per the
  [Data & Checkpoints](README.md#data--checkpoints) section.
- **Checkpoints.** `checkpoints/` does not exist. `vggt_spoc.pt` is required for any `-VGGT` variant;
  `dfot_finetune_spoc.ckpt` is required to reproduce the reference row per [§5.4](#54-reproduce-the-dfot-vggt-row-locally).
- **SpMem weights.** `ysmikey/spmem_ckpt` (tens of GB), `Qwen/Qwen2.5-VL-7B-Instruct` (~16 GB),
  `depth-anything/DA3NESTED-GIANT-LARGE`.
- **`spmem` conda env** (python 3.10, SpMem `requirements.txt`, PyTorch3D from source,
  `Depth-Anything-3` installed with `pip install -e .`).
- **API keys.** `GEMINI_API_KEY`, `OPENAI_API_KEY`.
- **Headless AI2-THOR** working for Phase B.

---

## 8. Implementation order

1. **Submodule + env.** Add `third_party/spmem`, create the `spmem` env, verify `bash run_demo.sh`
   reproduces an example.
2. **Convention check (do this before anything else).** Render the observed frame's own point cloud
   from its own pose through `render_tracking_maps_from_cache` and confirm it reproduces the source
   RGB. This validates that `convert_extrinsics_pytorch3d` (`tsdf/demo_da3.py:73`) agrees with the
   benchmark's OpenCV c2w convention. A silent convention mismatch would corrupt every downstream
   number while still producing plausible-looking output.
3. **Letterbox check.** Verify the padded 480×720 tracking map reprojects to the correct 240×240 crop.
4. **Phase A driver** for a single `obj_comp` episode; record wall-clock per chunk.
5. **`SpMemReplayModel` + configs + workspaces**; run Phase B on that one episode and confirm the
   trace layout matches a DFoT-VGGT trace file-for-file.
6. **Reproduce the DFoT-VGGT row** on the full `obj_comp` set with a fixed seed.
7. **Zero-shot SpMem-VGGT** on the same set; run `obj_comp_metrics.py`; compare.
8. **`room_comp` / `obj_perm`** (cheap — one chunk per episode).
9. **SPOC finetune** per [§5.1](#51-finetune-on-spoc), then re-run 7 and 8.
10. **Ablations:** `history_mode=full`, `SpMem-DA3`, letterbox vs stretch, 25 vs 50 steps.

---

## 9. Open questions and risks

| Risk | Impact | Mitigation |
|---|---|---|
| PyTorch3D / benchmark pose-convention mismatch | Silently wrong tracking maps → plausible but meaningless outputs | Step 2 above, before any other work |
| CogVideoX quality collapse on 104°-FOV synthetic renders | Zero-shot row is uninformative | Expected; this is precisely why [§5.1](#51-finetune-on-spoc) matters. Inspect generations visually before trusting metrics |
| `obj_comp` compute exceeds budget | Cannot produce the headline row | [§6](#6-compute-cost-and-feasibility); fixed shared subset as last resort |
| Metric-script episode filter changes the subset | Rows not strictly comparable | Report retained-episode counts; supplementary unfiltered table |
| VLM nondeterminism | Run-to-run drift on Recognition / SigLIP | Reproduce the baseline locally; consider repeated runs with reported variance |
| Seed discrepancy (4242 in RESULTS.md vs 42 in the rollout scripts) | Published numbers may not be reproducible as-is | Resolve before the reference run; document the value used |
| SpMem's own `infer_stream.py` mixes user poses and DA3 poses when rebuilding the cache (`infer_stream.py:1119-1139`) | Only affects `history_mode=full` | Use metric GT poses consistently; do not inherit that behaviour |

---

## 10. Measured facts and decisions

Everything below was verified against the real data/cluster rather than assumed.
It supersedes estimates made earlier in this document.

### 10.1 Benchmark size and shape

| Task | Episodes | Steps/episode | SpMem chunks |
|---|---:|---:|---:|
| `obj_comp` | 232 | ~10 (until visibility 1.0, capped at `oracle_length`) | ~2,320 |
| `room_comp` | 163 | 1 (`done=True` after one observation) | 163 |
| `obj_perm` | 473 | 1 | 473 |

`obj_comp` dominates cost; the other two are one chunk per episode.

**The `obj_comp` imagination path is a pure in-place rotation.** Episode metadata
reports `task_type: visibility-rotation-trajectory`, `deg_step: 6`, constant
`positions`, and ~10 frames — i.e. ≤54° of yaw with no translation. Keyframe
selection at the baseline's 30° threshold therefore collapses the path to **three
distinct poses** (0°, ~36°, ~54°) plus 5 padding repeats, and the scored frame
(`imagine_rgb[-1]`) is the view after ~54° of rotation. Verified on
`0_0_Bed|4|0`: `key_indices = [0 6 9 9 9 9 9 9]`, translations ≤ 0.06 m.

Consequence: the task is well inside SpMem's camera-control range (its own demo
uses 0.5°/frame), and a 49-frame chunk covers the path at ~1.2°/frame.

### 10.2 Contamination — and why the adaptation corpus was chosen

3D-CORE spans **210 unique houses**. `data/spoc_trajectories_val` spans 135, of
which **66 overlap 3D-CORE**. Adapting on the val trajectories wholesale would
train on evaluation houses.

Decisions:

1. `build_spoc_clips.py` refuses any house appearing in 3D-CORE, and asserts
   disjointness after building. `--allow-contaminated` exists only to make the
   guard explicit; it is never used for reported numbers.
2. **Adaptation corpus = the SPOC re-rendered *train* split**
   (`data/all_rerendered_root/train`), which *is* present on the current node:
   **49,346 episodes over 4,691 houses**, of which only **42 houses appear in
   3D-CORE** and are excluded. This moves SpMem off the *val* trajectories and
   onto the same split the baseline is believed to have used, which removes the
   train-vs-val mismatch described in earlier revisions of this section.

   **But do not claim the corpora are identical.** `dfot_finetune_spoc.ckpt` is a
   downloaded artifact (`SCAI-JHU/3d-belief` on HF, wired in via `paths.yaml`);
   there is **no DFoT finetuning script or config anywhere in this repo**, so its
   recipe is not verifiable here. "DFoT was tuned on the full train split" is an
   inherited assertion, not a checked fact. What differs for certain:

   | | DFoT | SpMem (this run) |
   |---|---|---|
   | episodes used | unknown (presumed all 49,346) | 2,000 sampled, seed 4242 |
   | 3D-CORE houses | exclusion status unknown | 42 excluded |
   | training sample | frame sequences + poses | 49 observed-frame copies + 44 future frames + a tracking-map video |
   | sample budget | unknown | 32,000 |

   The clip construction cannot be matched even in principle: SpMem's sample
   layout is forced by its spatial-memory branch (`training/dataset_ref.py`
   slices 49 source frames into 5 conditioning / 10 reference, alongside a
   parallel tracking video), and DFoT has no such branch. The defensible claim
   is **"same simulator, same train split, each adapted under its own recipe"** —
   not "trained on the same data".

   The corpus actually built is a reproducible sample of it: 2,000 trajectories
   drawn with `--episode-seed 4242`, stride 8, ≤6 clips per trajectory →
   **10,196 clips**. Scale is set by training throughput ([§10.6](#106-adaptation-throughput-and-what-it-costs)),
   not by data availability.

   `build_spoc_clips.py` auto-detects both on-disk layouts: the val trajectories'
   `rgb/*.png` + `pose/*.npy` (`dirs`), and the train split's
   `rgb_trajectory.mp4` + `all_poses.npz['poses']` (`rerendered`). Both are
   240×240 and share the pose convention, so the two are interchangeable.
3. **Residual asymmetry, in the strict direction.** We exclude the 42 3D-CORE
   houses from SpMem's adaptation corpus. Whether `dfot_finetune_spoc.ckpt`
   excluded them is unknown — it was trained on the full train split — so if
   anything DFoT may have seen evaluation houses that SpMem is denied. Being
   stricter than the baseline is the safe direction for a claim about SpMem.
4. `data/spoc_trajectories_val` remains usable as a fallback corpus (135 houses,
   66 overlapping 3D-CORE → 41 usable → 438 clips), but is no longer the default.

### 10.3 Adapting SpMem without patching its trainer

3D-CORE resets the world model before every observation, so SpMem sees exactly
one observed frame at eval time. To train under that same protocol, each clip's
`Vid.mp4` is authored as **49 copies of the observed frame followed by the 44
real future frames**. SpMem's own dataset slicing
(`training/dataset_ref.py:289-338`) then yields, with no code changes:

```
source       = frames[0:49]      -> 49 copies of the observed frame
cond_images  = source[-5:]       -> the 5 identical conditioning frames
reference    = source[-10:]      -> single-frame reference set
video_target = cond + frames[49:93]   -> the 44 real future frames (supervision)
video_mt     = cond + tracking[1:45]  -> point-cloud renders of the memory
```

This is exactly the eval-time conditioning. The spatial-memory branch still
carries all 3D information, so what the model adapts is precisely the machinery
that consumes the rendered memory — SpMem's actual contribution. Only that
branch is trained (`--trainable_modules transformer_blocks_copy
initial_combine_linear combine_linears perceiver_cross_attention
ref_patch_embed`); the CogVideoX backbone stays frozen, matching SpMem's own
recipe.

**Depth source for the training memory is VGGT-SPOC, not GT depth and not DA3.**
Using GT depth would give cleaner tracking maps at train time than the model can
ever get at test time; using DA3 would mismatch the eval memory. Training and
eval both build the memory from the same SPOC-finetuned VGGT.

**The memory cloud is unprojected with the BENCHMARK intrinsics, not VGGT's.**
`_inference_pcd` unprojects VGGT's depth using VGGT's own *estimated* intrinsics
and corrects only metric scale with a scalar — and a scalar slides points along
rays without changing their directions. On this benchmark VGGT estimates an
88.4° anisotropic camera where the true one is 104.1° and near-isotropic, so the
cloud carries the wrong field of view. Rendered through the benchmark camera it
shrank into a 365×431 box inside the 480×480 band, covering 68% of it, and a
self-render of the observed frame scored corr 0.71 / 18.0 dB.

That is specifically fatal for SpMem, whose only conditioning signal is the
tracking map. Unprojecting the *same* VGGT depth with the benchmark intrinsics
(`export_spmem_inputs.memory_cloud_benchmark_K`, `--memory-intrinsics benchmark`,
the default) gives band coverage 1.000 and corr 0.976–0.995 / 29–33 dB, measured
across 6 obj_perm episodes. Depth is still exactly VGGT's prediction with the
same scalar correction; only ray directions change, to the intrinsics the
benchmark itself uses when back-projecting the scored depth. No privileged
information enters, so fairness invariant 3 holds, and `wm.scene_pcd` is left
untouched so Phase B inherits the baseline's geometry unchanged (invariant 1).

Training and eval **must** use the same choice here — `build_spoc_clips.py` calls
the same helper — or the model adapts to a differently-warped tracking map than
it is later shown.

### 10.4 Environment split (as built)

| | `3d-belief` | `spmem` |
|---|---|---|
| torch | 2.10.0+cu128 | 2.7.1+cu126 |
| diffusers / transformers | 0.36.0 / 4.49.0 | 0.32.0 / 4.51.3 |
| numpy | 1.26.4 | 1.26.4 (re-pinned; the pytorch3d build pulls 2.x) |
| holds | AI2-THOR, VGGT, metrics | PyTorch3D, CogVideoX/SpMem |

Confirmed incompatible, so the two-phase split of §4.2 is mandatory rather than
merely convenient. Practical notes:

* `open3d` needs `libGL.so.1` from `$CONDA_PREFIX/lib`, but that directory must
  come **after** the system dirs on `LD_LIBRARY_PATH` or it shadows the NVIDIA
  driver. `scripts/spmem/py3db` encodes the working order.
* PyTorch3D must be built **on the partition it will run on** — a build on the
  `cpu` partition produced a binary requiring `GLIBC_2.32`, which the login node
  cannot load.
* The repo's editable `vggt` install pointed at a deleted directory; VGGT is now
  vendored at `third_party/vggt`.

### 10.6 Adaptation throughput and what it costs

Measured on 4×H100 80GB, batch 1/GPU, DeepSpeed ZeRO-2, bf16, gradient
checkpointing, 49×480×720:

| | value |
|---|---|
| step time | **~27 s** at effective batch 4 (4 GPUs × 1 × accum 1) |
| memory | ~48 GB / GPU (so there is headroom to drop gradient checkpointing) |
| SpMem's recipe | 8 GPUs × 8000 steps × effective batch 8 = **64,000 samples** |

Reaching the recipe's 64,000-sample budget on 4 GPUs needs 16,000 steps at
effective batch 4 — **~120 h**. Per-GPU batch is already 1, and the cost is set
by the 17,550-token visual sequence (49 frames at 480×720), not by batch size, so
"use a smaller batch" is not available as a lever. The real knobs are
`GRAD_ACCUM` (effective batch, hence samples/step) and `GRAD_CKPT`.

Consequence: **the finetune is sample-budget-limited, and the step count must be
stated as a deviation from the recipe.** Whatever budget is chosen, record
steps × effective batch and the resulting epochs over the corpus — the launcher
prints all three at startup.

Disk: every checkpoint writes a full **16 GB** transformer, so SpMem's 250-step
cadence would need 512 GB over 8000 steps. `train_spmem_spoc.sh` defaults to
`CKPT_STEPS=1000` with `CKPT_LIMIT=2`; the final `pipe.save_pretrained` (~25 GB)
is what generation loads.

### 10.6b The adaptation corpus does not match the eval motion profile — deliberately

Measured on the built corpus vs the exported `obj_perm` chunks:

| | net translation (start→end) | net yaw | tracking-map coverage at the scored frame |
|---|---|---|---|
| adaptation clips (SPOC `obj_nav` windows) | median **2.83 m** | median 66° | ~0.14 |
| 3D-CORE `obj_perm` | **0.00 m** | **0.0°** | **1.00** |

3D-CORE's camera path is a pure in-place rotation that returns to its start pose,
so memory coverage is U-shaped (1.00 → 0.00 at the halfway point → 1.00 at the
end) and the scored frame — `imagine_rgb[-1]` — sits at *full* coverage. The SPOC
navigation clips instead walk ~2.8 m, so coverage decays monotonically to ~0.14
by the last frame. The training and evaluation regimes therefore differ in
exactly the place the metric reads.

**This is left uncorrected on purpose.** A matched corpus is available — ~95,000
rotation-dominated windows (cumulative path < 0.5 m, > 25° yaw) exist in the
train split — but selecting clips *because* we measured the benchmark's motion
profile is eval-informed corpus tuning, and `dfot_finetune_spoc.ckpt` got no such
treatment: it was finetuned on the plain SPOC train split. Filtering here would
buy SpMem an advantage the baseline never had and break the "differ only in the
video generator" invariant ([§5](#5-fairness-protocol)).

Record it as a limitation instead: both models are adapted on general SPOC
navigation and evaluated on in-place rotation. If a motion-matched variant is
ever reported, it must be labelled as such and paired with an equivalently
re-tuned DFoT to stay comparable.

### 10.7 Local patches to SpMem (`scripts/spmem/patches/`)

All three are applied to `third_party/spmem`, which is gitignored, so they must be
re-applied on a fresh node.

| patch | why |
|---|---|
| `spmem_loader_timing.patch` | `from_pretrained_2d` rebuilt `model.state_dict()` twice per key — O(keys²) over 1518 keys. Hoists it and adds progress prints. |
| `spmem_rasterizer_binsize.patch` | `render_pointcloud` set `bin_size=0`, forcing PyTorch3D's naive rasteriser: 457 ms/frame for a 268k-point cloud at 480×720. `bin_size=None` (binned) is **63 ms/frame, 7.3× faster**, and binning is an exact acceleration structure — mean abs diff 0.00000/255, max 2, from ties between splats at equal depth. End-to-end clip render 38 s → 7.6 s. Patching the one shared renderer keeps train and eval tracking maps identical. |
| `spmem_validation_flag.patch` | The training loop hardcoded `global_step % 10 == 0`, ignoring the documented `--validation_epochs` and firing 800 times over an 8000-step run — each firing builds a full CogVideoX pipeline and generates video, costing more than the training it monitors. It also requires `Vid_target.mp4`/`Vid_source.mp4` per `--validation_dir`, which the adaptation clips do not carry. Now honours the flag; `0` disables. Monitor with `check_overfit.py` instead. |

### 10.8 Node hazards that silently corrupt runs

Three environment problems on this node produced failures whose symptoms pointed
nowhere near their cause. `scripts/spmem/node_env.sh` centralises the fixes and
every wrapper (`py3db`, `pyspmem`) sources it.

1. **`~/.local` hijacks imports in both conda envs.**
   `~/.local/lib/python3.10/site-packages` holds ~944 packages left by unrelated
   agent runs, including `__editable__*.pth` finders for `pandas`, `dask` and
   `xarray`. Those install meta-path hooks that capture the import name
   *globally*, independent of `sys.path` order — so `import pandas` in either env
   resolved to a random `pandas-dev` checkout on NFS. `pandas` is in the
   metric-aggregation path (`scripts/calculate_metrics/*`), making this a
   correctness issue rather than mere hygiene. It also makes `pip` treat those
   packages as already-installed and skip them, which is how the first `spmem`
   env came out missing `typing_extensions`, `requests`, `cv2`, `imageio`,
   `numba`, `skimage`, `joblib` and `PIL` while appearing to install cleanly.
   Fix: `PYTHONNOUSERSITE=1` everywhere.
2. **~1,440 network interfaces wedge `accelerate launch`.**
   veth/bridge devices from unrelated tooling mean torch.distributed's interface
   auto-discovery enumerates them all over netlink; the launcher then hangs in
   uninterruptible `D` state at `netlink_dump` before any rank spawns (and emits
   `[c10d] The hostname of the client socket cannot be retrieved. err=-3`).
   Training is single-node, so pin it: `NCCL_SOCKET_IFNAME=lo`,
   `GLOO_SOCKET_IFNAME=lo`, `NCCL_IB_DISABLE=1`, explicit
   `--main_process_ip 127.0.0.1` and a non-default port.
3. **numpy 1.x/2.x ABI split.** `numba`, `scikit-image` and `torchao` pull numpy
   2.x; downgrading numpy afterwards leaves those extensions compiled against the
   wrong ABI, which surfaces much later as
   `ValueError: All ufuncs must have type numpy.ufunc` from `scipy.special`.
   Fix: `PIP_CONSTRAINT` pinning `numpy==1.26.4` for *every* resolution in
   `spmem_setup_env.sh`, not a downgrade at the end.

Also worth knowing: `accelerate launch` overrides `CUDA_VISIBLE_DEVICES` from its
config's `gpu_ids`, so GPU selection must go through `GPU_IDS` in the launcher —
setting `CUDA_VISIBLE_DEVICES` alone silently lands the job on the wrong card.

### 10.9 Open blockers

* **API keys are not set.** `wm_baselines/agent/vlm/object_detection.py:17` raises
  at *import* time without `GEMINI_API_KEY`, and the `obj_comp` recognition score
  needs `OPENAI_API_KEY` (`gpt-5-mini`). Phase A0/A1 do not call either and run
  with a placeholder, but **no `obj_comp` metric can be computed until real keys
  are provided** — this gates the headline comparison, both for SpMem and for the
  DFoT-VGGT reference row.
* **Seed discrepancy.** RESULTS.md states 4242; `scripts/rollouts/reasoning.sh`
  defaults to `SEED=42`. All runs here standardise on **4242** to match the
  published table.
* Cluster fairshare for this account is exhausted, so GPU jobs schedule only by
  backfill. Jobs are kept small (1 GPU, 4 CPU, 32 GB) and short (1–2 h) to make
  backfill likely.
