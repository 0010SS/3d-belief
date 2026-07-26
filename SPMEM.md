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
2. **Adaptation corpus = the on-disk SPOC trajectories**
   (`data/spoc_trajectories_val`), restricted to the **69 contamination-free
   houses** — 41 of which have ≥45 frames → **438 clips** at stride 8. This is
   the SPOC data already present in the dev tree; no extra download is needed.
3. **Fairness note / known asymmetry.** `dfot_finetune_spoc.ckpt` was finetuned
   on the full SPOC *re-rendered train* split (`all_rerendered_root`, 881 GB),
   which is **not** present in the dev `data/` and is not used here. So SpMem
   adapts on contamination-free SPOC *val* trajectories while DFoT was tuned on
   the official SPOC *train* split. Both are the same simulator / distribution,
   but the corpora are not identical — this is a deliberate, documented
   trade-off (avoid a 1.6–2.4 TB download for a corpus we don't otherwise need).
   If an exact-corpus match is later required, the train split can be fetched
   from HF (`SCAI-JHU/3d-belief`, `data/all_rerendered_root_parts`).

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

### 10.5 Open blockers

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
