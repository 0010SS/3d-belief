# Multi-Hypothesis Diversity Evaluation Implementation Plan (v2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Quantify that 3D-Belief's multi-hypothesis scene completions are diverse in unobserved regions, consistent in observed regions, and structured rather than noisy — answering a reviewer's request.

**Architecture:** Reuse the repo's existing inference path. `splat_belief/experiment/compare_samplers.py` already builds the model once and re-runs a fixed scene set along a varying axis; `_run_single_scene` already seeds every RNG from `cfg.seed`, namespaces its output directory by seed, and exports the Gaussian scene to `.ply` plus per-step rendered frames. Multi-hypothesis sampling is that file with the sampler axis replaced by a **seed axis**. All metrics are computed offline on CPU from the dumped `.ply` + frames.

**Tech Stack:** Python 3.10, PyTorch, NumPy 1.23.5, SciPy 1.13.1, scikit-learn 1.7.2, pytest 9.1.1, Matplotlib, Open3D (`.ply` reading).

**Spec:** `docs/superpowers/specs/2026-07-27-hypothesis-diversity-eval-design.md`. Spec §3.2 (probe poses) and §4.5 (coverage vs GT) are **descoped in v2** — see Scope Changes. v1 of this plan is archived at `2026-07-27-hypothesis-diversity-eval-v1-superseded.md`.

## Global Constraints

- **`PYTHONNOUSERSITE=1` on every Python invocation.** `~/.local/lib/python3.10/site-packages` hijacks `pluggy`/`pandas`/`dask`; without it pytest will not start.
- **GPU 4 only** (`CUDA_VISIBLE_DEVICES=4`), operator-authorised override of the standing "GPUs 0–3 only" rule. GPU 4 shares a `lyra2` training job — **never kill it**; on OOM, stop and report.
- **Do not run any GPU job without the operator's explicit go-ahead.** Tasks A, C, D are CPU-only and proceed freely; Task B writes code but must stop before executing it.
- **Python:** `/home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python`. Anything importing Open3D runs via `scripts/spmem/py3db`.
- **Data:** `/home/ubuntu/jhu-tianmin/yyin34/3d-belief/data` and `/home/ubuntu/jhu-tianmin/yyin34/3d-belief/checkpoints`, already the targets of the repo's `data`/`checkpoints` symlinks — use relative paths, do not rewrite configs.
- **Fixed experiment parameters:** `K = 10` hypotheses per scene, seeds `4242 + k` for `k` in `0..9`, `temperature=0.5`, `sampler=dpm_solver_pp`, `sampling_steps=15`, `IMAGE_SIZE=256`, checkpoint `checkpoints/3d_belief_spoc_256.pt`.
- **Models:** 3D-Belief, and DFoT-VGGT as the stochastic baseline.
- **Commit with explicit paths** (`git add <path>`), never `git add -A` — the working tree carries unrelated in-flight changes from another workstream.
- **Disk at 100% (~139 GB free).** `.ply` scenes are the bulk; abort if free space drops below 40 GB.

## Scope Changes from v1

| Dropped | Why |
|---|---|
| AI2-THOR / `StretchController` replay harness | The dataset path (`data_for_temporal`) supplies frames and poses directly, and episodes additionally ship recorded `rgb/` + `pose/`. No simulator needed. |
| Timing calibration spike | The first smoke run yields the same number for free. |
| `probe_poses.py` | The camera path comes from the dataset's `render_poses`; there are no probe poses to compute. |
| Best-of-K / target-localization vs GT (spec §4.5) | Best-of-K is monotone in K by construction and was already downgraded to descriptive-only. It was the **sole** consumer of GT occupancy, which was the sole reason for the simulator. Fidelity is already reported in `RESULTS.md`; this evaluation answers diversity, which is intrinsic and needs no GT. |

**Consequence to state in the write-up:** these numbers describe belief under a fixed observation stream, not under closed-loop navigation. The probe was open-loop by design — so the K hypotheses share one frozen belief state — but the scope limit is real and must be stated, not buried.

## File Structure

| File | Responsibility |
|---|---|
| `splat_belief/experiment/sample_hypotheses.py` | Task B. K-seed multi-hypothesis sampler, modelled on `compare_samplers.py`. GPU. |
| `scripts/diversity/run_hypotheses.sh` | Task B launcher, modelled on `scripts/inference/validate.sh`. |
| `scripts/diversity/bev.py` | Shared-grid BEV rasterization + frustum observed-mask. Pure NumPy. |
| `scripts/diversity/metrics.py` | Entropy, pairwise IoU, participation ratio, cluster count, masked pixel std. Pure NumPy/SciPy. |
| `scripts/diversity/compute_diversity.py` | Stage 2 driver over `.ply` + frames. |
| `scripts/diversity/aggregate.py` | Table R1 + Figure R1. |
| `tests/diversity/test_bev.py`, `test_metrics.py` | Tests for the pure modules. |

---

### Task A: Pure metric modules

This code has already been written and executed against its tests (38 passing, including the structure gate). This task is transcription plus verification plus one new function — not design.

**Files:**
- Create: `scripts/diversity/bev.py`, `scripts/diversity/metrics.py`
- Test: `tests/diversity/test_bev.py`, `tests/diversity/test_metrics.py`

**Interfaces produced:**
- `GridSpec(x_min, z_min, nx, nz, resolution)` — NamedTuple
- `rasterize(points, grid, height_lo=0.15, height_hi=1.8) -> bool (nz,nx)`
- `region_masks(observed_occ) -> (unobserved, observed)`
- `frustum_observed_mask(poses, fov_deg, grid, max_range_m=3.0) -> bool (nz,nx)` — **new in v2**
- `mean_entropy_bits(masks, region, miller_madow=True) -> float`
- `pairwise_iou(masks, region) -> (K,K)`; `iou_disagreement(masks, region) -> float`
- `participation_ratio(similarity) -> float`; `cluster_count(similarity, max_clusters=6) -> int`
- `masked_pixel_std(renders, mask) -> float`

Reference implementations and the full test suite already exist at
`/tmp/claude-1000/-home-ubuntu-jhu-tianmin-zwen19-3d-belief/617f3e15-e94b-47b2-ac72-89ce6a5e7b89/scratchpad/`
(`scripts/diversity/{bev,metrics}.py`, `tests/diversity/test_{bev,metrics}.py`).

- [ ] **Step 1: Copy the verified modules and tests in, dropping `best_of_k_curve` and its 6 tests**

- [ ] **Step 2: Run the suite to confirm it passes unchanged**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/ -v
```

Expected: 32 passed (38 minus the 6 best-of-K tests). The gate test
`test_GATE_bimodal_and_noise_have_matched_entropy_but_differ_in_structure` must
pass — it is what separates structured multimodality from per-cell noise, and it
carries the rebuttal.

- [ ] **Step 3: Write the failing tests for `frustum_observed_mask`**

Four behaviours, each its own test:

```python
def _grid():
    return GridSpec(x_min=-5.0, z_min=-5.0, nx=100, nz=100, resolution=0.1)

def _cell(grid, x, z):
    return (int((z - grid.z_min) / grid.resolution),
            int((x - grid.x_min) / grid.resolution))

def test_cell_ahead_within_range_is_observed():
    g = _grid(); m = frustum_observed_mask([np.eye(4)], 90.0, g, max_range_m=3.0)
    assert m[_cell(g, 0.0, 2.0)]

def test_cell_behind_the_camera_is_not_observed():
    g = _grid(); m = frustum_observed_mask([np.eye(4)], 90.0, g, max_range_m=3.0)
    assert not m[_cell(g, 0.0, -2.0)]

def test_cell_beyond_max_range_is_not_observed():
    g = _grid(); m = frustum_observed_mask([np.eye(4)], 90.0, g, max_range_m=1.0)
    assert not m[_cell(g, 0.0, 2.0)]

def test_two_poses_give_the_union_of_their_masks():
    g = _grid()
    p2 = np.eye(4); p2[:3, 3] = [2.0, 0.0, 0.0]
    a = frustum_observed_mask([np.eye(4)], 90.0, g)
    b = frustum_observed_mask([p2], 90.0, g)
    both = frustum_observed_mask([np.eye(4), p2], 90.0, g)
    np.testing.assert_array_equal(both, a | b)
```

- [ ] **Step 4: Implement `frustum_observed_mask` and run the tests**

Mark a BEV cell observed if its centre is within `max_range_m` of a camera
position **and** its bearing relative to that camera's heading is within
`fov_deg/2`. Union over all supplied poses. Pure geometry — no depth, no model
output — so the mask is identical across hypotheses and across models, which is
exactly what makes the observed/unobserved split a fair control rather than a
quantity each model gets to define for itself.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/bev.py scripts/diversity/metrics.py tests/diversity/
git commit -m "diversity: BEV rasterization, observed-region mask, and diversity metrics"
```

---

### Task B: K-seed multi-hypothesis sampler

**Files:**
- Create: `splat_belief/experiment/sample_hypotheses.py`
- Create: `scripts/diversity/run_hypotheses.sh`

**Interfaces:**
- Consumes: nothing from Task A.
- Produces: per-scene, per-seed output directories containing `.ply` scenes and rendered frames, plus `hypotheses_manifest.json`.

Read `splat_belief/experiment/compare_samplers.py` first — it is the template,
and most of what is needed already exists there:

- `_run_single_scene(trainer, cfg, *, scene_descriptor, save_root, ...)` runs one
  full autoregressive imagination rollout for one scene and writes its artifacts.
- It seeds `random` / `np.random` / `torch` from `cfg.seed` (`compare_samplers.py:96-107`).
- Its save folder is already seed-namespaced: `visuals_{video_idx}_{start_idx}_{end_idx}_{seed}`.
- It exports the Gaussian scene via `export_gaussians_to_ply` when
  `inference_save_scene` is set, and writes `frames/rendered_*.png` per step.

The change is small: **replace the sampler axis with a seed axis.** Build the
model once, then run `_run_single_scene` K times per scene with `seed = 4242 + k`.

- [ ] **Step 1: Write `sample_hypotheses.py`**

Add an explicit `seed` parameter to the copied `_run_single_scene` rather than
mutating `cfg` between calls — a mutated `cfg` is how a stale seed silently leaks
into the next hypothesis.

Loop order: **scene outer, seed inner**, so a partial run yields complete K-sets
for some scenes rather than partial K-sets for all. A partial K-set is unusable —
entropy and participation ratio are both K-dependent.

Set `inference_save_scene=true`; the `.ply` is the geometry artifact Stage 2
consumes. Write `hypotheses_manifest.json` at the run root recording, per scene:
the scene descriptor, the K seeds, and the K output directory paths.

- [ ] **Step 2: Write the launcher `scripts/diversity/run_hypotheses.sh`**

Model on `scripts/inference/validate.sh`: copy its Hydra override block (encoder
config, model type, semantic config) and set `temperature=0.5`,
`sampler=dpm_solver_pp`, `sampling_steps=15`, `IMAGE_SIZE=256`,
`CHECKPOINT_PATH=checkpoints/3d_belief_spoc_256.pt`,
`INFERENCE_SAMPLE_FROM_DATASET=false` so the fixed scene pool is used and every
model sees identical scenes.

**Note:** `splat_belief/config/inference/temporal_indices.py` currently holds a
single scene `(3962, 0, 122)`. Extend it to the evaluation scene set, or pass the
scene list via a new config key — do not silently evaluate on one scene and
report it as an aggregate.

- [ ] **Step 3: STOP — request operator go-ahead before any GPU run**

Do not execute the sampler. Report that the code is ready, state the exact
command you intend to run, and wait. The operator has explicitly reserved the
GPU decision.

- [ ] **Step 4: (after go-ahead) Smoke-run one scene with K=3; report wall-clock per hypothesis**

Verify the K output directories differ. **If the `.ply` files are byte-identical,
stop** — the sampler is not consuming the reseeded RNG and every downstream
number would be zero by construction.

- [ ] **Step 5: (after go-ahead) Full run for both models, then commit**

---

### Task C: Stage-2 metric driver

**Files:**
- Create: `scripts/diversity/compute_diversity.py`

**Interfaces:**
- Consumes: `GridSpec`, `rasterize`, `frustum_observed_mask`, all of `metrics.py` (Task A); the dumps from Task B.
- Produces: `outputs/diversity/results/<model>_per_step.json`, one record per (scene, step) with keys `scene`, `step`, `coverage`, `entropy_unobs`, `entropy_obs`, `iou_disagreement_unobs`, `iou_disagreement_obs`, `pixel_std_unobs`, `pixel_std_obs`, `participation_ratio`, `cluster_count`.

Per (scene, step): read the K `.ply` files, take the Gaussian means as point
clouds, derive one `GridSpec` covering the union of all K clouds so the grid is
shared and the K masks are comparable, `rasterize` each, build the observed mask
with `frustum_observed_mask` from the keyframe poses observed *up to that step*,
then call each metric with the unobserved and the observed region.

Two rules that decide whether the aggregate is honest:

```python
# A step whose unobserved region is empty has no diversity to measure. Emit NaN
# and let the aggregator drop it -- emitting 0.0 manufactures a "low diversity"
# result out of fully-observed steps.
if unobs.sum() == 0:
    record["entropy_unobs"] = float("nan")

# Never silently skip a step that fails to load. Count it and print the total,
# so the reported step counts are auditable against the dump directory.
```

- [ ] **Step 1: Write the driver**
- [ ] **Step 2: Unit-test on synthetic `.ply` files** (two known-different clouds written with `open3d`), CPU only — no GPU and no dependence on Task B having run
- [ ] **Step 3: Commit**

---

### Task D: Aggregate, figure, write-up

**Files:**
- Create: `scripts/diversity/aggregate.py`, `docs/diversity_evaluation.md`

**Table R1**, one row per model: entropy (unobs / obs), `1−`pairwise IoU
(unobs / obs), masked pixel std (unobs / obs), participation ratio, cluster
count — each `mean ± std` with the contributing step count printed alongside.

**Figure R1**: (a) diversity vs. observed coverage, both models; (b) qualitative —
K hypothesis BEVs for one scene plus the per-cell entropy heatmap.

Use `np.nanmean`/`np.nanstd` throughout and report `n_steps_used` per cell — the
NaNs from Task C exist to be dropped here, and a dropped-step count must never be
invisible.

**Write-up** must state plainly, not as buried caveats:
- Entropy alone cannot distinguish multimodality from per-cell noise; that is why
  the participation ratio is reported beside it.
- The K used, since entropy and participation ratio are both K-dependent.
- These numbers describe belief under a **fixed observation stream**, not
  closed-loop navigation.
- Coverage-vs-GT was descoped; fidelity is reported in `RESULTS.md`.
- If the diversity-vs-coverage trend is flat, say so as a limitation rather than
  dropping the panel.

- [ ] **Step 1: Write `aggregate.py`**
- [ ] **Step 2: Generate table + figure**
- [ ] **Step 3: Verify every number in the write-up against `summary.json`**
- [ ] **Step 4: Clean disk (`scripts/spmem/cleanup_disk.sh`), commit**

---

## Stop-and-Report Conditions

1. **Task B Step 4** — `.ply` files identical across seeds. The sampler is not consuming the reseeded RNG; every downstream number would be zero by construction.
2. **Task A Step 2** — the structure gate test fails. The participation ratio cannot separate structure from noise, so it cannot support the claim; the finding reverts to entropy + pairwise IoU only.
3. **Any GPU OOM** — GPU 4 is shared with a `lyra2` training job. Stop and report; never free memory by killing it.
4. **Observed-region entropy comparable to unobserved** — the model is inconsistent where it has data. Report it; do not retune temperature to hide it.
