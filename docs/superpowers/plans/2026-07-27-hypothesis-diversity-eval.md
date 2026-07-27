# Multi-Hypothesis Diversity Evaluation Implementation Plan (v3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** Quantify that 3D-Belief's multi-hypothesis completions are diverse where the scene is unobserved, consistent where it is observed, and structured rather than noisy — with DFoT-VGGT as a stochastic baseline.

**Architecture:** Reuse `scripts/vision_metrics/run_vision_predictions.py` unchanged. It already runs 3D-Belief and DFoT on *common* SPOC episodes, already accepts `--episode` to pin an exact episode list, already seeds all RNGs from `--seed`, and already writes an `observed` / `imagined_kf0_to_kf1` / `imagined_kf1_to_kf2` frame split per episode. **Multi-hypothesis sampling is that script run K times with K seeds and a pinned episode list.** All metrics are frame-space and computed offline on CPU.

**Tech Stack:** Python 3.10, NumPy 1.23.5, SciPy 1.13.1, scikit-learn 1.7.2, pytest 9.1.1, Matplotlib, LPIPS (already in `wm_baselines/agent/perception/metrics.py`).

**Spec:** `docs/superpowers/specs/2026-07-27-hypothesis-diversity-eval-design.md`. v3 supersedes v1/v2; see Scope Changes.

## Global Constraints

- **`PYTHONNOUSERSITE=1` on every Python invocation.** `~/.local` hijacks `pluggy`; without it pytest will not start.
- **GPU 4 only** (`CUDA_VISIBLE_DEVICES=4`), operator-authorised override of the standing "GPUs 0–3 only" rule. GPU 4 shares a `lyra2` training job — **never kill it**; on OOM stop and report.
- **No GPU job may run without the operator's explicit go-ahead.** Tasks A, C, D are CPU-only. Task B writes code and pins episodes (CPU), then **stops**.
- **Python:** `/home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python`; Open3D-importing code via `scripts/spmem/py3db`.
- **Data:** `data/spoc` (`test` split, 135 scenes), `checkpoints/` — both already symlinked to `/home/ubuntu/jhu-tianmin/yyin34/3d-belief/`. Use relative paths; do not rewrite configs.
- **Fixed parameters:** **K = 10** hypotheses, seeds `4242 + k` for `k` in `0..9`; **30 episodes**, pinned; models `3d_belief,dfot`.
- **Commit with explicit paths**, never `git add -A` — the tree carries unrelated in-flight work.
- **Disk at 100% (~139 GB free).** Abort if free space drops below 40 GB.

## Scope Changes

| Dropped | Why |
|---|---|
| AI2-THOR replay harness; `probe_poses.py`; timing spike | The dataset path supplies frames and poses; `run_vision_predictions.py` supplies the rollout. Nothing to build. |
| Best-of-K / coverage vs GT | Monotone in K by construction, already downgraded to descriptive-only; it was the sole consumer of GT occupancy. |
| **All BEV / 3D geometry metrics** (`bev.py`, entropy over occupancy, 3D pairwise IoU, frustum mask) | Operator chose frame-space-only so both models are measured identically. Only 3D-Belief emits geometry natively; DFoT's 3D in the paper comes from a VGGT lift, and building that lift was the main cost v3 exists to avoid. |

**State plainly in the write-up:** diversity is measured over *rendered frames*, not reconstructed geometry. The paper's claim is about 3D completions, so this is indirect evidence — rendered views of the hypotheses differ, which is necessary but not sufficient for 3D diversity. Do not overstate it.

## File Structure

| File | Responsibility |
|---|---|
| `scripts/diversity/metrics.py` | Affinity, participation ratio, cluster count, pixel std. Pure NumPy/SciPy. |
| `tests/diversity/test_metrics.py` | Tests, including the structure gate. |
| `scripts/diversity/pin_episodes.py` | Task B, CPU. Selects 30 episodes once, writes `scene,start,kf1,kf2` tokens. |
| `scripts/diversity/run_hypotheses.sh` | Task B, GPU. K seeded runs of `run_vision_predictions.py`. |
| `scripts/diversity/compute_diversity.py` | Task C. Frame-space metrics over the K runs. |
| `scripts/diversity/aggregate.py` | Task D. Table R1 + Figure R1. |

---

### Task A: Frame-space metric module

**Status: in progress.** An earlier dispatch built a geometry version (commit `296c9b4`); it is being re-scoped. Final state must be `metrics.py` + `test_metrics.py` only — no `bev.py`, no `test_bev.py`.

**Interfaces produced:**
- `affinity_from_distance(distance, scale=None) -> (K,K)` — `S = exp(-D/scale)`, `scale` defaulting to the median off-diagonal distance. A Gaussian affinity is PSD, which keeps `participation_ratio`'s eigenvalue reading valid; `1 - D/D.max()` is not.
- `participation_ratio(similarity) -> float`
- `cluster_count(similarity, max_clusters=6) -> int`
- `masked_pixel_std(renders, mask) -> float`

The structure gate `test_GATE_bimodal_and_noise_differ_in_structure` must pass: a bimodal render set (5 copies of A, 5 of B) must give `PR < 3.0`, an i.i.d.-noise set of comparable mean pairwise distance must give `PR > 2 x PR_bimodal`. It is the only metric separating structured multimodality from per-sample jitter, and it carries the rebuttal.

---

### Task B: Pin episodes, then the seeded sweep

**Files:** `scripts/diversity/pin_episodes.py`, `scripts/diversity/run_hypotheses.sh`

**Why pinning matters:** `sample_episodes` (`run_vision_predictions.py:193`) draws its episode set from `random.Random(args.seed)`. If we varied `--seed` without pinning, each "hypothesis" would be of a *different scene* — the K samples would not be comparable and every diversity number would be meaningless. Pinning via `--episode` makes `--seed` affect sampling noise only.

- [ ] **Step 1 (CPU): `pin_episodes.py`**

Load `SPOCDatasetSeq` on `data/spoc` / `test`, call the existing `sample_episodes(dataset, args)` once with `--num-episodes 30 --seed 0`, and write one `scene,start,kf1,kf2` token per line to `outputs/diversity/episodes.txt`, plus a JSON sidecar with the full `EpisodeSpec` fields for the record. Token format is validated by `parse_episode_token` (`scripts/vision_metrics/common.py:265`): exactly four ints, `start < kf1 < kf2`.

Verify by round-tripping every written token back through `parse_episode_token` — a token that cannot be parsed would fail 10 runs deep into the sweep.

- [ ] **Step 2 (CPU): `run_hypotheses.sh`**

For `k` in `0..9`: run `run_vision_predictions.py` with `--models 3d_belief,dfot`, `--seed $((4242+k))`, every pinned episode passed as a repeated `--episode` flag, and `--output-root outputs/diversity/hyp_$k`. Model it on `scripts/vision_metrics/run_vision_comparison.sh` for the checkpoint/env block. Set `CUDA_VISIBLE_DEVICES=4`, `PYTHONNOUSERSITE=1`.

Seeds are the **hypothesis** axis; the episode list is identical across all K runs and both models.

- [ ] **Step 3: STOP. Request operator go-ahead.** Report that code is ready and state the exact command. Do not execute.

- [ ] **Step 4 (after go-ahead): smoke run**, K=2 seeds on 2 episodes, and report wall-clock per run.

**Stop-and-report:** if the two seeds produce identical frames, `--seed` is not reaching the sampler and every downstream number would be zero by construction. Check both models separately — DFoT and 3D-Belief have different runners and one may honour the seed while the other does not.

- [ ] **Step 5 (after go-ahead): full sweep**, 10 seeds x 30 episodes x 2 models.

---

### Task C: Frame-space metric driver

**Files:** `scripts/diversity/compute_diversity.py`

**Produces:** `outputs/diversity/results/<model>_per_episode.json`, one record per (episode, split) with keys `episode`, `split`, `n_frames`, `mean_pairwise_lpips`, `pixel_std`, `participation_ratio`, `cluster_count`.

For each model and episode, gather the K runs' frames for that episode from `outputs/diversity/hyp_*/models/<model>/<episode>/<split>/frames/`. For each split (`observed`, `imagined_kf0_to_kf1`, `imagined_kf1_to_kf2`) and each frame index present in all K:

1. `mean_pairwise_lpips` — mean off-diagonal LPIPS across the K renders. Headline diversity number. Reuse `lpips_distance` from `wm_baselines/agent/perception/metrics.py`.
2. `pixel_std` — `masked_pixel_std` with an all-ones mask.
3. Build the K x K LPIPS distance matrix, convert via `affinity_from_distance`, then `participation_ratio` and `cluster_count`.

The `observed` split is the **consistency control** and must be reported beside the imagined splits. Reporting imagined diversity alone is exactly what lets a reviewer answer "your model is just unstable".

Rules that decide whether the aggregate is honest:

```python
# Only compare frame indices present in ALL K runs. A frame missing from one
# run would otherwise be silently compared across a smaller K, and both
# participation_ratio and the LPIPS mean are K-dependent.

# Never silently skip an episode that fails to load. Count it and print the
# total, so reported counts are auditable against the dump directories.
```

- [ ] **Step 1:** write the driver
- [ ] **Step 2:** unit-test on synthetic frame sets (a known-identical set -> ~0 diversity; a known-different set -> >0), CPU only, no dependence on Task B having run
- [ ] **Step 3:** commit

---

### Task D: Aggregate, figure, write-up

**Files:** `scripts/diversity/aggregate.py`, `docs/diversity_evaluation.md`

**Table R1**, per model x split: mean pairwise LPIPS, pixel std, participation ratio, cluster count — `mean ± std` across episodes, with `n_episodes` printed.

**Figure R1**: (a) diversity by split (observed vs the two imagined horizons), both models; (b) qualitative — the K hypothesis renders of one frame, side by side.

Use `np.nanmean`/`np.nanstd`; report `n_episodes_used` per cell so dropped episodes are never invisible.

**Write-up must state plainly:**
- Diversity is measured over rendered frames, not geometry — indirect evidence for a 3D claim.
- K = 10; both participation ratio and the LPIPS mean are K-dependent.
- The `observed` split is the consistency control; give its numbers next to the imagined ones.
- `imagined_kf0_to_kf1` vs `imagined_kf1_to_kf2` are two prediction horizons — if diversity grows with horizon, that is the calibration evidence; if flat, say so.
- If diversity is near zero at `temperature=0.5`, report it. Do not retune temperature to get a better number.

---

## Stop-and-Report Conditions

1. **Task B Step 4** — identical frames across seeds. `--seed` is not reaching the sampler; every downstream number would be zero by construction. Check each model separately.
2. **Task A** — structure gate fails. The participation ratio cannot separate structure from noise; the finding reverts to LPIPS + pixel std only.
3. **Any GPU OOM** — GPU 4 shares a `lyra2` job. Stop and report; never kill it.
4. **`observed`-split diversity comparable to imagined** — the model is inconsistent where it has data. Report it; do not tune it away.
