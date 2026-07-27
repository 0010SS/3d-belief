# Multi-Hypothesis Diversity & Calibration — Plan v5

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development.

**Reviewer question (verbatim):** *"Are there quantitative metrics for the diversity or calibration of the multi-hypothesis belief? Do the sampled hypotheses truly capture the actual uncertainty, or do they collapse into a single mode?"*

Three sub-questions. Diversity metrics answer only the first.

**Core reframing (v5).** Diversity is a **conditional** property: one observation in, K beliefs out, measure how they differ. It needs no task benchmark, no trajectory, and no object annotations — those are machinery for measuring fidelity to a *specific annotated object*, which is a different question. This removes 3D-CORE, and with it the `GEMINI_API_KEY` dependency that blocked v4 (`object_detection.py:15-17` raises at import; the obj_comp task manager imports it at module level, and `segment_label_with_gemini` is the only path to a mask on the *rendered* image).

**Ground truth without annotations.** SPOC ships `depth/frame_%04d_raw.npy` and `pose/frame_%04d_pose.npy` per frame. Back-projecting frames the model did **not** observe gives true scene geometry directly. This is what makes the calibration half possible with no VLM anywhere in the path.

## Global Constraints

- **`PYTHONNOUSERSITE=1` on every Python invocation.** `~/.local` hijacks `pluggy`/`pandas`; sits in the metric path, so this is correctness, not hygiene.
- **GPU 1** (`CUDA_VISIBLE_DEVICES=1`), operator-specified; free as of 2026-07-27. Inside the standing "GPUs 0–3" rule. Only `splat_belief` training jobs are ever killable; **never kill another process**.
- **No API keys.** If any code path demands one, that path is out of scope — report it, do not work around it, and never borrow credentials from another user's home directory.
- Python `/home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python`; Open3D code via `scripts/spmem/py3db`.
- **Fixed parameters:** **N = 40** observations, **K = 10** beliefs each, hypothesis seeds `4242 + k`, selection seed 0.
- **Commit with explicit paths**, never `git add -A`; nothing under `outputs/` committed.
- Disk 99% (221 GB free); voxel-downsample at 2 cm, abort below 40 GB.

## Design

**Observations.** N=40 context frames from `data/spoc`, stage `test` (135 scenes), **one per distinct scene**. Independence matters: an earlier iteration drew 30 windows from only 6 scenes, which would have made every confidence interval far too narrow. `scripts/diversity/pin_episodes.py` already implements one-per-scene selection with a `validate_scene_cap()` assertion — reuse it.

**Sampling.** Build the model once, then sample K=10 beliefs per observation, reseeding `torch`/`numpy`/`random` with `4242 + k` before each. `compare_samplers.py` is the build-once-run-many template; `_imagine_in_place` / `_imagine_along_path` (`belief_3d_model.py:508,591`) both begin with `copy.deepcopy(self.imagination_model)`, so the K draws cannot contaminate each other — they are K genuine samples from one posterior. **One observation conditions one belief**; stop after the first keyframe, do not run an autoregressive trajectory.

**Two-stage split (non-negotiable).** Stage 1 (GPU) dumps point clouds only. Stage 2 (CPU) computes every metric offline. Metric bugs must not cost GPU time.

## The five numbers

From two quantities per observation:
- **A** = pairwise Chamfer among the K belief point clouds
- **B** = Chamfer from each belief to the back-projected GT scene cloud

| # | Metric | From | Answers |
|---|---|---|---|
| 1 | `TMD` = mean pairwise CD, normalized by scene diagonal | A | Diverse at all? |
| 2 | `R_geo` = TMD_unobserved / TMD_observed | A | Variation localized where evidence is absent? |
| 3 | `spread_error_ratio` = TMD_unobs / mean CD-to-GT | A,B | **Calibration** |
| 4 | `mean_cd` vs `best_of_k_cd` | B | Coverage — do beliefs bracket the truth? |
| 5 | `participation_ratio` | A | Effective mode count; collapse reads ~1 |

**Why #3 answers the reviewer's core question.** A calibrated ensemble has spread comparable to its own error. If beliefs disagree with each other about as much as they disagree with the truth (`ratio ~ 1`), the belief distribution is honest. `ratio << 1` means overconfident — variation exists but far too little of it, which is "collapsed toward one mode" stated quantitatively rather than asserted. It is free: a ratio of quantities #1 and #4 already require.

**Region split.** Observed = inside the context camera frustum and consistent with its depth; unobserved = the rest of the GT scene extent. `git show 296c9b4:scripts/diversity/bev.py` contains a tested `frustum_observed_mask` from an earlier iteration — recover it, do not rewrite.

**Zero-diversity control (required).** Push K copies of one belief through the identical metric path: `TMD` must be exactly 0 and `participation_ratio` exactly 1. Validates the measurement end to end and catches a sampler silently ignoring its seed.

## Tasks

### Task E2 — Stage 1 sampler (GPU)
`scripts/diversity/sample_beliefs.py`. Select N observations one-per-scene; build model once; K seeded samples each; dump voxel-downsampled point clouds + a manifest. Also dump the back-projected GT cloud per observation.
- [ ] Implement
- [ ] Smoke: 2 observations, K=3, GPU 1. Report (a) **do the K clouds genuinely differ** — mean pairwise Chamfer, actual numbers, not file sizes; (b) measured **seconds per belief** and projected N=40 x K=10 x 2-model cost.
- [ ] **STOP.** Do not run the full sweep without operator go-ahead.

### Task F — Stage 2 metrics (CPU)
Extend `scripts/diversity/metrics.py`, TDD'd: `pairwise_chamfer`, `tmd`, `spread_error_ratio`, `best_of_k`. Reuse existing `participation_ratio` via `affinity_from_distance`.
**Carry-forward (binding):** `participation_ratio` clips negative eigenvalues. Chamfer violates the triangle inequality, so record `clipped_eigenvalue_mass` per record and surface it — do not suppress the clipping; make its magnitude visible so the write-up can state whether it was negligible instead of assuming.

### Task G — Aggregate + write-up
Table per model: the five numbers with **bootstrap 95% CIs over the true N**. Write-up must state K=10 and that TMD/PR are K-dependent; the zero-control result; that GT geometry comes from back-projected depth of unobserved frames; and that 3D-CORE task metrics were out of scope.

## Stop-and-Report

1. Smoke shows identical beliefs → seed not reaching sampler; every number zero by construction.
2. Zero-diversity control not exactly TMD=0 / PR=1 → the metric path itself is wrong.
3. `clipped_eigenvalue_mass` large → participation ratio untrustworthy; report #1–#4 only.
4. Any code path demanding an API key → out of scope, report it.
5. DFoT-VGGT cannot be conditioned on a single observation without materially different plumbing → report and complete 3D-Belief first. One finished model beats two half-done.
