# Multi-Hypothesis Diversity & Calibration Evaluation — Plan v4

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development.

**Reviewer question being answered (verbatim):** *"Are there quantitative metrics for the diversity or calibration of the multi-hypothesis belief? Do the sampled hypotheses truly capture the actual uncertainty, or do they collapse into a single mode?"*

Three distinct sub-questions. Diversity metrics alone answer only the first.

**Goal:** On 3D-CORE **Object Completion**, sample K=10 beliefs per step from the same partial observation and report five numbers that answer diversity, localization, calibration, coverage, and mode collapse.

**Architecture:** Reuse the existing `wm_baselines` 3D-CORE rollout. `_imagine_along_path` (`belief_3d_model.py:591`) begins with `copy.deepcopy(self.imagination_model)`, so calling it K times from one frozen belief state is side-effect-free — K genuine samples from one posterior. The task manager already computes `rendered_target_pcd` and `gt_target_pcd` per step, which is exactly what Chamfer-based metrics need. Both 3D-Belief and DFoT-VGGT already emit 3D on 3D-CORE through the shared VGGT lift, so the comparison is fair by construction (`CLAUDE.md`: only the generator differs).

## Global Constraints

- **`PYTHONNOUSERSITE=1` on every Python invocation.** `~/.local` hijacks `pluggy`/`pandas`; pytest will not start without it.
- **GPU 1** (`CUDA_VISIBLE_DEVICES=1`), operator-specified. Currently free (38 MiB, 0% util). This is inside the standing "GPUs 0–3 only" rule, so the earlier GPU 4 override no longer applies. Only `splat_belief` training jobs may ever be killed.
- **Python:** `/home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python`; Open3D code via `scripts/spmem/py3db`.
- **Fixed parameters:** **K = 10**, hypothesis seeds `4242 + k`; **40 episodes** from `data/3d-core/object_completion` (232 available); models `3d_belief` and `dfot_vggt`; base seed **4242**.
- **No API keys needed.** Every metric here is geometric. The VLM recognition column is explicitly out of scope and can be added later without re-running sampling.
- **Commit with explicit paths**, never `git add -A` — the tree carries unrelated in-flight work.
- **Disk 99% (221 GB free).** Point clouds are the bulk; abort below 40 GB.

## The five numbers

All derive from two computed quantities, each per step:
- **A** = pairwise Chamfer among the K hypotheses' `rendered_target_pcd`
- **B** = Chamfer from each hypothesis to `gt_target_pcd`

| # | Metric | From | Answers |
|---|---|---|---|
| 1 | `TMD` = mean pairwise CD, normalized by GT bbox diagonal | A | Are hypotheses diverse at all? |
| 2 | `TMD` sliced by visibility (5/55/95%) | A | Is variation localized where evidence is absent? |
| 3 | `spread_error_ratio` = TMD / mean CD-to-GT | A,B | **Calibration** |
| 4 | `mean_cd` vs `best_of_k_cd` | B | Coverage — do hypotheses bracket the truth? |
| 5 | `participation_ratio` | A | Effective mode count; collapse reads ~1 |

**Why #3 is the answer to the reviewer's core question.** A calibrated ensemble has spread comparable to its own error. If hypotheses disagree with each other about as much as they disagree with the truth (`ratio ~ 1`), the belief is honest. `ratio << 1` means overconfident — variation exists but far too little of it, which is "collapsed toward one mode" stated quantitatively. This is the spread-skill relationship from ensemble forecasting and costs nothing extra: it is a ratio of quantities #1 and #4 already require.

**Why visibility slicing substitutes for a per-point observed/unseen mask.** At 95% visibility the object is nearly fully observed, so `TMD@95%` *is* the observed-region control; at 5% it is nearly all unseen. This gives the localization result using machinery that already exists (`visibility` is logged per step and is already the row structure in `RESULTS.md`), instead of building per-point visibility ray casting. A true per-point mask is a stretch goal, not a requirement.

**Zero-diversity control (required).** Duplicate one hypothesis K times and push it through the identical metric path. `TMD` must be exactly 0 and `participation_ratio` exactly 1. This validates the measurement path end to end and catches a sampler silently ignoring its seed — the failure mode that would make every number zero by construction.

---

### Task E: K-hypothesis Object Completion runner (GPU)

**Files:** `scripts/diversity/run_obj_comp_hypotheses.py` (or a `K_HYPOTHESES` env knob threaded through the existing obj_comp workspace — prefer the smallest diff that does not disturb the single-hypothesis path used by published results).

Per episode, per step: after `agent.observe()`, draw K hypotheses by calling the imagination path K times with `torch.manual_seed(4242 + k)` before each. Save per hypothesis:
- `rendered_target_pcd` as a voxel-downsampled `.npz` (2 cm)
- the existing per-hypothesis metrics dict
Save once per step: `gt_target_pcd`, `visibility`, GT bbox diagonal.

- [ ] **Step 1:** implement; do not alter single-hypothesis behaviour when `K=1`
- [ ] **Step 2:** smoke on 1 episode, K=3. **Verify the K point clouds differ.** If identical, STOP — the sampler is not consuming the seed.
- [ ] **Step 3:** report measured seconds-per-hypothesis and projected 40-episode cost, then run the full sweep on GPU 1
- [ ] **Step 4:** commit

### Task F: Metrics (CPU)

**Files:** `scripts/diversity/obj_comp_diversity.py`; extend `scripts/diversity/metrics.py`

Add, TDD'd: `pairwise_chamfer(clouds) -> (K,K)`, `tmd(clouds, normalizer)`, `spread_error_ratio(tmd, mean_cd)`, `best_of_k(cds)`. Reuse the existing `participation_ratio` (feed it `affinity_from_distance(pairwise_chamfer)`).

**Carry-forward (binding):** `participation_ratio` clips negative eigenvalues. Chamfer is not a true metric either (it violates the triangle inequality), so record `clipped_eigenvalue_mass` per record and surface it. Do not suppress the clipping — make its magnitude visible so the write-up can state whether it was negligible rather than assume it.

Include the zero-diversity control as a test: K identical clouds must give TMD exactly 0 and PR exactly 1.

### Task G: Aggregate + write-up

Table per model x visibility bin (5/55/95%): TMD, spread-error ratio, mean CD, best-of-10 CD, participation ratio — with **bootstrap 95% CIs over the true N** (40 episodes here; note 3D-CORE has 232 object_completion / 163 room_completion on this node, not the 233/263 quoted in the reviewer proposal).

Write-up must state: K=10 and that TMD/PR are K-dependent; that visibility bins substitute for a per-point observed/unseen mask; the zero-control result; and that Room Completion and the K-curve were out of scope.

## Stop-and-Report

1. Smoke shows identical hypotheses → seed not reaching sampler; every number would be zero by construction.
2. Zero-diversity control does not give exactly TMD=0 / PR=1 → the metric path itself is wrong.
3. `clipped_eigenvalue_mass` large → participation ratio untrustworthy; report numbers 1-4 only.
4. Measured cost implies the 40-episode sweep exceeds the remaining budget → report and let the operator cut N.
