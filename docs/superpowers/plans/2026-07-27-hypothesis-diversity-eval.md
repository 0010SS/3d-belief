# Multi-Hypothesis Diversity Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce quantitative evidence that 3D-Belief's multi-hypothesis scene completions are diverse in unobserved regions, consistent in observed regions, and structured rather than noisy — answering a reviewer's request, within a 10-hour budget on one GPU.

**Architecture:** An open-loop hypothesis probe in two stages. Stage 1 (GPU) replays SPOC expert action sequences in AI2-THOR, freezes the belief state every 4th step, and draws K=10 hypotheses from that single frozen state, dumping compact artifacts. Stage 2 (CPU, pure NumPy) computes all metrics offline from those dumps. The split means metric bugs cost zero GPU time and all of Stage 2 is written while the Stage-1 sweep runs.

**Tech Stack:** Python 3.10, PyTorch, AI2-THOR (`StretchController`), NumPy 1.23.5, SciPy 1.13.1, scikit-learn 1.7.2, pytest 9.1.1, Matplotlib, Open3D.

**Spec:** `docs/superpowers/specs/2026-07-27-hypothesis-diversity-eval-design.md`

**Pre-verification:** the pure-CPU code in Tasks 2 and 4–9 was executed against its own tests before this plan was finalised — 38 tests, all passing, on this node's `3d-belief` env. Notably the Task 6 gate produced `H_bimodal=1.000` vs `H_noise=0.923` (entropy-matched) against `PR_bimodal=2.000` vs `PR_noise=4.880`, confirming that entropy alone cannot separate the two regimes while the participation ratio can. Still follow the TDD steps as written — the point is the red-green cycle and the chance to catch an integration mismatch, not the novelty of the code. Only Tasks 1, 3, 10, 11 (GPU and I/O integration) are genuinely unverified.

## Global Constraints

- **`PYTHONNOUSERSITE=1` on every single Python invocation.** `~/.local/lib/python3.10/site-packages` on this node hijacks `pluggy`/`pandas`/`dask` imports. Without it `pytest` does not even start (`ImportError: cannot import name 'HookimplOpts'`). This is not optional hygiene — it is a correctness issue for any aggregated number.
- **GPU 4:** `CUDA_VISIBLE_DEVICES=4`, explicitly authorised by the operator on 2026-07-27 as a one-off override of the standing "GPUs 0–3 only" rule in `scripts/spmem/USER_INSTRUCTIONS.md`; that rule still applies to all other work. GPU 4 hosts a `lyra2` training job (~20 GB used, ~61 GB free) — **share the card, never kill that job.** Only `splat_belief` training jobs may ever be killed. If the lyra2 job grows and Stage 1 OOMs, stop and report rather than freeing memory by killing it.
- **Python interpreter:** `/home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python`. Stage-1 scripts that touch Open3D must run via the `scripts/spmem/py3db` wrapper (sets `LD_LIBRARY_PATH` for `libGL`).
- **Disk is at 100% (~139 GB free).** Dump compactly; run `scripts/spmem/cleanup_disk.sh` after aggregation. Abort the sweep if free space drops below 40 GB.
- **Fixed experiment parameters:** 30 episodes with `length_annotation == "short"` from `data/spoc_trajectories_val`, probe stride `P=4`, `K=10` hypotheses, temperature `0.5`, replay seed `42`, hypothesis seeds `4242 + k` for `k` in `0..K-1`.
- **Models:** `belief_3d_model` (3D-Belief) and `dfot_vggt_model` (DFoT-VGGT baseline), driven through the shared `BaseWorldModel` interface.
- **Convention:** BEV grids are Y-up / Z-forward, `occupancy` uses `1=occupied, 0=free, -1=unknown` (matches `wm_baselines/agent/perception/occupancy.py:57`).

---

## File Structure

| File | Responsibility |
|---|---|
| `scripts/diversity/probe_poses.py` | Deterministic probe-pose geometry. Pure, no GPU. |
| `scripts/diversity/run_hypothesis_probe.py` | Stage 1. Replays an episode, dumps K hypotheses per probe step. GPU. |
| `scripts/diversity/bev.py` | Shared-grid BEV rasterization. Pure NumPy. |
| `scripts/diversity/metrics.py` | All four metric families. Pure NumPy/SciPy. |
| `scripts/diversity/compute_diversity.py` | Stage 2 driver over dumped artifacts. |
| `scripts/diversity/aggregate.py` | Tables R1/R2 and Figure R1. |
| `tests/diversity/test_probe_poses.py` | Task 2 tests. |
| `tests/diversity/test_bev.py` | Task 4 tests. |
| `tests/diversity/test_metrics.py` | Tasks 5–9 tests, including the §4.3 fixture gate. |

Rasterization deliberately lives in Stage 2, not Stage 1. Each hypothesis's own `OccupancyMap` has its own dynamic extent (`x_min`, `z_min`, `nx`, `nz` — see `occupancy.py:56-60`), so per-hypothesis grids are **not** mutually comparable. Stage 1 dumps raw point clouds; Stage 2 rasterizes all K onto one shared grid derived from the observed map. This also puts the grid math in testable CPU code.

---

### Task 1: Timing calibration spike

Gates the entire schedule: every downstream sizing decision hangs off measured seconds-per-imagine. Throwaway script, not committed as production code.

**Files:**
- Create: `scripts/diversity/calibrate_timing.py`

**Interfaces:**
- Consumes: nothing.
- Produces: a measured `s/imagine` for both models, printed. No importable API.

- [ ] **Step 1: Write the calibration script**

```python
"""Measure per-imagine wall clock for both world models on GPU 4. Throwaway."""
import os, sys, time, json
import numpy as np
import torch

sys.path.insert(0, os.getcwd())

def time_imagines(world_model, current_pose, n=5):
    """Return (mean_sec, per_call_sec). Discards the first call as warm-up."""
    goal = np.asarray(current_pose)[:3, 3].copy()
    goal[2] += 1.5                      # 1.5 m along +Z
    forward = np.array([0.0, 0.0, 1.0])
    times = []
    for i in range(n + 1):
        torch.cuda.synchronize()
        t0 = time.time()
        world_model.render_goal_images([goal], [forward], query_label=None)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
    return float(np.mean(times[1:])), times[1:]
```

Drive it by instantiating a nav workspace far enough to obtain a world model with one observation ingested, then call `time_imagines`. Reuse the Hydra instantiation in `wm_baselines/workspace/nav/spoc_obj_searching_3d_belief_semantic_goal_selector_workspace.py:45-80` — run the episode loop for exactly one `agent.observe()` and break.

- [ ] **Step 2: Run for 3D-Belief**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=4 XFORMERS_DISABLED=1 \
OBJAVERSE_DATA_DIR=data/2023_07_28 OBJAVERSE_HOUSES_DIR=data/houses_2023_07_28 \
scripts/spmem/py3db scripts/diversity/calibrate_timing.py --model belief_3d 2>&1 | tail -20
```

Expected: a printed mean seconds-per-imagine.

- [ ] **Step 3: Run for DFoT-VGGT, confirming probe-API parity**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=4 XFORMERS_DISABLED=1 \
OBJAVERSE_DATA_DIR=data/2023_07_28 OBJAVERSE_HOUSES_DIR=data/houses_2023_07_28 \
scripts/spmem/py3db scripts/diversity/calibrate_timing.py --model dfot_vggt 2>&1 | tail -20
```

Expected: `render_goal_images` returns a `RenderOutput` with non-empty `.rgb`. If it raises `NotImplementedError` or returns empty lists, DFoT probe parity is broken — **stop and report**; the fallback is comparing at the video-frame level, which changes Task 3.

- [ ] **Step 4: Apply the sizing gate**

Take the **slower** of the two measurements and set parameters from this table (from spec §6):

| measured s/imagine | action |
|---|---|
| ≤ 1.0 | 3 probe poses (yaw 0, ±45°), P=4, K=10 |
| 1.0–2.3 | 1 probe pose, P=4, K=10 — the planned configuration |
| 2.3–4.0 | 1 probe pose, P=6, K=10 |
| > 4.0 | 1 probe pose, P=6, K=6; record the reduced K for the Task 6 caveat |

Record the chosen values in `outputs/diversity/RUN_CONFIG.json`. K is cut last and only in the worst case, because Task 6's participation ratio degrades fastest with small K.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/calibrate_timing.py outputs/diversity/RUN_CONFIG.json
git commit -m "diversity: timing calibration spike and measured run config"
```

---

### Task 2: Probe-pose geometry

**Files:**
- Create: `scripts/diversity/probe_poses.py`
- Test: `tests/diversity/test_probe_poses.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `probe_goals(agent_pose: np.ndarray, yaw_offsets_deg: Sequence[float], distance_m: float = 1.5) -> tuple[list[np.ndarray], list[np.ndarray]]` returning `(goals, forwards)`, each a list of `(3,)` float64 arrays, matching the argument shape `render_goal_images` expects (`base_world_model.py:85-93`).

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from scripts.diversity.probe_poses import probe_goals


def _pose(x=0.0, z=0.0, yaw_deg=0.0):
    """4x4 camera-to-world, Y-up, camera looks along +Z."""
    th = np.deg2rad(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = np.array([[np.cos(th), 0.0, np.sin(th)],
                          [0.0,        1.0, 0.0       ],
                          [-np.sin(th), 0.0, np.cos(th)]])
    T[:3, 3] = [x, 0.0, z]
    return T


def test_forward_pose_is_distance_ahead_along_heading():
    goals, forwards = probe_goals(_pose(), [0.0], distance_m=1.5)
    assert len(goals) == 1 and len(forwards) == 1
    np.testing.assert_allclose(goals[0], [0.0, 0.0, 1.5], atol=1e-9)
    np.testing.assert_allclose(forwards[0], [0.0, 0.0, 1.0], atol=1e-9)


def test_respects_agent_translation_and_yaw():
    goals, _ = probe_goals(_pose(x=2.0, z=-1.0, yaw_deg=90.0), [0.0], distance_m=1.0)
    # yaw=90 rotates +Z to +X
    np.testing.assert_allclose(goals[0], [3.0, 0.0, -1.0], atol=1e-9)


def test_yaw_offsets_rotate_within_agent_frame():
    goals, forwards = probe_goals(_pose(), [-45.0, 0.0, 45.0], distance_m=1.0)
    assert len(goals) == 3
    assert goals[0][0] < 0 < goals[2][0]           # -45 to the left, +45 to the right
    for f in forwards:
        np.testing.assert_allclose(np.linalg.norm(f), 1.0, atol=1e-9)


def test_output_is_deterministic():
    a = probe_goals(_pose(x=0.3, yaw_deg=17.0), [0.0, 45.0])
    b = probe_goals(_pose(x=0.3, yaw_deg=17.0), [0.0, 45.0])
    for ga, gb in zip(a[0], b[0]):
        np.testing.assert_array_equal(ga, gb)


def test_goals_stay_on_the_agent_height_plane():
    goals, _ = probe_goals(_pose(), [0.0, 90.0, -90.0])
    for g in goals:
        assert g[1] == pytest.approx(0.0)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_probe_poses.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'scripts.diversity.probe_poses'`.

- [ ] **Step 3: Write the implementation**

```python
"""Deterministic, model-independent probe poses for the hypothesis probe.

Frontier goals would differ between models (each derives them from its own
occupancy map), confounding the comparison. These poses depend only on the
agent's pose, so 3D-Belief and DFoT-VGGT are probed identically.
"""
from typing import List, Sequence, Tuple

import numpy as np

__all__ = ["probe_goals"]


def probe_goals(
    agent_pose: np.ndarray,
    yaw_offsets_deg: Sequence[float],
    distance_m: float = 1.5,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Probe camera positions and forward vectors around an agent pose.

    Args:
        agent_pose: (4, 4) camera-to-world, Y-up, camera looking along +Z.
        yaw_offsets_deg: yaw offsets in the agent frame, degrees, +ve to the right.
        distance_m: how far ahead of the agent to place each probe camera.

    Returns:
        (goals, forwards) — lists of (3,) float64 world-frame arrays, in the
        shape `BaseWorldModel.render_goal_images` expects.
    """
    pose = np.asarray(agent_pose, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"agent_pose must be (4, 4), got {pose.shape}")

    origin = pose[:3, 3].copy()
    rot = pose[:3, :3]

    goals: List[np.ndarray] = []
    forwards: List[np.ndarray] = []
    for yaw_deg in yaw_offsets_deg:
        th = np.deg2rad(float(yaw_deg))
        # Local +Z rotated by yaw about the up axis, then into world frame.
        local_dir = np.array([np.sin(th), 0.0, np.cos(th)], dtype=np.float64)
        world_dir = rot @ local_dir
        world_dir[1] = 0.0
        norm = np.linalg.norm(world_dir)
        if norm < 1e-12:
            raise ValueError("degenerate agent pose: heading has no horizontal component")
        world_dir /= norm

        goal = origin + distance_m * world_dir
        goal[1] = origin[1]
        goals.append(goal)
        forwards.append(world_dir)

    return goals, forwards
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_probe_poses.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
touch scripts/diversity/__init__.py tests/diversity/__init__.py
git add scripts/diversity/ tests/diversity/
git commit -m "diversity: deterministic probe-pose geometry"
```

---

### Task 3: Stage-1 hypothesis probe harness

The GPU critical path. Once this smoke-tests clean, launch the sweep before writing any Stage-2 code.

**Files:**
- Create: `scripts/diversity/run_hypothesis_probe.py`

**Interfaces:**
- Consumes: `probe_goals` from Task 2.
- Produces: an on-disk dump layout Task 10 reads.

Dump layout, per episode, under `outputs/diversity/<model>/<episode_name>/`:

```
step_0004/
  meta.json          # visibility, coverage, agent_pose, probe_goals, target_object
  observed_occ.npz   # occupancy int8 (nz,nx), x_min, z_min, resolution
  gt_occ.npz         # GT scene occupancy on the same grid spec
  gt_target.npy      # (3,) GT target world position
  hyp_00/
    rgb.jpg          # probe-view render, quality 92
    depth.npz        # float16
    semantic.npz     # float16 query map
    pcd.npz          # float32 (M,3) points, voxel-downsampled at 2 cm
  hyp_01/ ...
```

- [ ] **Step 1: Write the harness**

Key elements, in order:

```python
"""Stage 1: open-loop multi-hypothesis probe over SPOC expert trajectories.

Replays each episode's expert action sequence, and at every P-th step freezes
the belief state and draws K hypotheses from it. Safe because _imagine_in_place
deepcopies the imagination model (belief_3d_model.py:518), so the K draws are
samples from one posterior, not a sequence.
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())
from scripts.diversity.probe_poses import probe_goals


def set_hypothesis_seed(k: int, base: int = 4242) -> None:
    """Reseed every RNG the diffusion sampler draws from."""
    seed = base + k
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def voxel_downsample(points: np.ndarray, voxel_m: float = 0.02) -> np.ndarray:
    """Keep one point per occupied voxel. Deterministic (first-wins by sort order)."""
    if points.size == 0:
        return points.reshape(0, 3).astype(np.float32)
    keys = np.floor(points / voxel_m).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)].astype(np.float32)


def draw_hypotheses(world_model, agent_pose, yaw_offsets, distance_m, k_hyp, query_label):
    """Draw k_hyp hypotheses from the CURRENT frozen belief state.

    Returns a list of dicts with keys: rgb, depth, semantic, pcd.
    """
    goals, forwards = probe_goals(agent_pose, yaw_offsets, distance_m)
    out = []
    for k in range(k_hyp):
        set_hypothesis_seed(k)
        render = world_model.render_goal_images(
            goals, forwards, query_label=query_label
        )
        pcd = world_model._extract_colored_pcd(
            world_model.imagination_model.model.augmented_gaussians
        )
        out.append({
            "rgb": np.asarray(render.rgb[0]),
            "depth": np.asarray(render.depth[0]) if render.depth else None,
            "semantic": np.asarray(render.semantic[0]) if render.semantic else None,
            "pcd": voxel_downsample(np.asarray(pcd.points, dtype=np.float64)),
        })
    return out
```

The episode loop:

```python
def run_episode(agent, controller, ep_dir: Path, out_dir: Path, args) -> None:
    meta = json.loads((ep_dir / "trajectory_metadata.json").read_text())
    controller.reset(scene=meta["house_id"])
    controller.teleport(position=meta["initial_position"], rotation=meta["initial_rotation"])
    agent.reset()

    wm = agent.world_model
    for t, action in enumerate(meta["actions"]):
        controller.step(action=action)
        agent.observe()                              # ingests obs into the belief
        if t % args.probe_stride != 0:
            continue

        occ = wm.obs_occupancy                       # occupancy.py:56-60
        if occ.occupancy is None:                    # nothing mapped yet
            continue

        step_dir = out_dir / f"step_{t:04d}"
        (step_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            step_dir / "observed_occ.npz",
            occupancy=occ.occupancy.astype(np.int8),
            x_min=occ.x_min, z_min=occ.z_min, resolution=occ.resolution,
        )
        write_gt_artifacts(controller, agent, occ, step_dir)   # gt_occ.npz, gt_target.npy
        (step_dir / "meta.json").write_text(json.dumps({
            "episode": ep_dir.name,
            "step": t,
            "agent_pose": np.asarray(wm.current_pose).tolist(),
            "coverage": float((occ.occupancy != -1).mean()),
            "target_object": meta.get("object_id"),
        }))

        hyps = draw_hypotheses(
            wm, np.asarray(wm.current_pose), args.yaw_offsets,
            args.distance_m, args.k_hyp, meta.get("object_id"),
        )
        for k, h in enumerate(hyps):
            hyp_dir = step_dir / f"hyp_{k:02d}"
            hyp_dir.mkdir(exist_ok=True)
            Image.fromarray(h["rgb"].astype(np.uint8)).save(
                hyp_dir / "rgb.jpg", quality=92
            )
            np.savez_compressed(hyp_dir / "pcd.npz", h["pcd"])
            if h["depth"] is not None:
                np.savez_compressed(hyp_dir / "depth.npz", h["depth"].astype(np.float16))
            if h["semantic"] is not None:
                np.savez_compressed(hyp_dir / "semantic.npz", h["semantic"].astype(np.float16))
```

`write_gt_artifacts` rasterizes AI2-THOR's GT scene geometry onto **the same** `x_min`/`z_min`/`resolution`/shape as `observed_occ.npz`, and writes the GT target world position as `gt_target.npy`; the existing rollout already produces a `gt_occupancy/` trace directory, so reuse that path rather than re-deriving it.

Note `probe_goals` must **not** be snapped to model-derived occupancy. Snap to navigability using AI2-THOR's GT reachable positions only, so both models get identical poses.

- [ ] **Step 2: Smoke-test on 2 episodes**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=4 XFORMERS_DISABLED=1 \
OBJAVERSE_DATA_DIR=data/2023_07_28 OBJAVERSE_HOUSES_DIR=data/houses_2023_07_28 \
scripts/spmem/py3db scripts/diversity/run_hypothesis_probe.py \
  --model belief_3d --num-episodes 2 --out outputs/diversity/smoke 2>&1 | tail -30
```

- [ ] **Step 3: Verify the dumps are non-degenerate**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python -c "
import numpy as np, glob
ds = sorted(glob.glob('outputs/diversity/smoke/*/step_*/hyp_*/pcd.npz'))
print('hypothesis dumps:', len(ds))
pts = [np.load(d)['arr_0'] for d in ds[:10]]
print('point counts:', [len(p) for p in pts])
assert all(len(p) > 0 for p in pts), 'empty point cloud'
h = np.stack([np.sort(p, axis=0)[:100].ravel() for p in pts[:2]])
assert not np.allclose(h[0], h[1]), 'hypotheses 0 and 1 are IDENTICAL - reseeding is not working'
print('OK: hypotheses differ')
"
```

Expected: non-zero point counts and `OK: hypotheses differ`. **If hypotheses are identical, stop.** It means the sampler is not consuming the reseeded RNG and every downstream number would be zero by construction. Diagnose before proceeding — check whether the diffusion sampler takes an explicit `generator=` argument that bypasses the global RNG.

- [ ] **Step 4: Launch the full sweep in the background**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && mkdir -p logs/diversity && \
for M in belief_3d dfot_vggt; do
  PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=4 XFORMERS_DISABLED=1 \
  OBJAVERSE_DATA_DIR=data/2023_07_28 OBJAVERSE_HOUSES_DIR=data/houses_2023_07_28 \
  scripts/spmem/py3db scripts/diversity/run_hypothesis_probe.py \
    --model $M --num-episodes 30 --subset short \
    --out outputs/diversity/run >> logs/diversity/sweep_$M.log 2>&1
done
```

Run this sequentially in one background job — both models share GPU 4, so running them concurrently would only contend. Expected ~3 h total.

- [ ] **Step 5: Commit and proceed to Task 4 while the sweep runs**

```bash
git add scripts/diversity/run_hypothesis_probe.py
git commit -m "diversity: stage-1 open-loop hypothesis probe harness"
```

Do not idle waiting on the sweep. Tasks 4–9 are pure CPU and are written inside its shadow. Check `logs/diversity/sweep_*.log` and `df -h .` between tasks; abort if free space drops below 40 GB.

---

### Task 4: Shared-grid BEV rasterization

**Files:**
- Create: `scripts/diversity/bev.py`
- Test: `tests/diversity/test_bev.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `GridSpec` — `NamedTuple(x_min: float, z_min: float, nx: int, nz: int, resolution: float)`
  - `rasterize(points: np.ndarray, grid: GridSpec, height_lo: float = 0.15, height_hi: float = 1.8) -> np.ndarray` → bool `(nz, nx)`
  - `region_masks(observed_occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]` → `(unobserved_mask, observed_mask)`, both bool `(nz, nx)`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from scripts.diversity.bev import GridSpec, rasterize, region_masks


GRID = GridSpec(x_min=0.0, z_min=0.0, nx=10, nz=10, resolution=1.0)


def test_single_point_marks_its_cell():
    occ = rasterize(np.array([[2.5, 1.0, 3.5]]), GRID)
    assert occ.shape == (10, 10)
    assert occ[3, 2]                      # row from z, col from x
    assert occ.sum() == 1


def test_points_below_floor_and_above_ceiling_are_dropped():
    pts = np.array([[2.5, 0.05, 3.5], [2.5, 2.5, 3.5]])
    assert rasterize(pts, GRID, height_lo=0.15, height_hi=1.8).sum() == 0


def test_points_outside_grid_are_dropped_not_clipped():
    pts = np.array([[-5.0, 1.0, 3.5], [50.0, 1.0, 3.5]])
    assert rasterize(pts, GRID).sum() == 0


def test_empty_input_gives_empty_grid():
    occ = rasterize(np.zeros((0, 3)), GRID)
    assert occ.shape == (10, 10) and occ.sum() == 0


def test_two_clouds_on_shared_grid_are_comparable():
    a = rasterize(np.array([[2.5, 1.0, 3.5]]), GRID)
    b = rasterize(np.array([[2.5, 1.0, 3.5]]), GRID)
    np.testing.assert_array_equal(a, b)


def test_region_masks_partition_the_grid():
    occ = np.array([[-1, 0, 1], [-1, -1, 0]], dtype=np.int8)
    unobs, obs = region_masks(occ)
    np.testing.assert_array_equal(unobs, occ == -1)
    np.testing.assert_array_equal(obs, occ != -1)
    assert not np.any(unobs & obs)
    assert np.all(unobs | obs)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_bev.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'scripts.diversity.bev'`.

- [ ] **Step 3: Write the implementation**

```python
"""Rasterize hypothesis point clouds onto one shared BEV grid.

Each hypothesis's own OccupancyMap has its own dynamic extent (occupancy.py
:56-60), so per-hypothesis grids are not mutually comparable. Everything is
rasterized here onto a single GridSpec taken from the observed map.
"""
from typing import NamedTuple, Tuple

import numpy as np

__all__ = ["GridSpec", "rasterize", "region_masks"]


class GridSpec(NamedTuple):
    x_min: float
    z_min: float
    nx: int
    nz: int
    resolution: float


def rasterize(
    points: np.ndarray,
    grid: GridSpec,
    height_lo: float = 0.15,
    height_hi: float = 1.8,
) -> np.ndarray:
    """Project points to a boolean BEV occupancy grid. Y-up, Z-forward.

    Points outside the grid are dropped, never clipped: clipping would pile
    far-away geometry onto the border cells and inflate agreement there.
    """
    occ = np.zeros((grid.nz, grid.nx), dtype=bool)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return occ

    in_band = (pts[:, 1] >= height_lo) & (pts[:, 1] <= height_hi)
    pts = pts[in_band]
    if pts.shape[0] == 0:
        return occ

    col = np.floor((pts[:, 0] - grid.x_min) / grid.resolution).astype(np.int64)
    row = np.floor((pts[:, 2] - grid.z_min) / grid.resolution).astype(np.int64)
    inside = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.nz)
    occ[row[inside], col[inside]] = True
    return occ


def region_masks(observed_occ: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split a grid into (unobserved, observed) using the -1 = unknown code."""
    occ = np.asarray(observed_occ)
    unobserved = occ == -1
    return unobserved, ~unobserved
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_bev.py -v
```

Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/bev.py tests/diversity/test_bev.py
git commit -m "diversity: shared-grid BEV rasterization"
```

---

### Task 5: Occupancy diversity — entropy and pairwise IoU

Spec §4.1 and §4.2.

**Files:**
- Create: `scripts/diversity/metrics.py`
- Test: `tests/diversity/test_metrics.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `occupancy_probability(masks: np.ndarray) -> np.ndarray` — `(K,nz,nx)` bool → `(nz,nx)` float
  - `mean_entropy_bits(masks: np.ndarray, region: np.ndarray, miller_madow: bool = True) -> float`
  - `pairwise_iou(masks: np.ndarray, region: np.ndarray) -> np.ndarray` — → `(K,K)` float, diag 1
  - `iou_disagreement(masks: np.ndarray, region: np.ndarray) -> float` — `1 - mean off-diagonal IoU`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from scripts.diversity.metrics import (
    occupancy_probability, mean_entropy_bits, pairwise_iou, iou_disagreement,
)

ALL = np.ones((4, 4), dtype=bool)


def test_identical_hypotheses_have_zero_entropy():
    masks = np.repeat(np.eye(4, dtype=bool)[None], 10, axis=0)
    assert mean_entropy_bits(masks, ALL, miller_madow=False) == pytest.approx(0.0)


def test_half_and_half_cells_have_one_bit():
    masks = np.zeros((10, 4, 4), dtype=bool)
    masks[:5] = True                       # 5 of 10 say occupied, everywhere
    assert mean_entropy_bits(masks, ALL, miller_madow=False) == pytest.approx(1.0)


def test_miller_madow_correction_raises_entropy_for_split_cells():
    masks = np.zeros((10, 4, 4), dtype=bool)
    masks[:5] = True
    plain = mean_entropy_bits(masks, ALL, miller_madow=False)
    corrected = mean_entropy_bits(masks, ALL, miller_madow=True)
    assert corrected > plain
    assert corrected == pytest.approx(plain + 1.0 / (2 * 10 * np.log(2)), abs=1e-9)


def test_entropy_respects_the_region_mask():
    masks = np.zeros((10, 4, 4), dtype=bool)
    masks[:5, 0, 0] = True                 # only cell (0,0) is contested
    region = np.zeros((4, 4), dtype=bool)
    region[0, 0] = True
    assert mean_entropy_bits(masks, region, miller_madow=False) == pytest.approx(1.0)
    region_other = np.zeros((4, 4), dtype=bool)
    region_other[1, 1] = True
    assert mean_entropy_bits(masks, region_other, miller_madow=False) == pytest.approx(0.0)


def test_occupancy_probability_is_the_fraction_saying_occupied():
    masks = np.zeros((4, 2, 2), dtype=bool)
    masks[:3, 0, 0] = True
    assert occupancy_probability(masks)[0, 0] == pytest.approx(0.75)


def test_pairwise_iou_of_identical_masks_is_one():
    masks = np.repeat(np.eye(4, dtype=bool)[None], 3, axis=0)
    np.testing.assert_allclose(pairwise_iou(masks, ALL), np.ones((3, 3)))


def test_pairwise_iou_of_disjoint_masks_is_zero_off_diagonal():
    masks = np.zeros((2, 4, 4), dtype=bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True
    S = pairwise_iou(masks, ALL)
    assert S[0, 1] == pytest.approx(0.0) and S[0, 0] == pytest.approx(1.0)


def test_two_empty_masks_count_as_identical_not_undefined():
    masks = np.zeros((2, 4, 4), dtype=bool)
    S = pairwise_iou(masks, ALL)
    assert S[0, 1] == pytest.approx(1.0)   # 0/0 -> perfect agreement by convention


def test_iou_disagreement_ignores_the_diagonal():
    masks = np.zeros((2, 4, 4), dtype=bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True
    assert iou_disagreement(masks, ALL) == pytest.approx(1.0)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'scripts.diversity.metrics'`.

- [ ] **Step 3: Write the implementation**

```python
"""Diversity metrics for multi-hypothesis belief samples.

Every masked metric is computed twice by the caller: over unobserved cells (the
diversity claim) and over observed cells (the consistency control).
"""
import numpy as np

__all__ = [
    "occupancy_probability", "mean_entropy_bits",
    "pairwise_iou", "iou_disagreement",
]

_LOG2 = np.log(2.0)


def occupancy_probability(masks: np.ndarray) -> np.ndarray:
    """(K, nz, nx) bool -> (nz, nx) fraction of hypotheses marking each cell."""
    return np.asarray(masks, dtype=np.float64).mean(axis=0)


def _binary_entropy_bits(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    out = np.zeros_like(p)
    mid = (p > 0.0) & (p < 1.0)
    pm = p[mid]
    out[mid] = -(pm * np.log(pm) + (1 - pm) * np.log(1 - pm)) / _LOG2
    return out


def mean_entropy_bits(
    masks: np.ndarray, region: np.ndarray, miller_madow: bool = True
) -> float:
    """Mean per-cell binary entropy over `region`, in bits.

    Plug-in entropy is downward-biased at small K. The Miller-Madow correction
    adds (m_hat - 1) / (2K) nats per cell, where m_hat is the number of distinct
    observed outcomes: 2 for a contested cell, 1 for a unanimous one.
    """
    masks = np.asarray(masks, dtype=bool)
    region = np.asarray(region, dtype=bool)
    if region.sum() == 0:
        return float("nan")

    k = masks.shape[0]
    p = occupancy_probability(masks)[region]
    h = _binary_entropy_bits(p)
    if miller_madow:
        contested = (p > 0.0) & (p < 1.0)
        h = h + contested * (1.0 / (2.0 * k * _LOG2))
    return float(h.mean())


def pairwise_iou(masks: np.ndarray, region: np.ndarray) -> np.ndarray:
    """(K, K) IoU between hypothesis occupied-sets, restricted to `region`.

    Two empty sets score 1.0: they agree perfectly about the region being
    empty, and treating 0/0 as NaN would silently drop those cells from the
    mean and bias the disagreement number.
    """
    masks = np.asarray(masks, dtype=bool)
    region = np.asarray(region, dtype=bool)
    flat = masks.reshape(masks.shape[0], -1)[:, region.ravel()]

    inter = (flat.astype(np.float64) @ flat.astype(np.float64).T)
    counts = flat.sum(axis=1).astype(np.float64)
    union = counts[:, None] + counts[None, :] - inter

    out = np.ones_like(union)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


def iou_disagreement(masks: np.ndarray, region: np.ndarray) -> float:
    """1 - mean off-diagonal pairwise IoU. Higher means more diverse."""
    s = pairwise_iou(masks, region)
    k = s.shape[0]
    if k < 2:
        return float("nan")
    off = ~np.eye(k, dtype=bool)
    return float(1.0 - s[off].mean())
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v
```

Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/metrics.py tests/diversity/test_metrics.py
git commit -m "diversity: belief entropy and pairwise-IoU disagreement"
```

---

### Task 6: Structure — participation ratio and cluster count (HARD GATE)

Spec §4.3. **This metric carries the entire rebuttal.** With the matched-noise null descoped, it is the only thing separating genuine multimodality from per-cell jitter — entropy cannot do it, because i.i.d. noise maximises entropy just as well as a real bimodality.

The fixture test in Step 1 is a gate, not a formality: if the metric cannot separate a bimodal fixture from an entropy-matched noise fixture, **it cannot support the claim** and the finding reverts to Tasks 4–5 only. Report that outcome rather than shipping the metric.

**Files:**
- Modify: `scripts/diversity/metrics.py`
- Modify: `tests/diversity/test_metrics.py`

**Interfaces:**
- Consumes: `pairwise_iou` from Task 5.
- Produces:
  - `participation_ratio(similarity: np.ndarray) -> float`
  - `cluster_count(similarity: np.ndarray, max_clusters: int = 6) -> int`

Why participation ratio estimates mode count, for the reviewer-facing write-up: for a `(K,K)` similarity matrix `S` with `PR = (Σλ)² / Σλ²`, K identical hypotheses give `S` all-ones → one non-zero eigenvalue → `PR = 1`; K mutually disjoint hypotheses give `S = I` → `PR = K`; two tight clusters of K/2 give two equal non-zero eigenvalues → `PR = 2`.

- [ ] **Step 1: Write the failing tests, including both fixtures**

```python
from scripts.diversity.metrics import participation_ratio, cluster_count


def _bimodal_masks(k=10, n=20):
    """Half the hypotheses are world A, half are world B. A and B are disjoint."""
    a = np.zeros((n, n), dtype=bool); a[:, : n // 2] = True
    b = np.zeros((n, n), dtype=bool); b[:, n // 2 :] = True
    masks = np.stack([a if i < k // 2 else b for i in range(k)])
    return masks


def _noise_masks(k=10, n=20, p=0.5, seed=0):
    """Per-cell i.i.d. Bernoulli(p). Same marginal entropy as the bimodal set."""
    rng = np.random.default_rng(seed)
    return rng.random((k, n, n)) < p


def test_participation_ratio_is_one_for_identical_hypotheses():
    masks = np.repeat(_bimodal_masks()[0][None], 10, axis=0)
    region = np.ones(masks.shape[1:], dtype=bool)
    assert participation_ratio(pairwise_iou(masks, region)) == pytest.approx(1.0, abs=0.05)


def test_participation_ratio_is_k_for_disjoint_hypotheses():
    k, n = 6, 12
    masks = np.zeros((k, n, n), dtype=bool)
    for i in range(k):
        masks[i, i, i] = True              # pairwise disjoint -> S = I
    region = np.ones((n, n), dtype=bool)
    assert participation_ratio(pairwise_iou(masks, region)) == pytest.approx(k, abs=0.05)


def test_GATE_bimodal_and_noise_have_matched_entropy_but_differ_in_structure():
    """The metric that carries the claim. Both fixtures sit near 1 bit of
    per-cell entropy; only the participation ratio tells them apart."""
    region = np.ones((20, 20), dtype=bool)
    bim, noi = _bimodal_masks(), _noise_masks()

    h_bim = mean_entropy_bits(bim, region, miller_madow=False)
    h_noi = mean_entropy_bits(noi, region, miller_madow=False)
    assert abs(h_bim - h_noi) < 0.15, "fixtures are not entropy-matched"

    pr_bim = participation_ratio(pairwise_iou(bim, region))
    pr_noi = participation_ratio(pairwise_iou(noi, region))
    assert pr_bim < 3.0, f"bimodal PR should be ~2, got {pr_bim}"
    assert pr_noi > 2 * pr_bim, f"noise PR {pr_noi} must dominate bimodal PR {pr_bim}"


def test_cluster_count_finds_two_modes_in_the_bimodal_fixture():
    region = np.ones((20, 20), dtype=bool)
    assert cluster_count(pairwise_iou(_bimodal_masks(), region)) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v -k "participation or GATE or cluster"
```

Expected: FAIL — `ImportError: cannot import name 'participation_ratio'`.

- [ ] **Step 3: Write the implementation**

```python
# appended to scripts/diversity/metrics.py

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

__all__ += ["participation_ratio", "cluster_count"]


def participation_ratio(similarity: np.ndarray) -> float:
    """Effective number of distinct modes among K hypotheses.

    PR = (sum lambda)^2 / sum lambda^2 over the eigenvalues of the K x K
    similarity matrix. 1 for identical hypotheses, K for mutually disjoint
    ones, ~2 for two tight clusters. This is what distinguishes structured
    multimodality from per-cell noise; entropy cannot, since i.i.d. jitter
    maximises entropy just as well as a real bimodality.
    """
    s = np.asarray(similarity, dtype=np.float64)
    s = 0.5 * (s + s.T)                    # symmetrize against fp drift
    lam = np.clip(np.linalg.eigvalsh(s), 0.0, None)
    denom = float((lam ** 2).sum())
    if denom <= 0.0:
        return float("nan")
    return float((lam.sum() ** 2) / denom)


def cluster_count(similarity: np.ndarray, max_clusters: int = 6) -> int:
    """Silhouette-selected number of hypothesis clusters, as a PR cross-check.

    Silhouette is undefined for a single cluster, so unanimity is detected
    separately: if every pair is near-identical, there is exactly one mode.
    """
    s = np.asarray(similarity, dtype=np.float64)
    k = s.shape[0]
    dist = np.clip(1.0 - 0.5 * (s + s.T), 0.0, None)
    np.fill_diagonal(dist, 0.0)

    if k < 2 or dist.max() < 1e-6:
        return 1

    best_n, best_score = 1, -1.0
    for n in range(2, min(max_clusters, k - 1) + 1):
        labels = AgglomerativeClustering(
            n_clusters=n, metric="precomputed", linkage="average"
        ).fit_predict(dist)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(dist, labels, metric="precomputed")
        if score > best_score:
            best_n, best_score = n, score
    return best_n
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v
```

Expected: 13 passed, **including `test_GATE_bimodal_and_noise_have_matched_entropy_but_differ_in_structure`**. If that one test fails, stop and report — see the task preamble.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/metrics.py tests/diversity/test_metrics.py
git commit -m "diversity: participation ratio and cluster count for mode structure"
```

---

### Task 7: Appearance diversity — masked per-pixel std

Spec §4.4. Masked LPIPS was rejected: LPIPS aggregates over a deep feature pyramid with large receptive fields, so restricting it to a pixel subset is not well-defined. Per-pixel std is exactly maskable; whole-image LPIPS is reported unmasked, where it *is* well-defined.

**Files:**
- Modify: `scripts/diversity/metrics.py`
- Modify: `tests/diversity/test_metrics.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `masked_pixel_std(renders: np.ndarray, mask: np.ndarray) -> float` — `(K,H,W,3)` float in `[0,1]`, `(H,W)` bool → mean over masked pixels and channels of the across-hypothesis std.

- [ ] **Step 1: Write the failing tests**

```python
from scripts.diversity.metrics import masked_pixel_std


def test_identical_renders_have_zero_std():
    r = np.repeat(np.full((8, 8, 3), 0.4)[None], 5, axis=0)
    assert masked_pixel_std(r, np.ones((8, 8), dtype=bool)) == pytest.approx(0.0)


def test_std_uses_the_population_convention():
    r = np.zeros((2, 1, 1, 3)); r[1] = 1.0
    # population std of {0, 1} is 0.5; sample std would be 0.707
    assert masked_pixel_std(r, np.ones((1, 1), dtype=bool)) == pytest.approx(0.5)


def test_mask_excludes_pixels_from_the_mean():
    r = np.zeros((2, 1, 2, 3)); r[1, 0, 0] = 1.0     # only pixel (0,0) varies
    mask = np.array([[True, False]])
    assert masked_pixel_std(r, mask) == pytest.approx(0.5)
    assert masked_pixel_std(r, np.array([[False, True]])) == pytest.approx(0.0)


def test_empty_mask_is_nan_not_zero():
    r = np.zeros((2, 4, 4, 3))
    assert np.isnan(masked_pixel_std(r, np.zeros((4, 4), dtype=bool)))
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v -k "std"
```

Expected: FAIL — `ImportError: cannot import name 'masked_pixel_std'`.

- [ ] **Step 3: Write the implementation**

```python
# appended to scripts/diversity/metrics.py
__all__ += ["masked_pixel_std"]


def masked_pixel_std(renders: np.ndarray, mask: np.ndarray) -> float:
    """Across-hypothesis per-pixel std, averaged over masked pixels and channels.

    Returns NaN for an empty mask so callers must decide how to aggregate,
    rather than silently contributing a 0 that would deflate the mean.
    """
    r = np.asarray(renders, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if m.sum() == 0 or r.shape[0] < 2:
        return float("nan")
    per_pixel = r.std(axis=0)              # population std, ddof=0
    return float(per_pixel[m].mean())
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v
```

Expected: 17 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/metrics.py tests/diversity/test_metrics.py
git commit -m "diversity: masked per-pixel appearance std"
```

---

### Task 8: Coverage — unbiased best-of-K curve

Spec §4.5. Reported **descriptively**: best-of-K is monotone in K by construction, so the rising curve is not itself evidence of structure — that claim rests on Task 6. Use the combinatorial expectation over random K-subsets rather than "the first k hypotheses", which would make the curve an artifact of dump ordering.

**Files:**
- Modify: `scripts/diversity/metrics.py`
- Modify: `tests/diversity/test_metrics.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `best_of_k_curve(scores: np.ndarray, higher_better: bool = True) -> np.ndarray` — `(K,)` per-hypothesis scores → `(K,)` where entry `k-1` is `E[best over a uniformly random k-subset]`.

- [ ] **Step 1: Write the failing tests**

```python
from scripts.diversity.metrics import best_of_k_curve


def test_k_equals_one_is_the_mean_score():
    s = np.array([0.1, 0.4, 0.7])
    assert best_of_k_curve(s)[0] == pytest.approx(s.mean())


def test_k_equals_capital_k_is_the_max_score():
    s = np.array([0.1, 0.4, 0.7])
    assert best_of_k_curve(s)[-1] == pytest.approx(0.7)


def test_curve_is_monotonically_non_decreasing():
    s = np.array([0.2, 0.9, 0.5, 0.1, 0.6])
    curve = best_of_k_curve(s)
    assert np.all(np.diff(curve) >= -1e-12)


def test_lower_better_takes_the_minimum():
    s = np.array([0.1, 0.4, 0.7])
    curve = best_of_k_curve(s, higher_better=False)
    assert curve[0] == pytest.approx(s.mean())
    assert curve[-1] == pytest.approx(0.1)


def test_curve_is_invariant_to_input_order():
    s = np.array([0.2, 0.9, 0.5, 0.1, 0.6])
    np.testing.assert_allclose(best_of_k_curve(s), best_of_k_curve(s[::-1]))


def test_expectation_matches_hand_computed_case():
    # scores {0, 1, 2}, k=2: subsets {0,1},{0,2},{1,2} -> maxima 1,2,2 -> 5/3
    assert best_of_k_curve(np.array([0.0, 1.0, 2.0]))[1] == pytest.approx(5.0 / 3.0)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v -k "best_of_k or curve or expectation"
```

Expected: FAIL — `ImportError: cannot import name 'best_of_k_curve'`.

- [ ] **Step 3: Write the implementation**

```python
# appended to scripts/diversity/metrics.py
from scipy.special import comb

__all__ += ["best_of_k_curve"]


def best_of_k_curve(scores: np.ndarray, higher_better: bool = True) -> np.ndarray:
    """Expected best score over a uniformly random subset of size k, for k=1..K.

    Closed form rather than Monte Carlo: sort ascending, then the probability
    that s_i is the maximum of a random k-subset is C(i, k-1) / C(K, k) with i
    the zero-based rank. Taking "the first k hypotheses" instead would make the
    curve an artifact of dump ordering.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    k_total = s.size
    if k_total == 0:
        return np.array([])

    asc = np.sort(s if higher_better else -s)
    ranks = np.arange(k_total)

    curve = np.empty(k_total, dtype=np.float64)
    for k in range(1, k_total + 1):
        weights = comb(ranks, k - 1, exact=False) / comb(k_total, k, exact=False)
        curve[k - 1] = float((asc * weights).sum())
    return curve if higher_better else -curve
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v
```

Expected: 23 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/metrics.py tests/diversity/test_metrics.py
git commit -m "diversity: unbiased best-of-K expectation curve"
```

---

### Task 9: Calibration — per-episode Spearman with a sign test

Spec §4.6. Steps within an episode are strongly autocorrelated, so a Spearman ρ pooled over all step-samples would be pseudo-replicated and would badly overstate significance. Compute ρ per episode, then a sign test across the 30 episodes.

**Files:**
- Modify: `scripts/diversity/metrics.py`
- Modify: `tests/diversity/test_metrics.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `calibration_sign_test(per_episode: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict` with keys `rhos` (list[float]), `median_rho` (float), `n_negative` (int), `n_episodes_used` (int), `p_value` (float).

- [ ] **Step 1: Write the failing tests**

```python
from scripts.diversity.metrics import calibration_sign_test


def test_all_decreasing_episodes_give_negative_median_and_small_p():
    eps = [(np.arange(8, dtype=float), -np.arange(8, dtype=float) + i) for i in range(10)]
    out = calibration_sign_test(eps)
    assert out["median_rho"] == pytest.approx(-1.0)
    assert out["n_negative"] == 10
    assert out["p_value"] < 0.01


def test_no_trend_gives_a_large_p_value():
    rng = np.random.default_rng(0)
    eps = [(rng.random(12), rng.random(12)) for _ in range(10)]
    assert calibration_sign_test(eps)["p_value"] > 0.05


def test_episodes_too_short_for_a_rank_correlation_are_skipped():
    eps = [(np.array([0.0, 1.0]), np.array([1.0, 0.0]))] * 3 + \
          [(np.arange(8, dtype=float), -np.arange(8, dtype=float))] * 4
    out = calibration_sign_test(eps)
    assert out["n_episodes_used"] == 4


def test_constant_coverage_episodes_are_skipped_not_counted_as_zero():
    # A constant series makes Spearman NaN; it must not be silently counted.
    eps = [(np.ones(8), np.arange(8, dtype=float))] * 2 + \
          [(np.arange(8, dtype=float), -np.arange(8, dtype=float))] * 5
    assert calibration_sign_test(eps)["n_episodes_used"] == 5
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/test_metrics.py -v -k "calibration or trend or episodes"
```

Expected: FAIL — `ImportError: cannot import name 'calibration_sign_test'`.

- [ ] **Step 3: Write the implementation**

```python
# appended to scripts/diversity/metrics.py
from typing import Dict, Sequence, Tuple
from scipy.stats import binomtest, spearmanr

__all__ += ["calibration_sign_test"]

_MIN_STEPS_FOR_RHO = 4


def calibration_sign_test(
    per_episode: Sequence[Tuple[np.ndarray, np.ndarray]]
) -> Dict[str, object]:
    """Per-episode Spearman rho(coverage, diversity), aggregated by a sign test.

    Args:
        per_episode: one (coverage, diversity) pair of equal-length step series
            per episode.

    Pooling all steps into one correlation would be pseudo-replication: steps
    within an episode are strongly autocorrelated, so the pooled p-value would
    be far too small. Episodes too short for a meaningful rank correlation, or
    with a constant series (Spearman undefined), are skipped rather than
    counted as no-trend.
    """
    rhos = []
    for coverage, diversity in per_episode:
        cov = np.asarray(coverage, dtype=np.float64)
        div = np.asarray(diversity, dtype=np.float64)
        ok = np.isfinite(cov) & np.isfinite(div)
        cov, div = cov[ok], div[ok]
        if cov.size < _MIN_STEPS_FOR_RHO:
            continue
        if np.ptp(cov) == 0 or np.ptp(div) == 0:
            continue
        rho = spearmanr(cov, div).statistic
        if np.isfinite(rho):
            rhos.append(float(rho))

    n = len(rhos)
    n_neg = int(sum(r < 0 for r in rhos))
    p = binomtest(n_neg, n, 0.5).pvalue if n > 0 else float("nan")
    return {
        "rhos": rhos,
        "median_rho": float(np.median(rhos)) if n else float("nan"),
        "n_negative": n_neg,
        "n_episodes_used": n,
        "p_value": float(p),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  -m pytest tests/diversity/ -v
```

Expected: 27 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/metrics.py tests/diversity/test_metrics.py
git commit -m "diversity: calibration sign test over per-episode rank correlations"
```

---

### Task 10: Stage-2 driver

**Files:**
- Create: `scripts/diversity/compute_diversity.py`

**Interfaces:**
- Consumes: `GridSpec`, `rasterize`, `region_masks` (Task 4); all of `metrics.py` (Tasks 5–9).
- Produces: `outputs/diversity/results/<model>_per_step.json` — one record per probe step with keys `episode`, `step`, `coverage`, `entropy_unobs`, `entropy_obs`, `iou_disagreement_unobs`, `iou_disagreement_obs`, `pixel_std_unobs`, `pixel_std_obs`, `lpips_pairwise`, `participation_ratio`, `cluster_count`, `bev_iou_per_hyp` (list[float]), `target_err_per_hyp` (list[float]).

- [ ] **Step 1: Write the driver**

```python
"""Stage 2: compute all diversity metrics from the Stage-1 dumps. CPU only."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.diversity.bev import GridSpec, rasterize, region_masks
from scripts.diversity.metrics import (
    mean_entropy_bits, iou_disagreement, pairwise_iou,
    participation_ratio, cluster_count, masked_pixel_std,
)


def process_step(step_dir: Path) -> dict:
    """One probe step -> one metric record. All K hypotheses share one grid."""
    obs = np.load(step_dir / "observed_occ.npz")
    occupancy = obs["occupancy"]
    grid = GridSpec(
        x_min=float(obs["x_min"]), z_min=float(obs["z_min"]),
        nx=occupancy.shape[1], nz=occupancy.shape[0],
        resolution=float(obs["resolution"]),
    )
    unobs, obs_mask = region_masks(occupancy)

    hyp_dirs = sorted(step_dir.glob("hyp_*"))
    masks = np.stack([
        rasterize(np.load(d / "pcd.npz")["arr_0"], grid) for d in hyp_dirs
    ])
    renders = np.stack([
        np.asarray(Image.open(d / "rgb.jpg"), dtype=np.float64) / 255.0
        for d in hyp_dirs
    ])

    meta = json.loads((step_dir / "meta.json").read_text())
    sim = pairwise_iou(masks, unobs)

    record = {
        "episode": meta["episode"],
        "step": meta["step"],
        "coverage": meta["coverage"],
        "entropy_unobs": mean_entropy_bits(masks, unobs),
        "entropy_obs": mean_entropy_bits(masks, obs_mask),
        "iou_disagreement_unobs": iou_disagreement(masks, unobs),
        "iou_disagreement_obs": iou_disagreement(masks, obs_mask),
        "participation_ratio": participation_ratio(sim),
        "cluster_count": cluster_count(sim),
    }

    # A step whose unobserved region is empty has no diversity to measure. Emit
    # NaN and let the aggregator drop it -- emitting 0.0 would pull the mean
    # down and manufacture a "low diversity" result out of explored steps.
    if unobs.sum() == 0:
        for key in ("entropy_unobs", "iou_disagreement_unobs", "participation_ratio"):
            record[key] = float("nan")

    record.update(appearance_metrics(renders, step_dir, grid, unobs, obs_mask))
    record.update(coverage_metrics(masks, step_dir, grid))
    return record
```

`appearance_metrics` projects each grid region mask into the probe view to build the per-pixel masks, then calls `masked_pixel_std` for each, returning `pixel_std_unobs` and `pixel_std_obs`. It also returns `lpips_pairwise` — the mean off-diagonal LPIPS over the K probe-view renders, computed **unmasked**, which is the only form in which LPIPS is well-defined (spec §4.4). Reuse the existing `lpips_distance` from `wm_baselines/agent/perception/metrics.py` rather than adding a dependency; it runs acceptably on CPU at K=10, but if it dominates Stage-2 runtime, move it behind a `--with-lpips` flag — it is a secondary aggregate, not a load-bearing metric.

`coverage_metrics` loads `gt_occ.npz` (already on the same grid spec) and `gt_target.npy`, and returns `bev_iou_per_hyp` — per-hypothesis IoU against the GT occupied set — and `target_err_per_hyp`, the distance from each hypothesis's semantic-peak back-projection to the GT target position.

Never silently skip a step that fails to load: count it and print the total, so the reported step counts are auditable against the dump directory in Task 11 Step 3.

- [ ] **Step 2: Run on the smoke dumps**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  scripts/diversity/compute_diversity.py \
    --dump-root outputs/diversity/smoke --model belief_3d \
    --out outputs/diversity/results 2>&1 | tail -20
```

Expected: a per-step JSON with finite entropy values and `participation_ratio` in `[1, K]`.

- [ ] **Step 3: Sanity-check the consistency control**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python -c "
import json, numpy as np
rs = json.load(open('outputs/diversity/results/belief_3d_per_step.json'))
u = np.array([r['entropy_unobs'] for r in rs], dtype=float)
o = np.array([r['entropy_obs'] for r in rs], dtype=float)
print('entropy unobserved:', np.nanmean(u), ' observed:', np.nanmean(o))
print('PR range:', np.nanmin([r['participation_ratio'] for r in rs]),
              np.nanmax([r['participation_ratio'] for r in rs]))
"
```

Expected: observed-region entropy materially below unobserved-region entropy. If observed entropy is comparable, the model is inconsistent where it has data — a real finding, and one to report rather than tune away.

- [ ] **Step 4: Run on the full sweep once Stage 1 finishes**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
for M in belief_3d dfot_vggt; do
  PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
    scripts/diversity/compute_diversity.py \
      --dump-root outputs/diversity/run --model $M \
      --out outputs/diversity/results
done
```

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/compute_diversity.py
git commit -m "diversity: stage-2 driver over dumped hypothesis artifacts"
```

---

### Task 11: Aggregation — Tables R1/R2 and Figure R1

**Files:**
- Create: `scripts/diversity/aggregate.py`

**Interfaces:**
- Consumes: `outputs/diversity/results/<model>_per_step.json` (Task 10); `best_of_k_curve`, `calibration_sign_test` (Tasks 8–9).
- Produces: `outputs/diversity/results/table_r1.md`, `table_r2.md`, `figure_r1.png`, `summary.json`.

- [ ] **Step 1: Write the aggregator**

Table R1, one row per model: entropy (unobs / obs), `1−`pairwise IoU (unobs / obs), masked pixel std (unobs / obs), unmasked pairwise LPIPS, participation ratio, cluster count — each as `mean ± std` over probe steps, with the contributing step count printed alongside. Table R2: BEV IoU vs GT at K=1 / mean-K / best-K, and target-localization error at K=1 / best-K, via `best_of_k_curve`.

Figure R1, three panels via Matplotlib `Agg`: (a) diversity vs. coverage, both models; (b) best-of-K vs. K; (c) qualitative — K hypothesis BEVs for one scene plus the per-cell entropy heatmap.

```python
# NaN handling is the correctness-critical part of this file: steps with an
# empty unobserved region were emitted as NaN by Task 10 precisely so they
# could be dropped here. Use np.nanmean/np.nanstd throughout, and report
# n_steps_used per cell so a dropped-step count is never invisible.
```

- [ ] **Step 2: Generate the outputs**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 MPLBACKEND=Agg \
/home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python \
  scripts/diversity/aggregate.py \
    --results outputs/diversity/results --out outputs/diversity/results 2>&1 | tail -30
```

- [ ] **Step 3: Verify episode counts against the dumps**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python -c "
import json, glob
s = json.load(open('outputs/diversity/results/summary.json'))
for m in ('belief_3d', 'dfot_vggt'):
    dumped = len(glob.glob(f'outputs/diversity/run/{m}/*/step_*'))
    print(m, 'dumped steps:', dumped, 'used:', s[m]['n_steps_used'])
"
```

Expected: `used` ≤ `dumped`, and the gap explained by empty-unobserved-region steps. An unexplained gap means steps are being dropped silently — fix before reporting.

- [ ] **Step 4: Inspect the figure**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && ls -la outputs/diversity/results/figure_r1.png
```

Open and check panel (c) actually shows visibly different hypothesis BEVs. If they look identical, revisit the Task 3 Step 3 reseeding check.

- [ ] **Step 5: Commit**

```bash
git add scripts/diversity/aggregate.py outputs/diversity/results/table_r1.md \
        outputs/diversity/results/table_r2.md outputs/diversity/results/summary.json
git commit -m "diversity: aggregate tables R1/R2 and figure R1"
```

---

### Task 12: Write-up and cleanup

**Files:**
- Create: `docs/diversity_evaluation.md`

**Interfaces:**
- Consumes: everything from Task 11.
- Produces: the reviewer-facing write-up.

- [ ] **Step 1: Write the results document**

Cover: the setting (30 short SPOC ObjectNav val episodes, K=10, T=0.5, GPU 4); the open-loop probe and why it is open-loop; Tables R1/R2 and Figure R1; and the method notes for each metric family.

State plainly, not as buried caveats:
- Best-of-K is monotone in K by construction and is reported descriptively; the structure claim rests on the participation ratio.
- Entropy alone cannot distinguish multimodality from per-cell noise, which is why the participation ratio is reported alongside it.
- Short episodes explore least, so the coverage dynamic range is compressed and §4.6 is the weakest result on this subset. If the calibration trend is flat, say so as a subset limitation rather than dropping the panel.
- A matched-magnitude noise null was descoped; note it as the natural strengthening if the reviewer presses.
- The K used, since entropy and participation ratio are both K-dependent.

- [ ] **Step 2: Draft the rebuttal paragraph**

Append a short paragraph citing R1/R2/F1 with the actual numbers, suitable for pasting into the response.

- [ ] **Step 3: Verify every number in the write-up against `summary.json`**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
PYTHONNOUSERSITE=1 /home/ubuntu/jhu-tianmin/miniconda3/envs/3d-belief/bin/python -m json.tool \
  outputs/diversity/results/summary.json
```

Read the write-up against this output line by line. No number appears in the document that is not in the JSON.

- [ ] **Step 4: Clean up disk**

```bash
cd /home/ubuntu/jhu-tianmin/zwen19/3d-belief && \
df -h . | tail -1 && \
rm -rf outputs/diversity/smoke && \
bash scripts/spmem/cleanup_disk.sh && \
df -h . | tail -1
```

Keep `outputs/diversity/run` until the write-up is final — regenerating it costs 3 GPU-hours.

- [ ] **Step 5: Commit**

```bash
git add docs/diversity_evaluation.md
git commit -m "diversity: results write-up and rebuttal paragraph"
```

---

## Schedule Mapping

| Spec window | Tasks |
|---|---|
| 0.0–0.5 | Task 1 (timing gate) |
| 0.5–2.0 | Tasks 2–3 (probe poses, Stage-1 harness, smoke) |
| 2.0–2.25 | Task 3 Step 4 — launch sweep |
| 2.25–5.0 | Tasks 4–9 (pure CPU, inside the sweep's shadow) |
| 5.0–5.5 | Task 10 (Stage-2 over full dumps) |
| 5.5–7.0 | Task 11 (tables, figure) |
| 7.0–8.5 | Task 12 (write-up) |
| 8.5–10.0 | Buffer, cleanup, commit |

## Stop-and-Report Conditions

Four failures invalidate the result rather than merely delaying it. In each case stop and report instead of working around it:

1. **Task 3 Step 3** — hypotheses byte-identical. The sampler is not consuming the reseeded RNG; every downstream number would be zero by construction.
2. **Task 6 Step 4** — the fixture gate fails. The participation ratio cannot separate structure from noise, so it cannot support the claim; the finding reverts to Tasks 4–5 only.
3. **Task 1 Step 3** — DFoT `render_goal_images` unimplemented in the nav interface. The baseline comparison needs redesign.
4. **Task 10 Step 3** — observed-region entropy comparable to unobserved. The model is inconsistent where it has data. Report it; do not retune temperature to hide it.
