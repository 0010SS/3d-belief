#!/usr/bin/env python
"""Task F -- Stage 2 (CPU only, no GPU): offline diversity + calibration
metrics driver for the single-observation K-hypothesis belief sweep.

Reads the `.npz`/`.json` dumps `sample_beliefs.py` (Stage 1, GPU) writes per
observation -- K raw, unfiltered belief point clouds (means + opacity +
max_axis_m), a back-projected GT cloud, and the context camera pose +
intrinsics -- and produces, per scene, a record with every number the
diversity/calibration write-up needs. No GPU, no model: everything here is
numpy/scipy over already-dumped arrays, so a metric bug never costs GPU time
and the filter/Omega recipe can be revisited without a rerun.

Frozen parameters (pre-registered before the N=40 sweep launched; see
`.superpowers/sdd/2026-07-27-hypothesis-diversity-eval/progress.md` --
do NOT change any of these after seeing results on real sweep data. A
post-hoc change is reported separately as exploratory, never folded into
the headline):
  - Filters: opacity >= 0.1, max_axis_m <= 0.3 m. No range cap, no border-px
    (occupancy_max_range_m/occupancy_border_px are near-field locality
    constraints for occupancy-grid ingestion, not validity filters -- see
    sample_beliefs.py's docstring for the full reasoning).
  - Omega = {GT-covered, from GT frame frusta+depth via ray-sweep} AND
    {NOT inside the context frustum}. Coverage is built by ray-marching, NEVER
    by proximity to GT surface points -- a proximity rule would silently
    exclude genuine hallucinations in swept-but-empty space (see the
    "Correction" section of task-E2-report.md for the concrete case this
    caught: scene 126's ratio moved from 0.658, wrong, to 0.309, corrected).
  - Ray-sweep parameters: 2x2 pixel subsample, 96 samples/ray, 10cm grid.
  - K=10, seeds 4242+k (enforced by the Stage-1 dump, not re-checked here).

Two-stage discipline: this script computes every metric. Stage 1
(sample_beliefs.py) never does. Validate against the zero-diversity control
(K identical draws from one seed) before trusting any real-sweep output --
it must give tmd_omega exactly 0 and participation_ratio exactly 1; if it
does not, the metric path is wrong and that is reported, not patched around
with a tolerance.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DIVERSITY_DIR = REPO_ROOT / "scripts" / "diversity"
for _p in (REPO_ROOT, DIVERSITY_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from bev import GridSpec, frustum_observed_mask  # noqa: E402 -- recovered verbatim, git show 296c9b4
from metrics import (  # noqa: E402
    affinity_from_distance,
    best_of_k,
    chamfer_distance,
    eigenvalue_diagnostics,
    pairwise_chamfer,
    participation_ratio,
    spread_error_ratio,
    tmd as tmd_fn,
)
from sample_beliefs import _canonical_c2w  # noqa: E402 -- reuse the pose-convention fix, do not re-derive

# ---------------------------------------------------------------------------
# Frozen parameters -- see module docstring. Do not tune these to move a
# number; a change made after seeing results is a separate, labeled
# exploratory analysis.
# ---------------------------------------------------------------------------
OPACITY_THRESH = 0.1
MAX_SCALE_M = 0.3
GRID_RES = 0.1
PIXEL_STRIDE = 2
N_RAY_SAMPLES = 96
GT_DEPTH_MIN, GT_DEPTH_MAX = 0.05, 19.0
SPOC_FX_NORM, SPOC_FY_NORM, SPOC_CX_NORM, SPOC_CY_NORM = 0.390, 0.385, 0.5, 0.5
GRID_PAD_M = 1.0


# ---------------------------------------------------------------------------
# Offline re-filtering of the raw Stage-1 dump.
# ---------------------------------------------------------------------------
def apply_filters(points: np.ndarray, opacity: np.ndarray, max_axis_m: np.ndarray) -> np.ndarray:
    """opacity >= 0.1 AND max_axis_m <= 0.3 m. No range cap, no border-px --
    see module docstring for why those two were dropped. `opacity`/
    `max_axis_m` were computed by sample_beliefs.py using the same formula
    `belief_3d_model.py:_extract_inc_pcd` uses (opacity, sqrt of the largest
    covariance eigenvalue); this just thresholds the already-derived values,
    it does not re-derive them.
    """
    mask = (opacity >= OPACITY_THRESH) & (max_axis_m <= MAX_SCALE_M)
    return points[mask]


# ---------------------------------------------------------------------------
# Omega: GT-covered (ray-swept) AND NOT context-observed.
# ---------------------------------------------------------------------------
def ctxt_max_valid_depth(scene_dir: Path, start_idx: int) -> float:
    """As far as the context frame's own single depth image actually saw --
    the principled `max_range_m` for "observed by the context frame",
    rather than a generic constant."""
    depth = np.load(scene_dir / "depth" / f"frame_{start_idx:04d}_raw.npy")
    valid = np.isfinite(depth) & (depth > GT_DEPTH_MIN) & (depth < GT_DEPTH_MAX)
    return float(depth[valid].max()) if valid.any() else GT_DEPTH_MAX


def build_grid(*point_sets: np.ndarray, pad: float = GRID_PAD_M, res: float = GRID_RES) -> GridSpec:
    non_empty = [p for p in point_sets if p.shape[0] > 0]
    if not non_empty:
        raise ValueError("build_grid: every point set is empty; cannot bound a grid")
    all_pts = np.concatenate(non_empty, axis=0)
    x_min, x_max = all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad
    z_min, z_max = all_pts[:, 2].min() - pad, all_pts[:, 2].max() + pad
    nx = max(1, int(np.ceil((x_max - x_min) / res)))
    nz = max(1, int(np.ceil((z_max - z_min) / res)))
    return GridSpec(x_min=x_min, z_min=z_min, nx=nx, nz=nz, resolution=res)


def build_ray_swept_gt_coverage(
    scene_dir: Path, ctxt_frame_idx: int, num_scene_frames: int, grid: GridSpec,
) -> np.ndarray:
    """"GT has coverage" = a GT frame's ray passed through or terminated in
    this ~10cm X-Z cell. Ray-marches from each non-context scene frame's
    camera position to each (pixel-subsampled) valid pixel's measured 3D
    endpoint, in the same canonical (kf0-anchored) frame the belief/GT
    clouds live in (via `_canonical_c2w`, the pose-convention fix already
    verified in sample_beliefs.py), and marks every sampled cell along the
    ray as covered.

    This is deliberately NOT proximity to GT surface points: a ray that
    swept through empty space on its way to a farther wall must count that
    space as "covered and confirmed empty," not "unknown" -- a belief
    hallucinating a wall there is a real, countable error, and a
    proximity-to-points rule would silently exclude exactly that failure
    mode (see module docstring's pointer to the correction this caught).
    """
    covered = np.zeros((grid.nz, grid.nx), dtype=bool)
    raw_ref = np.load(scene_dir / "pose" / f"frame_{ctxt_frame_idx:04d}_pose.npy")
    ts = np.linspace(0.0, 1.0, N_RAY_SAMPLES).astype(np.float32)

    for f in range(num_scene_frames):
        if f == ctxt_frame_idx:
            continue
        depth_path = scene_dir / "depth" / f"frame_{f:04d}_raw.npy"
        pose_path = scene_dir / "pose" / f"frame_{f:04d}_pose.npy"
        if not (depth_path.exists() and pose_path.exists()):
            continue
        depth_full = np.load(depth_path).astype(np.float32)
        H0, W0 = depth_full.shape
        depth = depth_full[::PIXEL_STRIDE, ::PIXEL_STRIDE]
        fx, fy = SPOC_FX_NORM * W0, SPOC_FY_NORM * H0
        cx, cy = SPOC_CX_NORM * W0, SPOC_CY_NORM * H0
        valid = np.isfinite(depth) & (depth > GT_DEPTH_MIN) & (depth < GT_DEPTH_MAX)
        if not valid.any():
            continue
        vs, us = np.nonzero(valid)
        vs_full, us_full = vs * PIXEL_STRIDE, us * PIXEL_STRIDE
        d = depth[vs, us].astype(np.float64)
        x_cam = (us_full.astype(np.float64) - cx) / fx * d
        y_cam = (vs_full.astype(np.float64) - cy) / fy * d
        endpoints_cam = np.stack([x_cam, y_cam, d], axis=1)

        raw_i = np.load(pose_path)
        canonical_c2w = _canonical_c2w(raw_ref, raw_i)
        R = canonical_c2w[:3, :3].astype(np.float32)
        t = canonical_c2w[:3, 3].astype(np.float32)
        endpoints_world = endpoints_cam.astype(np.float32) @ R.T + t
        delta = endpoints_world - t[None, :]

        samples_x = t[0] + ts[None, :] * delta[:, 0:1]
        samples_z = t[2] + ts[None, :] * delta[:, 2:3]
        mark_cells(samples_x.ravel(), samples_z.ravel(), grid, covered)
    return covered


def mark_cells(xs: np.ndarray, zs: np.ndarray, grid: GridSpec, out: np.ndarray) -> None:
    col = np.floor((xs - grid.x_min) / grid.resolution).astype(np.int64)
    row = np.floor((zs - grid.z_min) / grid.resolution).astype(np.int64)
    inside = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.nz)
    out[row[inside], col[inside]] = True


def in_mask2d(points: np.ndarray, grid: GridSpec, mask2d: np.ndarray) -> np.ndarray:
    """Boolean membership of each 3D point in a 2D X-Z boolean grid mask."""
    if points.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    col = np.floor((points[:, 0] - grid.x_min) / grid.resolution).astype(np.int64)
    row = np.floor((points[:, 2] - grid.z_min) / grid.resolution).astype(np.int64)
    inside = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.nz)
    result = np.zeros(points.shape[0], dtype=bool)
    result[inside] = mask2d[row[inside], col[inside]]
    return result


# ---------------------------------------------------------------------------
# Per-scene processing.
# ---------------------------------------------------------------------------
def process_episode(ep_dir: Path) -> dict[str, Any]:
    manifest = json.loads((ep_dir / "manifest.json").read_text())
    context = json.loads((ep_dir / "context.json").read_text())
    scene_dir = Path(manifest["scene_dir"])
    start_idx = manifest["context_frame_idx"]
    num_scene_frames = manifest["num_scene_frames"]

    gt_raw = np.load(ep_dir / "gt_pcd.npz")["points"]
    hyp_dirs = sorted(ep_dir.glob("hyp_*"))
    k_found = len(hyp_dirs)
    raw = [np.load(hd / "belief_pcd.npz") for hd in hyp_dirs]
    unfiltered = [d["points"] for d in raw]
    filtered = [apply_filters(d["points"], d["opacity"], d["max_axis_m"]) for d in raw]

    grid = build_grid(gt_raw, *unfiltered)
    gt_covered = build_ray_swept_gt_coverage(scene_dir, start_idx, num_scene_frames, grid)
    max_range = ctxt_max_valid_depth(scene_dir, start_idx)
    observed_2d = frustum_observed_mask(
        poses=[np.eye(4)], fov_deg=context["fov_deg_x"], grid=grid, max_range_m=max_range,
    )
    omega = gt_covered & ~observed_2d

    gt_in_omega = gt_raw[in_mask2d(gt_raw, grid, omega)]

    # Mutually-exclusive belief-point partition (post-filter, the set the
    # rest of this record is computed from): context-observed / never
    # covered by any GT camera / inside Omega. Reported so the "unfalsifiable
    # fraction" (never-covered) is visible in its own right, not just implied.
    in_ctx = [in_mask2d(c, grid, observed_2d) for c in filtered]
    in_gt_cov = [in_mask2d(c, grid, gt_covered) for c in filtered]
    n_total = sum(c.shape[0] for c in filtered)
    n_context_observed = sum(int(m.sum()) for m in in_ctx)
    n_never_covered = sum(int((~mc & ~mg).sum()) for mc, mg in zip(in_ctx, in_gt_cov))
    n_in_omega = sum(int((~mc & mg).sum()) for mc, mg in zip(in_ctx, in_gt_cov))

    clouds_omega = [c[in_mask2d(c, grid, omega)] for c in filtered]

    dist_matrix = pairwise_chamfer(clouds_omega)
    tmd_omega = tmd_fn(dist_matrix)
    cd_to_gt_values = [chamfer_distance(c, gt_in_omega) for c in clouds_omega]
    cd_to_gt_omega = float(np.nanmean(cd_to_gt_values))
    ratio = spread_error_ratio(tmd_omega, cd_to_gt_omega)
    best_cd = best_of_k(cd_to_gt_values)

    affinity = affinity_from_distance(dist_matrix)
    pr = participation_ratio(affinity)
    eig_diag = eigenvalue_diagnostics(affinity)

    return {
        "episode": manifest["episode"]["name"],
        "scene_idx": manifest["episode"]["scene_idx"],
        "scene_dir": str(scene_dir),
        "k_found": k_found,
        "grid": {"nx": grid.nx, "nz": grid.nz, "resolution": grid.resolution},
        "gt_covered_cells": int(gt_covered.sum()),
        "observed_cells": int(observed_2d.sum()),
        "omega_cells": int(omega.sum()),
        "n_gt_total": int(gt_raw.shape[0]),
        "n_gt_omega": int(gt_in_omega.shape[0]),
        "belief_partition": {
            "n_total": n_total,
            "context_observed": n_context_observed,
            "never_covered_by_gt": n_never_covered,
            "in_omega": n_in_omega,
        },
        "n_pts_omega_per_hyp": [int(c.shape[0]) for c in clouds_omega],
        "tmd_omega": tmd_omega,
        "cd_to_gt_omega": cd_to_gt_omega,
        "mean_cd": cd_to_gt_omega,  # explicit alias: cd_to_gt_omega IS the mean per-hyp Chamfer to GT
        "best_of_k_cd": best_cd,
        "spread_error_ratio": ratio,
        "participation_ratio": pr,
        "clipped_eigenvalue_mass": eig_diag["clipped_eigenvalue_mass"],
        "max_negative_eigenvalue": eig_diag["max_negative_eigenvalue"],
        "omega_point_count": n_in_omega,  # aggregation weight
        "failed": False,
    }


# ---------------------------------------------------------------------------
# Aggregation (per the frozen pre-registration). Computing this on a
# fixture/control is fine; running it against the real N=40 sweep before the
# sweep is confirmed complete is a separate, deliberate step -- see
# module docstring.
# ---------------------------------------------------------------------------
def weighted_mean_ratio(records: list[dict[str, Any]]) -> float:
    """Per-scene ratio weighted by that scene's omega_point_count. Records
    with a non-finite ratio or zero weight are excluded from the weighted
    sum (a zero-weight scene cannot contribute to a weighted mean without
    a 0/0 special case; a non-finite ratio has no weight to lend)."""
    ratios = np.array([r["spread_error_ratio"] for r in records if not r.get("failed")], dtype=np.float64)
    weights = np.array([r["omega_point_count"] for r in records if not r.get("failed")], dtype=np.float64)
    valid = np.isfinite(ratios) & (weights > 0)
    if not valid.any():
        return float("nan")
    return float(np.average(ratios[valid], weights=weights[valid]))


def unweighted_mean_ratio(records: list[dict[str, Any]]) -> float:
    ratios = np.array([r["spread_error_ratio"] for r in records if not r.get("failed")], dtype=np.float64)
    finite = ratios[np.isfinite(ratios)]
    return float(finite.mean()) if finite.size > 0 else float("nan")


def bootstrap_ci_weighted_ratio(
    records: list[dict[str, Any]], n_resamples: int = 10000, seed: int = 0,
) -> tuple[float, float]:
    """95% CI of the omega_point_count-weighted mean ratio via resampling
    SCENES with replacement (the true N is scenes, not points within a
    scene -- resampling points would understate the interval)."""
    usable = [r for r in records if not r.get("failed") and np.isfinite(r["spread_error_ratio"])]
    n = len(usable)
    if n == 0:
        return float("nan"), float("nan")
    ratios = np.array([r["spread_error_ratio"] for r in usable])
    weights = np.array([r["omega_point_count"] for r in usable], dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        w = weights[idx]
        if w.sum() <= 0:
            means[i] = float(ratios[idx].mean())
        else:
            means[i] = float(np.average(ratios[idx], weights=w))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(records)
    n_failed = sum(1 for r in records if r.get("failed"))
    omega_sizes = [r["omega_point_count"] for r in records if not r.get("failed")]
    scatter = [
        {"episode": r["episode"], "omega_point_count": r["omega_point_count"], "ratio": r["spread_error_ratio"]}
        for r in records if not r.get("failed")
    ]
    ci_lo, ci_hi = bootstrap_ci_weighted_ratio(records)
    return {
        "n_scenes_total": n_total,
        "n_scenes_failed": n_failed,
        "n_scenes_used": n_total - n_failed,
        "weighted_mean_ratio": weighted_mean_ratio(records),
        "unweighted_mean_ratio": unweighted_mean_ratio(records),
        "bootstrap_ci_95": {"lo": ci_lo, "hi": ci_hi},
        "omega_size_distribution": {
            "min": float(np.min(omega_sizes)) if omega_sizes else float("nan"),
            "median": float(np.median(omega_sizes)) if omega_sizes else float("nan"),
            "max": float(np.max(omega_sizes)) if omega_sizes else float("nan"),
        },
        "scatter_ratio_vs_omega_size": scatter,
    }


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep-root", type=Path, required=True, help="Directory of episode_* dumps from sample_beliefs.py")
    p.add_argument("--output", type=Path, required=True, help="Path to write per-scene records + aggregate JSON")
    return p.parse_args()


def run(sweep_root: Path, output_path: Path) -> dict[str, Any]:
    ep_dirs = sorted(sweep_root.glob("episode_*"))
    records: list[dict[str, Any]] = []
    n_failed = 0
    for ep_dir in ep_dirs:
        try:
            records.append(process_episode(ep_dir))
        except Exception as exc:  # noqa: BLE001 -- never silently skip a scene
            n_failed += 1
            print(f"[compute_diversity] FAILED {ep_dir.name}: {exc}")
            traceback.print_exc()
            records.append({
                "episode": ep_dir.name, "failed": True, "error": str(exc),
                "spread_error_ratio": float("nan"), "omega_point_count": 0,
            })
    result = {"records": records, "aggregate": aggregate(records)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"[compute_diversity] {len(ep_dirs)} scene(s), {n_failed} failed -> {output_path}")
    return result


def main() -> None:
    args = parse_args()
    run(args.sweep_root, args.output)


if __name__ == "__main__":
    main()
