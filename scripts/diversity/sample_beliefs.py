#!/usr/bin/env python
"""Stage 1 (GPU): draw K reseeded belief point-cloud samples from a single
observation per episode -- the diversity/calibration eval's sampler (Task E2).

Design (see docs/superpowers/plans/2026-07-27-hypothesis-diversity-eval.md v5):
diversity is a *conditional* property. One context frame ("kf0") conditions
one belief; we do not run an autoregressive trajectory. For each pinned
episode we:
  1. Build the 3D-Belief model ONCE (`BeliefTemporalRunner`, reused from
     scripts/vision_metrics/run_vision_predictions.py -- same hydra-override
     recipe as splat_belief/experiment/compare_samplers.py's build-once
     template).
  2. Draw K samples of `.sample(state_t=0, ctxt=kf0, trgt=kf1)`, one per
     seed (base_seed + k). Each draw deep-copies a pristine, never-mutated
     snapshot of the ema model and calls `reset_timestep()` first -- the
     same isolation pattern `_imagine_in_place`/`_imagine_along_path`
     (belief_3d_model.py:508,591) use via `copy.deepcopy(self.imagination_model)`,
     so K draws cannot contaminate each other.
  3. Dump `augmented_gaussians` (the full belief: observed context +
     imagined target) RAW -- means, per-point opacity, and per-point
     max-axis length (sqrt of the largest covariance eigenvalue) -- so
     Task F can apply/vary an opacity+scale filter offline, entirely on
     CPU, without a GPU rerun. An earlier version of this script baked in
     a fixed filter (opacity>1e-3, then voxel-downsampled to 2cm) before
     dumping; that couldn't be revisited without re-sampling, and review
     found the fixed thresholds needed revisiting more than once (see
     task-E2-report.md). GT clouds are still voxel-downsampled (2cm) since
     they have no opacity/scale semantics and are 10-20x larger.
  4. Back-project the GT scene from RAW depth/pose files SPOC ships per frame
     (`depth/frame_%04d_raw.npy`, `pose/frame_%04d_pose.npy`) for every frame
     the model did not observe -- i.e. every frame except kf0 itself (kf1/kf2
     poses are only imagination targets, their RGB is never ingested either)
     -- no VLM, no annotations. Poses are canonicalized into the same
     kf0-relative frame the model's own `render_poses` use (see
     `_canonical_c2w`'s docstring for the derivation).
  5. Dump the context camera pose (identity in the canonical frame, by
     construction) + normalized intrinsics per episode, so Task F can build
     the observed/unobserved frustum split without re-deriving either.

Stage 2 (CPU, offline, a separate task) computes every metric from the
dumped .npz files -- this script only dumps point clouds + a manifest, per
the two-stage discipline: metric bugs must not cost GPU time.

Usage: see scripts/diversity/run_sample_beliefs.sh (smoke/full-sweep wrapper).
"""
from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
VISION_METRICS_DIR = REPO_ROOT / "scripts" / "vision_metrics"
for _path in (REPO_ROOT, VISION_METRICS_DIR):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from common import (  # noqa: E402
    DEFAULT_ADJACENT_ANGLE,
    DEFAULT_ADJACENT_DISTANCE,
    DEFAULT_CHECKPOINT_ROOT,
    DEFAULT_DATASET_ROOT,
    EpisodeSpec,
    add_project_paths,
    episode_from_dict,
    read_json,
    write_json,
)
from run_vision_predictions import (  # noqa: E402
    BeliefTemporalRunner,
    build_dataset,
    load_episode_sample,
    make_autocast_ctx,
    release_cuda_memory,
)

DEFAULT_EPISODES_FILE = REPO_ROOT / "outputs" / "diversity" / "episodes.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "diversity" / "beliefs"
VOXEL_SIZE_M = 0.02  # 2 cm, per spec; disk is ~99% full
MIN_FREE_GB = 40


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-file", type=Path, default=DEFAULT_EPISODES_FILE,
                         help="episodes.json written by pin_episodes.py")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--stage", default="test")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-episodes", type=int, default=None,
                         help="Limit to the first N pinned episodes (smoke test). Default: all.")
    parser.add_argument("--k-hypotheses", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=4242)
    parser.add_argument("--zero-diversity-control", action="store_true",
                         help="Repeat hyp_00's seed K times instead of reseeding, to validate the "
                              "metric path end to end (TMD must read exactly 0 downstream).")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--skip-existing", action="store_true")

    parser.add_argument("--belief-checkpoint", type=Path, default=DEFAULT_CHECKPOINT_ROOT / "3d_belief_spoc.pt")
    parser.add_argument("--belief-sampling-steps", type=int, default=50)
    parser.add_argument("--belief-sampler", default="ddim")
    parser.add_argument("--belief-temperature", type=float, default=0.85)
    parser.add_argument("--belief-obj-permanence-mode", default="none", choices=("none", "opacity", "dps"))
    parser.add_argument("--belief-obj-permanence-observed-mode", default="live", choices=("none", "live"))
    parser.add_argument("--belief-d-semantic", type=int, default=512)
    parser.add_argument("--belief-d-semantic-reg", type=int, default=768)
    parser.add_argument("--belief-reg-model-name", default="dinov3_base")
    parser.add_argument("--belief-inference-dtype", default="fp32", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--dinov3-weights", type=Path,
                         default=DEFAULT_CHECKPOINT_ROOT / "dinov3_vitb16_pretrain_lvd1689m.pth")
    parser.add_argument("--adjacent-angle", type=float, default=DEFAULT_ADJACENT_ANGLE)
    parser.add_argument("--adjacent-distance", type=float, default=DEFAULT_ADJACENT_DISTANCE)
    return parser.parse_args()


def load_pinned_episodes(episodes_file: Path, limit: int | None) -> list[EpisodeSpec]:
    payload = read_json(episodes_file)
    episodes = [episode_from_dict(e) for e in payload["episodes"]]
    if limit is not None:
        episodes = episodes[:limit]
    return episodes


def check_disk_or_abort(min_free_gb: int = MIN_FREE_GB) -> None:
    import shutil

    free_gb = shutil.disk_usage(REPO_ROOT).free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"[sample_beliefs] ABORT: only {free_gb:.1f} GB free (< {min_free_gb} GB floor).")


def voxel_downsample(points: np.ndarray, voxel_size: float = VOXEL_SIZE_M) -> np.ndarray:
    """Voxel-downsample by averaging points that fall in the same voxel. Open3D-free
    (avoids a hard dependency + the libGL linkage issues noted for the spmem env)."""
    if points.shape[0] == 0:
        return points.astype(np.float32)
    keys = np.floor(points / voxel_size).astype(np.int64)
    # Unique voxel keys -> group average via np.add.at (order-independent, exact).
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((counts.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inverse, points.astype(np.float64))
    return (sums / counts[:, None]).astype(np.float32)


# AI2-THOR/SPOC on-disk poses are cam2world in AI2-THOR's own axis convention,
# NOT world2cam and NOT yet in the model's convention -- see
# SPOCDatasetSeq.read_frame (splat_belief/data_io/spoc_seq.py:308-314):
#   extrinsics = conversion @ inv(raw)      # "extrinsics" == world2cam, model convention
#   c2w = inv(extrinsics)
# Substituting: c2w = inv(conversion @ inv(raw)) = raw @ inv(conversion) = raw @ conversion
# (conversion is diagonal +-1, hence self-inverse). An earlier draft of this
# function treated the raw on-disk arrays as already being world2cam and
# skipped the axis conversion entirely -- confirmed wrong against the actual
# read_frame() derivation above, fixed here.
_AXIS_CONVERSION = np.diag([1.0, -1.0, -1.0, 1.0])


def _c2w_from_raw(raw_pose: np.ndarray) -> np.ndarray:
    """Raw on-disk `pose/frame_%04d_pose.npy` -> cam2world in the model's own
    axis convention (see derivation above)."""
    return raw_pose @ _AXIS_CONVERSION


def _canonical_c2w(raw_ref: np.ndarray, raw_i: np.ndarray) -> np.ndarray:
    """Camera-to-world of frame i, expressed in the frame where the reference
    frame (kf0, the model's context) is at identity -- i.e. the exact convention
    `render_poses`/`ctxt_c2w`/`trgt_c2w` use (spoc_seq.py: `render_poses[i] =
    inv(c2w_0) @ c2w_i`). Both inputs are RAW on-disk pose arrays (load with
    `np.load`, do not invert or convert before calling -- that happens here)."""
    c2w_ref = _c2w_from_raw(raw_ref)
    c2w_i = _c2w_from_raw(raw_i)
    return np.linalg.inv(c2w_ref) @ c2w_i


def backproject_frame_to_canonical(
    scene_dir: Path, frame_idx: int, raw_ref: np.ndarray, intrinsics_norm: np.ndarray,
    depth_min: float = 0.05, depth_max: float = 19.0,
) -> np.ndarray:
    """Back-project one frame's RAW depth (meters, already -- no /1000 needed;
    see frame_0000_raw.npy sanity check: range ~0.8-7.7m) into the kf0-relative
    canonical world frame, using the SAME normalized intrinsics
    (splat_belief.data_io.spoc_seq.Camera) the model itself is conditioned on.
    `depth_max=19.0` mirrors SPOCDatasetSeq.z_filter, the depth-validity bound
    already used elsewhere in this dataset's pipeline."""
    depth = np.load(scene_dir / "depth" / f"frame_{frame_idx:04d}_raw.npy").astype(np.float64)
    raw_i = np.load(scene_dir / "pose" / f"frame_{frame_idx:04d}_pose.npy")
    H, W = depth.shape
    fx = intrinsics_norm[0, 0] * W
    fy = intrinsics_norm[1, 1] * H
    cx = intrinsics_norm[0, 2] * W
    cy = intrinsics_norm[1, 2] * H
    v_idx, u_idx = np.mgrid[0:H, 0:W]
    valid = np.isfinite(depth) & (depth > depth_min) & (depth < depth_max)
    z = depth[valid]
    u = u_idx[valid].astype(np.float64)
    v = v_idx[valid].astype(np.float64)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1)
    canonical_c2w = _canonical_c2w(raw_ref, raw_i)
    pts_world = pts_cam @ canonical_c2w[:3, :3].T + canonical_c2w[:3, 3]
    return pts_world.astype(np.float32)


def build_gt_pointcloud(
    scene_dir: Path, episode: EpisodeSpec, intrinsics_norm: np.ndarray, num_scene_frames: int,
    frame_stride: int = 1,
) -> np.ndarray:
    """GT scene cloud from every scene frame the model did NOT observe -- i.e.
    every frame except kf0 (the only frame whose RGB was actually ingested;
    kf1/kf2 poses are merely imagination targets, never observed either).
    Per the plan doc's region-split design, "unobserved" means the rest of
    the GT scene extent, not just the two nearby keyframes -- so this covers
    the whole scene, not only kf1/kf2. No VLM, no task annotations."""
    raw_ref = np.load(scene_dir / "pose" / f"frame_{episode.kf0_idx:04d}_pose.npy")
    clouds = []
    for f in range(0, num_scene_frames, max(1, frame_stride)):
        if f == episode.kf0_idx:
            continue
        depth_path = scene_dir / "depth" / f"frame_{f:04d}_raw.npy"
        pose_path = scene_dir / "pose" / f"frame_{f:04d}_pose.npy"
        if not (depth_path.exists() and pose_path.exists()):
            continue
        pts = backproject_frame_to_canonical(scene_dir, f, raw_ref, intrinsics_norm)
        if pts.shape[0] > 0:
            clouds.append(pts)
    if not clouds:
        return np.zeros((0, 3), dtype=np.float32)
    return voxel_downsample(np.concatenate(clouds, axis=0))


def scene_diagonal(points: np.ndarray) -> float | None:
    if points.shape[0] == 0:
        return None
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    return float(np.linalg.norm(bbox_max - bbox_min))


def build_runner_args(args: argparse.Namespace) -> argparse.Namespace:
    """`BeliefTemporalRunner` expects a namespace shaped like
    run_vision_predictions.parse_args()'s output; assemble just the fields it
    reads (see BeliefTemporalRunner.__init__) rather than re-declaring its
    whole CLI surface here."""
    return argparse.Namespace(
        dataset_root=args.dataset_root,
        stage=args.stage,
        image_size=args.image_size,
        adjacent_angle=args.adjacent_angle,
        adjacent_distance=args.adjacent_distance,
        belief_checkpoint=args.belief_checkpoint,
        belief_sampling_steps=args.belief_sampling_steps,
        belief_sampler=args.belief_sampler,
        belief_temperature=args.belief_temperature,
        belief_obj_permanence_mode=args.belief_obj_permanence_mode,
        belief_obj_permanence_observed_mode=args.belief_obj_permanence_observed_mode,
        belief_d_semantic=args.belief_d_semantic,
        belief_d_semantic_reg=args.belief_d_semantic_reg,
        belief_reg_model_name=args.belief_reg_model_name,
        belief_inference_dtype=args.belief_inference_dtype,
        dinov3_weights=args.dinov3_weights,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Without these, cuDNN may pick different algorithms/accumulation
        # order across calls even with the same seed, so repeated draws
        # would not be bit-identical -- which would silently break the
        # zero-diversity control (K copies of one seed must give TMD
        # exactly 0). Matches compare_samplers.py:_run_single_scene's
        # existing precedent for the same reason.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def sample_episode_beliefs(
    runner: BeliefTemporalRunner,
    pristine_model: Any,
    dataset: Any,
    episode: EpisodeSpec,
    k_hypotheses: int,
    base_seed: int,
    output_root: Path,
    intrinsics_norm: np.ndarray,
    zero_diversity_control: bool,
) -> dict:
    sample = load_episode_sample(dataset, episode)
    kf1_local = episode.local_kf1
    render_indices = list(range(0, kf1_local + 1))

    ep_dir = output_root / episode.name
    hyp_records = []
    timings = []
    for k in range(k_hypotheses):
        seed = base_seed if zero_diversity_control else (base_seed + k)
        hyp_dir = ep_dir / f"hyp_{k:02d}"
        pcd_path = hyp_dir / "belief_pcd.npz"

        seed_everything(seed)
        model_copy = copy.deepcopy(pristine_model)
        model_copy.model.reset_timestep()

        inp = runner._make_input(sample, ctxt_idx=0, trgt_idx=kf1_local, render_indices=render_indices)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.time()
        with torch.no_grad(), make_autocast_ctx(runner.dtype):
            model_copy.sample(batch_size=1, inp=inp, state_t=0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.time() - started

        gaussians = model_copy.model.augmented_gaussians
        means = gaussians.means[0].detach().float()
        opacities = gaussians.opacities[0].detach().float()
        covariances = gaussians.covariances[0].detach().float()
        # Largest eigenvalue of the 3x3 covariance == squared max-axis length
        # -- the same quantity belief_3d_model.py:_extract_inc_pcd filters on
        # (occupancy_max_scale_m) to drop "oversize uncertainty blob" gaussians.
        # Symmetrize + CPU fallback mirrors belief_3d_model.py:export_scene's
        # comment ("Symmetrize and run on CPU to avoid flaky cusolver batched
        # eigvalsh") -- confirmed necessary here too: an unsymmetrized batched
        # GPU eigvalsh over the full ~32k-gaussian set raised, and the naive
        # try/except (fall back to all-NaN) silently zeroed the entire dump.
        covs_sym = 0.5 * (covariances + covariances.transpose(-1, -2))
        try:
            eig_max = torch.linalg.eigvalsh(covs_sym)[..., -1]
        except Exception:
            eig_max = torch.linalg.eigvalsh(covs_sym.detach().cpu())[..., -1].to(covs_sym.device)
        max_axis = torch.sqrt(eig_max.clamp_min(0))

        # Sanity-only filter (NaN/Inf), NOT an opacity/scale threshold: Task F
        # re-filters offline (opacity/scale thresholds, occupancy_max_range_m
        # decisions, etc.) from the per-point metadata dumped below, so a
        # GPU rerun is never needed to change the filter recipe. See
        # task-E2-report.md for why baking a fixed opacity+scale+range filter
        # in here (as an earlier version of this script did) was wrong: it
        # can't be revisited without re-running the model.
        finite = (
            torch.isfinite(means).all(dim=-1)
            & torch.isfinite(opacities)
            & torch.isfinite(max_axis)
        )
        points = means[finite].cpu().numpy()
        point_opacity = opacities[finite].cpu().numpy()
        point_max_axis_m = max_axis[finite].cpu().numpy()

        hyp_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pcd_path, points=points, opacity=point_opacity, max_axis_m=point_max_axis_m,
        )

        hyp_records.append({
            "k": k, "seed": seed, "elapsed_sec": elapsed,
            "n_points_raw": int(means.shape[0]), "n_points_dumped": int(points.shape[0]),
        })
        timings.append(elapsed)
        print(f"    hyp_{k:02d} seed={seed}: {elapsed:.2f}s, {means.shape[0]} raw -> {points.shape[0]} dumped "
              f"(opacity + max_axis_m included; no opacity/scale/range filter applied here)")

        del model_copy, gaussians, means, opacities, covariances
        release_cuda_memory()

    scene_dir = Path(dataset.scene_path_list[episode.scene_idx])
    num_scene_frames = int(dataset.num_frames_per_scene[episode.scene_idx])
    gt_points = build_gt_pointcloud(scene_dir, episode, intrinsics_norm, num_scene_frames)
    np.savez_compressed(ep_dir / "gt_pcd.npz", points=gt_points)

    # Context camera pose + intrinsics, in the SAME canonical (kf0-anchored)
    # frame the belief point clouds and the GT cloud both live in. The pose
    # is identity by construction (kf0 defines the canonical origin) -- dumped
    # explicitly anyway so Task F never has to re-derive that fact.
    fov_deg_x = float(np.degrees(2.0 * np.arctan(0.5 / float(intrinsics_norm[0, 0]))))
    fov_deg_y = float(np.degrees(2.0 * np.arctan(0.5 / float(intrinsics_norm[1, 1]))))
    context_info = {
        "ctxt_c2w_canonical": np.eye(4).tolist(),
        "intrinsics_normalized": {
            "fx": float(intrinsics_norm[0, 0]), "fy": float(intrinsics_norm[1, 1]),
            "cx": float(intrinsics_norm[0, 2]), "cy": float(intrinsics_norm[1, 2]),
        },
        "fov_deg_x": fov_deg_x,
        "fov_deg_y": fov_deg_y,
    }
    write_json(ep_dir / "context.json", context_info)

    manifest = {
        "episode": episode.to_dict(),
        "scene_dir": str(scene_dir),
        "k_hypotheses": k_hypotheses,
        "base_seed": base_seed,
        "zero_diversity_control": zero_diversity_control,
        "context_frame_idx": episode.kf0_idx,
        "goal_frame_idx": episode.kf1_idx,
        "num_scene_frames": num_scene_frames,
        "gt_excludes_frame_idx": episode.kf0_idx,
        "gt_n_points": int(gt_points.shape[0]),
        "gt_bbox_diagonal": scene_diagonal(gt_points),
        "context_path": str(ep_dir / "context.json"),
        "hypotheses": hyp_records,
        "mean_elapsed_sec_per_hypothesis": float(np.mean(timings)) if timings else None,
    }
    write_json(ep_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    args = parse_args()
    add_project_paths()

    episodes = load_pinned_episodes(args.episodes_file, args.num_episodes)
    print(f"[sample_beliefs] {len(episodes)} pinned episode(s) from {args.episodes_file}")
    if not episodes:
        raise RuntimeError("No episodes to sample; run pin_episodes.py first.")

    if args.skip_existing:
        episodes = [
            e for e in episodes
            if not (args.output_root / e.name / "manifest.json").exists()
        ]
        print(f"[sample_beliefs] {len(episodes)} episode(s) remaining after --skip-existing")

    dataset = build_dataset(args.dataset_root, args.stage, args.image_size, args.adjacent_angle, args.adjacent_distance)

    from splat_belief.data_io.spoc_seq import Camera as SpocCamera
    intrinsics_norm = SpocCamera(np.eye(4)).intrinsics

    print(f"[sample_beliefs] Building 3D-Belief model once (checkpoint={args.belief_checkpoint})...")
    t_build = time.time()
    runner = BeliefTemporalRunner(build_runner_args(args))
    print(f"[sample_beliefs] Model build took {time.time() - t_build:.1f}s")

    # Pristine, NEVER mutated: every one of the K x N draws deep-copies from this
    # single frozen snapshot, mirroring belief_3d_model.py's imagination_model pattern.
    pristine_model = copy.deepcopy(runner.trainer.ema.ema_model)

    all_timings: list[float] = []
    all_manifests = []
    for ep_idx, episode in enumerate(episodes):
        print(f"[sample_beliefs] episode {ep_idx + 1}/{len(episodes)}: {episode.name} (scene {episode.scene_idx})")
        check_disk_or_abort()
        manifest = sample_episode_beliefs(
            runner, pristine_model, dataset, episode,
            args.k_hypotheses, args.base_seed, args.output_root,
            intrinsics_norm, args.zero_diversity_control,
        )
        all_timings.extend(h["elapsed_sec"] for h in manifest["hypotheses"])
        all_manifests.append(manifest)

    summary = {
        "num_episodes": len(episodes),
        "k_hypotheses": args.k_hypotheses,
        "base_seed": args.base_seed,
        "zero_diversity_control": args.zero_diversity_control,
        "num_draws": len(all_timings),
        "mean_sec_per_belief": float(np.mean(all_timings)) if all_timings else None,
        "total_sec": float(np.sum(all_timings)) if all_timings else None,
        "episodes": [m["episode"]["name"] for m in all_manifests],
    }
    write_json(args.output_root / "run_summary.json", summary)
    print(f"[sample_beliefs] mean sec/belief over {len(all_timings)} draws: {summary['mean_sec_per_belief']:.2f}s")
    print(f"[sample_beliefs] wrote summary -> {args.output_root / 'run_summary.json'}")


if __name__ == "__main__":
    main()
