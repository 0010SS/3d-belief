#!/usr/bin/env python
"""Phase A0 — export SpMem generation inputs for 3D-CORE episodes.

Runs in the `3d-belief` env. For every (episode, step) of a 3D-CORE task this
reproduces exactly what ``DFoTVGGTModel`` sees at that step and dumps it to an
``.npz`` that the Phase-A1 generator (``spmem`` env) consumes.

Why this split: SpMem pins torch 2.7.1/diffusers 0.32/pytorch3d, which cannot
coexist with the `3d-belief` env. 3D-CORE is open-loop (the world model's output
never changes which observation comes next), so generation can be lifted out of
the rollout entirely. See SPMEM.md §4.2.

Fairness note: the exported memory point cloud comes from ``_inference_pcd`` on
the SPOC-finetuned VGGT — byte-identical to what DFoT-VGGT builds from the same
observation. SpMem therefore gets exactly the baseline's geometry, not GT depth.

Usage:
  python scripts/spmem/export_spmem_inputs.py --task obj_comp --out outputs/spmem_inputs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "third_party", "spoc"))
os.chdir(ROOT_DIR)
os.environ.setdefault("OBJAVERSE_DATA_DIR", "data/2023_07_28")
os.environ.setdefault("OBJAVERSE_HOUSES_DIR", "data/houses_2023_07_28")
os.environ.setdefault("XFORMERS_DISABLED", "1")
# wm_baselines.agent.vlm.object_detection raises at *import* time if this is
# unset. Phase A0 only exports generation inputs and never calls Gemini, so a
# placeholder is enough here. Phase B (metrics) needs a real key.
os.environ.setdefault("GEMINI_API_KEY", "unused-in-phase-a0")

from omegaconf import OmegaConf  # noqa: E402

from environment.stretch_controller import StretchController  # noqa: E402
from spoc_utils.constants.stretch_initialization_utils import STRETCH_ENV_ARGS  # noqa: E402
from wm_baselines.agent.perception.camera import Camera  # noqa: E402
from wm_baselines.utils.planning_utils import rotation_angle  # noqa: E402


TASKS = {
    "obj_comp": (
        "wm_baselines.task_manager.spoc_obj_completion_task_manager",
        "SpocObjCompletionTaskManager",
        "data/3d-core/object_completion",
    ),
    "room_comp": (
        "wm_baselines.task_manager.spoc_room_completion_task_manager",
        "SpocRoomCompletionTaskManager",
        "data/3d-core/room_completion",
    ),
    "obj_perm": (
        "wm_baselines.task_manager.spoc_obj_permanence_task_manager",
        "SpocObjPermanenceTaskManager",
        "data/3d-core/object_permanence",
    ),
}

# Matches wm_baselines/config/spoc_obj_completion_dfot_vggt_workspace.yaml
CAMERA_KW = dict(h=240, w=240, fx=93.6, fy=92.4, cx=120, cy=120, near=0.1, far=10.0)
ADJACENT_ANGLE = 0.523599  # 30 deg — dfot_vggt_model.yaml
ADJACENT_DISTANCE = 1.0
NUM_KEY_FRAMES = 8


def build_vggt_only_model(camera: Camera, vggt_ckpt: str):
    """Instantiate DFoTVGGTModel's VGGT half without loading the 7GB DFoT ckpt."""
    from wm_baselines.agent.perception.occupancy import OccupancyMap
    from wm_baselines.world_model.dfot_vggt_model import DFoTVGGTModel

    class _IdentityAlgo:
        """Stand-in for DFoT's algo.

        ``update_observation`` calls ``dfot_model.algo._normalize_x`` on the RGB
        tensor (dfot_vggt_model.py:307). Phase A0 exports the raw uint8 frame and
        never uses ``current_rgb``, so identity is fine here — and keeping the
        stub means the rest of ``update_observation`` (VGGT inference, occupancy
        integration) runs byte-identically to the real model.
        """

        @staticmethod
        def _normalize_x(x):
            return x

    class _VGGTOnly(DFoTVGGTModel):
        def _build_dfot_model(self):  # noqa: D102 - generation happens in Phase A1
            self.dfot_model = type("_Stub", (), {"algo": _IdentityAlgo()})()

        def _make_pcd_from_pointmap(self, *args, **kwargs):
            """Stash the scaled depth + preprocessed image on the way past.

            ``_inference_pcd`` already computes both and hands them to this
            method, so capturing them here lets ``memory_cloud_benchmark_K``
            rebuild the cloud without a second VGGT forward pass. The returned
            pcd is untouched, so ``scene_pcd`` — and therefore everything Phase B
            inherits — is byte-identical to the baseline's.
            """
            self._last_depth = kwargs.get("depth_map", None)
            self._last_image = kwargs.get("image", None)
            return super()._make_pcd_from_pointmap(*args, **kwargs)

    occ = dict(resolution=0.1, obstacle_height_thresh=-0.85, ceiling_height=1.5,
               max_range=3.0, flip_y=True)
    belief_occ = dict(resolution=0.1, obstacle_height_thresh=-0.12,
                      ceiling_height=1.0, max_range=3.0)
    return _VGGTOnly(
        obs_occupancy=OccupancyMap(**occ),
        belief_occupancy=OccupancyMap(**belief_occ),
        camera=camera,
        adjacent_angle=ADJACENT_ANGLE,
        adjacent_distance=ADJACENT_DISTANCE,
        dfot_model_checkpoint=None,
        dfot_repo_path=None,
        dfot_model_image_size=256,
        vggt_model_checkpoint=vggt_ckpt,
    )


def memory_cloud_benchmark_K(wm, camera: Camera):
    """Memory cloud for SpMem's tracking maps, in the BENCHMARK camera's geometry.

    Why this exists
    ---------------
    ``_inference_pcd`` unprojects VGGT's depth with VGGT's *own estimated*
    intrinsics and corrects only the metric scale with a scalar
    (dfot_vggt_model.py:475-495). A scalar slides points along VGGT's rays; it
    cannot change their directions. On this benchmark VGGT estimates a 88.4-deg,
    anisotropic camera (fx 266.1 / fy 222.4 at 518x518) where the true camera is
    104.1 deg and near-isotropic (202.0 / 199.4), so the cloud carries the wrong
    FOV. Rendered through the benchmark camera it shrinks to a 365x431 box inside
    the 480x480 band and fills only 68% of pixels: a self-render of the observed
    frame scores corr 0.71 / 18.0 dB instead of reproducing it.

    That is fatal for SpMem specifically, because the tracking maps are its
    conditioning signal and must line up with the observed frame and the query
    poses. Unprojecting the *same* VGGT depth with the benchmark intrinsics
    instead gives fill 1.000 and corr 0.993 / 30.9 dB.

    Depth is still exactly VGGT's prediction, with the same scalar metric
    correction. Only the ray directions change — to the intrinsics the benchmark
    itself uses when it back-projects the scored depth
    (spoc_obj_completion_task_manager.py:502). No privileged information is
    introduced, so SPMEM.md fairness invariant 3 still holds.

    This affects the generator's input only. ``wm.scene_pcd`` is left alone, so
    the geometry and metric path Phase B inherits stays identical to the
    DFoT-VGGT row (invariant 1).
    """
    depth = getattr(wm, "_last_depth", None)
    image = getattr(wm, "_last_image", None)
    if depth is None or image is None:
        raise RuntimeError(
            "VGGT depth/image were not captured — call wm.update_observation() "
            "first, and check that _VGGTOnly._make_pcd_from_pointmap still "
            "receives depth_map/image as keyword arguments.")

    dm = depth.detach().float().cpu().numpy() if hasattr(depth, "detach") else np.asarray(depth)
    im = image.detach().float().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
    dm = dm[0] if dm.ndim == 4 else dm            # (H,W,1) or (H,W)
    z = dm[..., 0] if dm.ndim == 3 else dm        # (H,W)
    im = im[0] if im.ndim == 4 else im            # (3,H,W)
    rgb = np.transpose(im, (1, 2, 0))             # (H,W,3), already in [0,1]

    H, W = z.shape
    s = W / float(camera.w)
    K = camera.intrinsics.astype(np.float64)
    fx, fy = K[0, 0] * s, K[1, 1] * s
    cx, cy = K[0, 2] * s, K[1, 2] * s

    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64),
                         np.arange(H, dtype=np.float64))
    pts = np.stack([(uu - cx) / fx * z, (vv - cy) / fy * z, z], -1).reshape(-1, 3)
    cols = rgb.reshape(-1, 3)

    keep = np.isfinite(pts).all(1) & (pts[:, 2] > 1e-6)
    return pts[keep].astype(np.float32), np.clip(cols[keep], 0.0, 1.0).astype(np.float32)


def select_key_poses(render_poses: np.ndarray, num_key_frames: int = NUM_KEY_FRAMES):
    """Replicate DFoTVGGTModel._imagine_along_path keyframe selection exactly.

    See wm_baselines/world_model/dfot_vggt_model.py:722-746.
    """
    key_idx = [0]
    z_prev = render_poses[0][:, 2][:3]
    t_prev = render_poses[0][:, 3][:3]
    n = len(render_poses)
    for i in range(1, n):
        cur = render_poses[i]
        z_i, t_i = cur[:, 2][:3], cur[:, 3][:3]
        ang = rotation_angle(z_prev, z_i)
        dist = float(np.linalg.norm(t_i - t_prev))
        if ang > ADJACENT_ANGLE or dist > ADJACENT_DISTANCE or i == n - 1:
            key_idx.append(i)
            z_prev, t_prev = z_i, t_i
    # _downsample_key_frame_indices (dfot_vggt_model.py:554)
    if len(key_idx) > num_key_frames:
        picks = np.floor(np.linspace(0, len(key_idx) - 1, num_key_frames)).astype(int)
        picks[-1] = len(key_idx) - 1
        key_idx = [int(key_idx[p]) for p in picks]
    n_pad = num_key_frames - len(key_idx)
    key_idx = key_idx + [key_idx[-1]] * max(0, n_pad)
    return key_idx, n_pad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), default="obj_comp")
    ap.add_argument("--out", type=Path, default=Path("outputs/spmem_inputs"))
    ap.add_argument("--vggt-ckpt", default="checkpoints/vggt_spoc.pt")
    ap.add_argument("--episodes", type=int, default=None, help="limit episode count")
    ap.add_argument("--episode-list", type=Path, default=None,
                    help="json file with an explicit list of episode indices")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    # obj_perm subsamples its 473 episodes down to `episode_sample_count` with
    # `episode_sample_seed` (spoc_obj_permanence_task_manager.py:61-74). Phase B
    # must sample the SAME subset or the observed frames will not be in this
    # export's hash index. Both default to the standardised 4242 (SPMEM.md 10.5)
    # rather than the task manager's fallback of 42.
    ap.add_argument("--episode-sample-seed", type=int, default=4242)
    ap.add_argument("--episode-sample-count", type=int, default=200)
    # `benchmark` unprojects VGGT's depth with the benchmark intrinsics so the
    # tracking maps line up with the observed frame (self-render corr 0.993 vs
    # 0.71). `vggt` reproduces the baseline's cloud and exists only as an
    # ablation. See memory_cloud_benchmark_K.
    ap.add_argument("--memory-intrinsics", choices=["benchmark", "vggt"],
                    default="benchmark")
    args = ap.parse_args()

    import importlib
    mod_name, cls_name, ep_root = TASKS[args.task]
    TaskManager = getattr(importlib.import_module(mod_name), cls_name)

    cfg = OmegaConf.create({
        "episode_root": ep_root,
        "adjacent_angle": 0.785,
        "adjacent_distance": 1.0,
        "num_steps": None,
        "occupancy_resolution": 0.1,
        "occupancy_obstacle_height_thresh": -0.12,
        "episode_sample_seed": args.episode_sample_seed,
        "episode_sample_count": args.episode_sample_count,
    })

    camera = Camera(**CAMERA_KW)
    controller = StretchController(**STRETCH_ENV_ARGS)
    tm = TaskManager(embodied_config=cfg, stretch_controller=controller)
    tm.set_camera(camera)
    print(f"[export] {args.task}: {len(tm.episodes)} episodes from {ep_root}", flush=True)

    wm = build_vggt_only_model(camera, args.vggt_ckpt)

    if args.episode_list is not None:
        ep_indices = json.loads(args.episode_list.read_text())
    else:
        ep_indices = list(range(len(tm.episodes)))
    if args.episodes is not None:
        ep_indices = ep_indices[: args.episodes]

    out_root = args.out / args.task
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = []

    for ep_idx in ep_indices:
        tm.reset(idx=ep_idx)
        ep_name = tm.current_ep_name
        ep_dir = out_root / ep_name
        ep_dir.mkdir(parents=True, exist_ok=True)
        max_steps = tm.num_steps if tm.num_steps else len(tm.observations)
        step = 0
        done = False
        while step < max_steps and not done:
            npz_path = ep_dir / f"step_{step:03d}.npz"
            # The agent resets the world model before every observation
            # (obj_comp_reasoning_agent.py:40) -> single-frame context.
            wm.reset()
            obs = tm.get_observation()

            # Test skip-existing BEFORE running VGGT. update_observation() is a
            # full VGGT forward pass; running it and only then noticing the step
            # is already on disk made resuming a 2,589-step export burn ~50 min
            # without producing a single new file. get_observation() above must
            # still run -- it is what advances the task state.
            if args.skip_existing and npz_path.exists():
                step += 1
                done = tm.is_done()
                continue

            wm.update_observation(obs, force_update=False)
            imagine_poses = tm.imagination_poses

            initial_pose = wm.initial_location["pose"]
            rel = np.stack([np.linalg.inv(initial_pose) @ p for p in imagine_poses], 0)
            key_idx, n_pad = select_key_poses(rel)
            key_poses = rel[key_idx]

            if args.memory_intrinsics == "benchmark":
                pts, cols = memory_cloud_benchmark_K(wm, camera)
            else:
                # Ablation only: the cloud carries VGGT's estimated FOV, so
                # tracking maps are shrunken/anisotropic. See
                # memory_cloud_benchmark_K for the measurements.
                pcd = wm.scene_pcd
                pts = np.asarray(pcd.points, dtype=np.float32)
                cols = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() \
                    else np.zeros_like(pts)

            np.savez_compressed(
                npz_path,
                rgb=obs["rgb"].astype(np.uint8),
                points=pts,
                colors=cols,
                key_poses_c2w=key_poses.astype(np.float32),
                key_indices=np.asarray(key_idx, dtype=np.int32),
                n_pad=np.int32(n_pad),
                path_c2w=rel.astype(np.float32),
                intrinsics=camera.intrinsics.astype(np.float32),
                episode=ep_name,
                step=np.int32(step),
            )
            manifest.append({"episode": ep_name, "step": step,
                             "npz": str(npz_path.relative_to(out_root)),
                             "n_points": int(pts.shape[0]),
                             "n_path": int(rel.shape[0])})
            step += 1
            done = tm.is_done()
        print(f"[export] {ep_name}: {step} steps", flush=True)

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[export] wrote {len(manifest)} step files -> {out_root}", flush=True)
    controller.controller.stop()


if __name__ == "__main__":
    main()
