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
            wm.update_observation(obs, force_update=False)
            imagine_poses = tm.imagination_poses

            if args.skip_existing and npz_path.exists():
                step += 1
                done = tm.is_done()
                continue

            initial_pose = wm.initial_location["pose"]
            rel = np.stack([np.linalg.inv(initial_pose) @ p for p in imagine_poses], 0)
            key_idx, n_pad = select_key_poses(rel)
            key_poses = rel[key_idx]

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
