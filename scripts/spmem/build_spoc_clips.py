#!/usr/bin/env python
"""Build SPOC adaptation clips for SpMem (stage 1 of 2, runs in `3d-belief` env).

Produces, per clip, the VGGT memory point cloud of a single observed frame plus
the relative camera path over the next 44 frames. Stage 2
(``render_spoc_clips.py``, `spmem` env) turns these into the mp4 pair that
SpMem's trainer expects.

Clip layout rationale
---------------------
3D-CORE resets the world model before every observation, so at eval time SpMem
sees exactly ONE observed frame (SPMEM.md §1.4). To adapt under the same
protocol *without patching SpMem's training code*, we author each training video
as 49 copies of the observed frame followed by the 44 real future frames. Then
SpMem's own dataset slicing
(``training/dataset_ref.py:VideoDatasetWithResizingTrackingWorldModel``) yields:

    source        = frames[0:49]   -> 49 copies of the observed frame
    cond_images   = source[-5:]    -> 5 copies of the observed frame
    reference     = source[-10:]   -> 10 copies of the observed frame
    video_target  = cond + frames[49:93]      -> real future 44 frames
    video_mt      = cond + tracking[1:45]     -> point-cloud renders

which is precisely the eval-time conditioning. The spatial-memory branch still
carries all the 3D information, so what the model learns to exploit is the
rendered memory — SpMem's actual contribution.

Contamination guard: any house appearing in 3D-CORE is refused.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "third_party", "spoc"))
os.chdir(ROOT_DIR)
os.environ.setdefault("GEMINI_API_KEY", "unused-in-clip-builder")

from PIL import Image  # noqa: E402

from wm_baselines.agent.perception.camera import Camera  # noqa: E402

CAMERA_KW = dict(h=240, w=240, fx=93.6, fy=92.4, cx=120, cy=120, near=0.1, far=10.0)
CLIP_FUTURE = 44          # frames generated per chunk (49 - 5 cond)
CLIP_LEN = CLIP_FUTURE + 1


def convert_pose(pose: np.ndarray) -> np.ndarray:
    """Same conversion the task managers apply (spoc_obj_completion_task_manager.py:224)."""
    pose = np.linalg.inv(pose)
    pose = np.diag([1, -1, -1, 1]) @ pose
    return np.linalg.inv(pose)


def core_houses(data_root: Path) -> set[int]:
    hs = set()
    for t in ("object_completion", "room_completion", "object_permanence"):
        d = data_root / "3d-core" / t
        if not d.exists():
            continue
        for e in d.iterdir():
            if not e.is_dir():
                continue
            m = json.loads((e / "trajectory_metadata.json").read_text())
            hid = str(m["house_id"])
            hs.add(int(hid.split("_")[-1]) if "index" in hid else int(hid))
    return hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-root", type=Path,
                    default=Path("data/spoc_trajectories_val"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("outputs/spmem_train/clips"))
    ap.add_argument("--vggt-ckpt", default="checkpoints/vggt_spoc.pt")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--trajectories", nargs="*", default=None,
                    help="explicit trajectory dir names (for the overfit test)")
    ap.add_argument("--allow-contaminated", action="store_true",
                    help="DANGER: disables the 3D-CORE house exclusion")
    args = ap.parse_args()

    excluded = set() if args.allow_contaminated else core_houses(args.data_root)
    print(f"[clips] excluding {len(excluded)} 3D-CORE houses", flush=True)

    trajs = sorted(p for p in args.traj_root.iterdir() if p.is_dir())
    if args.trajectories:
        keep = set(args.trajectories)
        trajs = [t for t in trajs if t.name in keep]

    selected = []
    for t in trajs:
        m = re.match(r"house_(\d+)_episode", t.name)
        if not m:
            continue
        h = int(m.group(1))
        if h in excluded:
            continue
        n = len(list((t / "rgb").glob("*.png")))
        if n >= CLIP_LEN:
            selected.append((t, h, n))
    print(f"[clips] {len(selected)} usable trajectories "
          f"(>= {CLIP_LEN} frames, contamination-free)", flush=True)
    if not selected:
        raise SystemExit("no usable trajectories")

    # VGGT-only world model — identical geometry to the DFoT-VGGT baseline.
    sys.argv = [sys.argv[0]]
    from scripts.spmem.export_spmem_inputs import build_vggt_only_model
    camera = Camera(**CAMERA_KW)
    wm = build_vggt_only_model(camera, args.vggt_ckpt)

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    n_clips = 0
    for tdir, house, n in selected:
        rgb_files = sorted((tdir / "rgb").glob("*.png"))
        pose_files = sorted((tdir / "pose").glob("*.npy"))
        assert len(rgb_files) == len(pose_files), tdir
        poses = np.stack([convert_pose(np.load(str(f))) for f in pose_files], 0)

        for start in range(0, n - CLIP_LEN + 1, args.stride):
            if args.max_clips and n_clips >= args.max_clips:
                break
            clip_id = f"{tdir.name}_t{start:04d}"
            out_npz = args.out / f"{clip_id}.npz"
            if out_npz.exists():
                n_clips += 1
                continue
            idx = list(range(start, start + CLIP_LEN))
            frames = np.stack(
                [np.asarray(Image.open(str(rgb_files[i])).convert("RGB")) for i in idx], 0)

            # Memory from the single observed frame, via SPOC-finetuned VGGT.
            wm.reset()
            wm.update_observation(
                {"rgb": frames[0], "pose": poses[idx[0]]}, force_update=False)
            pcd = wm.scene_pcd
            pts = np.asarray(pcd.points, dtype=np.float32)
            cols = (np.asarray(pcd.colors, dtype=np.float32)
                    if pcd.has_colors() else np.zeros_like(pts))

            rel = np.stack([np.linalg.inv(poses[idx[0]]) @ poses[i] for i in idx], 0)
            np.savez_compressed(
                out_npz,
                frames=frames.astype(np.uint8),
                points=pts, colors=cols,
                rel_poses_c2w=rel.astype(np.float32),
                intrinsics=camera.intrinsics.astype(np.float32),
                house=np.int32(house), clip_id=clip_id,
            )
            manifest.append({"clip_id": clip_id, "house": house,
                             "traj": tdir.name, "start": start,
                             "n_points": int(pts.shape[0])})
            n_clips += 1
        print(f"[clips] {tdir.name}: total {n_clips}", flush=True)
        if args.max_clips and n_clips >= args.max_clips:
            break

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    houses = sorted({m["house"] for m in manifest})
    assert not (set(houses) & excluded), "CONTAMINATION: 3D-CORE house in clip set"
    print(f"[clips] wrote {len(manifest)} clips over {len(houses)} houses -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
