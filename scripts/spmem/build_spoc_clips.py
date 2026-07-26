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

Two trajectory layouts are supported (auto-detected per directory):

``dirs``        ``data/spoc_trajectories_val/<traj>/{rgb/*.png, pose/*.npy}``
``rerendered``  ``data/all_rerendered_root/train/<traj>/{rgb_trajectory.mp4,
                all_poses.npz}`` — the SPOC re-rendered *train* split, which is
                the corpus ``dfot_finetune_spoc.ckpt`` was finetuned on. Adapting
                on it removes the train-vs-val corpus asymmetry documented in
                SPMEM.md §10.2.

Contamination guard: any house appearing in 3D-CORE is refused.
"""
from __future__ import annotations

import argparse
import json
import os
import random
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


class Trajectory:
    """One SPOC trajectory, normalising the two on-disk layouts.

    ``n_frames`` is read from cheap metadata so the (large) RGB payload is only
    decoded for trajectories that actually get used.
    """

    def __init__(self, path: Path):
        self.path = path
        self.name = path.name
        m = re.search(r"house_(\d+)_episode", path.name)
        self.house = int(m.group(1)) if m else None
        if (path / "rgb").is_dir():
            self.layout = "dirs"
            self._rgb_files = sorted((path / "rgb").glob("*.png"))
            self._pose_files = sorted((path / "pose").glob("*.npy"))
            self.n_frames = min(len(self._rgb_files), len(self._pose_files))
        elif (path / "all_poses.npz").exists():
            self.layout = "rerendered"
            # np.load on an npz is lazy: reading .shape of one member does not
            # decompress the 9 MB depth array next to it.
            with np.load(path / "all_poses.npz") as p:
                self.n_frames = int(p["poses"].shape[0])
        else:
            self.layout = None
            self.n_frames = 0

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        """-> (frames (N,240,240,3) uint8, poses (N,4,4) c2w in task-manager convention)."""
        if self.layout == "dirs":
            n = self.n_frames
            frames = np.stack([np.asarray(Image.open(str(f)).convert("RGB"))
                               for f in self._rgb_files[:n]], 0)
            poses = np.stack([convert_pose(np.load(str(f)))
                              for f in self._pose_files[:n]], 0)
        elif self.layout == "rerendered":
            import imageio.v3 as iio
            frames = np.asarray(iio.imread(self.path / "rgb_trajectory.mp4"))
            with np.load(self.path / "all_poses.npz") as p:
                raw = p["poses"]
            n = min(len(frames), len(raw))
            frames, raw = frames[:n], raw[:n]
            poses = np.stack([convert_pose(r) for r in raw], 0)
        else:
            raise ValueError(f"unrecognised trajectory layout: {self.path}")
        assert len(frames) == len(poses), f"{self.name}: {len(frames)} rgb vs {len(poses)} pose"
        return frames, poses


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
    ap.add_argument("--max-episodes", type=int, default=None,
                    help="cap the number of trajectories used (sampled with "
                         "--episode-seed so the corpus is reproducible)")
    ap.add_argument("--episode-seed", type=int, default=4242)
    ap.add_argument("--clips-per-episode", type=int, default=None,
                    help="cap clips taken from any one trajectory, so a long "
                         "episode cannot dominate the corpus")
    ap.add_argument("--trajectories", nargs="*", default=None,
                    help="explicit trajectory dir names (for the overfit test)")
    # Sharding splits the *selected* trajectory list, so every shard sees the
    # same corpus definition and the union is exactly the unsharded corpus.
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--allow-contaminated", action="store_true",
                    help="DANGER: disables the 3D-CORE house exclusion")
    args = ap.parse_args()

    excluded = set() if args.allow_contaminated else core_houses(args.data_root)
    print(f"[clips] excluding {len(excluded)} 3D-CORE houses", flush=True)

    print(f"[clips] scanning {args.traj_root} ...", flush=True)
    trajs = sorted(p for p in args.traj_root.iterdir() if p.is_dir())
    if args.trajectories:
        keep = set(args.trajectories)
        trajs = [t for t in trajs if t.name in keep]

    # Sample trajectories BEFORE the (per-directory) metadata read: the train
    # split has ~49k episodes and stat-ing every one is the slow part.
    if args.max_episodes and len(trajs) > args.max_episodes:
        # Over-sample 3x so that trajectories dropped by the house filter or the
        # frame-count filter can be replaced without a second pass.
        rng = random.Random(args.episode_seed)
        pool = trajs[:]
        rng.shuffle(pool)
        trajs = pool[: args.max_episodes * 3]

    selected = []
    for t in trajs:
        traj = Trajectory(t)
        if traj.house is None or traj.layout is None:
            continue
        if traj.house in excluded:
            continue
        if traj.n_frames >= CLIP_LEN:
            selected.append(traj)
        if args.max_episodes and len(selected) >= args.max_episodes:
            break
    print(f"[clips] {len(selected)} usable trajectories "
          f"(>= {CLIP_LEN} frames, contamination-free, "
          f"layout={selected[0].layout if selected else '?'})", flush=True)
    if not selected:
        raise SystemExit("no usable trajectories")

    if args.num_shards > 1:
        # --max-clips is a per-shard budget once sharded, so divide it here to
        # keep the total corpus size equal to the unsharded run.
        if args.max_clips:
            args.max_clips = -(-args.max_clips // args.num_shards)
        selected = [t for i, t in enumerate(selected)
                    if i % args.num_shards == args.shard]
        print(f"[clips] shard {args.shard}/{args.num_shards}: "
              f"{len(selected)} trajectories, max_clips={args.max_clips}", flush=True)

    # VGGT-only world model — identical geometry to the DFoT-VGGT baseline.
    sys.argv = [sys.argv[0]]
    from scripts.spmem.export_spmem_inputs import (build_vggt_only_model,
                                                   memory_cloud_benchmark_K)
    camera = Camera(**CAMERA_KW)
    wm = build_vggt_only_model(camera, args.vggt_ckpt)

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    n_clips = 0
    for ti, traj in enumerate(selected):
        starts = list(range(0, traj.n_frames - CLIP_LEN + 1, args.stride))
        if args.clips_per_episode:
            starts = starts[: args.clips_per_episode]
        # Skip the RGB decode entirely when every clip of this trajectory is
        # already on disk (makes re-runs cheap and the job resumable).
        pending = [s for s in starts
                   if not (args.out / f"{traj.name}_t{s:04d}.npz").exists()]
        n_clips += len(starts) - len(pending)
        if not pending:
            continue
        if args.max_clips and n_clips >= args.max_clips:
            break

        frames_all, poses = traj.load()

        for start in pending:
            if args.max_clips and n_clips >= args.max_clips:
                break
            clip_id = f"{traj.name}_t{start:04d}"
            out_npz = args.out / f"{clip_id}.npz"
            idx = list(range(start, start + CLIP_LEN))
            frames = frames_all[idx]

            # Memory from the single observed frame, via SPOC-finetuned VGGT.
            wm.reset()
            wm.update_observation(
                {"rgb": frames[0], "pose": poses[idx[0]]}, force_update=False)
            # Benchmark-intrinsics unprojection, exactly as Phase A0 does it —
            # the adaptation memory MUST be built the same way as the eval memory
            # or the model learns to read a differently-warped tracking map.
            pts, cols = memory_cloud_benchmark_K(wm, camera)

            rel = np.stack([np.linalg.inv(poses[idx[0]]) @ poses[i] for i in idx], 0)
            np.savez_compressed(
                out_npz,
                frames=frames.astype(np.uint8),
                points=pts, colors=cols,
                rel_poses_c2w=rel.astype(np.float32),
                intrinsics=camera.intrinsics.astype(np.float32),
                house=np.int32(traj.house), clip_id=clip_id,
            )
            manifest.append({"clip_id": clip_id, "house": traj.house,
                             "traj": traj.name, "start": start,
                             "n_points": int(pts.shape[0])})
            n_clips += 1
        if (ti + 1) % 25 == 0 or ti + 1 == len(selected):
            print(f"[clips] {ti+1}/{len(selected)} trajectories, {n_clips} clips",
                  flush=True)
        if args.max_clips and n_clips >= args.max_clips:
            break

    # Rebuild the manifest from what is actually on disk, so a resumed run does
    # not emit a manifest covering only the clips written this invocation.
    fresh = {m["clip_id"]: m for m in manifest}
    full = []
    for p in sorted(args.out.glob("*.npz")):
        cid = p.stem
        if cid in fresh:
            full.append(fresh[cid])
            continue
        m = re.match(r"(?P<traj>.*house_(?P<house>\d+)_episode.*)_t(?P<start>\d{4})$", cid)
        if not m:
            print(f"[clips] WARN: cannot parse clip id {cid}, skipping in manifest")
            continue
        full.append({"clip_id": cid, "house": int(m.group("house")),
                     "traj": m.group("traj"), "start": int(m.group("start"))})

    # Shards share an output dir, so each writes its own manifest rather than
    # racing on one file. render_spoc_clips.py globs *.npz and does not read
    # these, so they are informational / for the contamination audit.
    name = "manifest.json" if args.num_shards == 1 \
        else f"manifest.shard{args.shard:02d}.json"
    (args.out / name).write_text(json.dumps(full, indent=2))
    houses = sorted({m["house"] for m in full})
    assert not (set(houses) & excluded), "CONTAMINATION: 3D-CORE house in clip set"
    print(f"[clips] {len(full)} clips total over {len(houses)} houses "
          f"({len(manifest)} new this run) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
