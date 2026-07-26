#!/usr/bin/env python
"""Build SPOC adaptation clips for SpMem (stage 2 of 2, runs in `spmem` env).

Turns the ``.npz`` clips from ``build_spoc_clips.py`` into the mp4 pair +
caption that ``training/cogvideox_image_to_video_sft_ref.py`` expects, and emits
the ``videos.txt`` / ``trackings.txt`` / ``prompts.txt`` column files (which hold
absolute paths — SpMem's loader does not join them with ``--data_root``).

Video layout (see build_spoc_clips.py for the rationale):

    Vid.mp4          93 frames = 49 copies of the observed frame
                                 + the 44 real future frames
    Vid_masktarget.mp4  45 frames = point-cloud renders at poses t .. t+44

SpMem's own dataset slicing then reconstructs exactly the eval-time
conditioning: 5 identical cond frames, a single-frame reference set, and 44
target frames supervised against the real future.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SPMEM_ROOT = REPO_ROOT / "third_party" / "spmem"
sys.path.insert(0, str(SPMEM_ROOT))
sys.path.insert(0, str(SPMEM_ROOT / "tsdf"))

GEN_H, GEN_W = 480, 720
SQUARE = 480
X_OFF = (GEN_W - SQUARE) // 2
SOURCE_LEN = 49      # max_num_frames
FUTURE_LEN = 44      # needgen_frames = max_num_frames - cond_frames
DEFAULT_PROMPT = ("A video of an indoor home scene, the camera moves smoothly "
                  "through the room revealing furniture and walls.")


def letterbox(img240: np.ndarray) -> np.ndarray:
    from PIL import Image
    up = np.asarray(Image.fromarray(img240).resize((SQUARE, SQUARE), Image.BICUBIC))
    canvas = np.zeros((GEN_H, GEN_W, 3), dtype=np.uint8)
    canvas[:, X_OFF:X_OFF + SQUARE] = up
    return canvas


def render_intrinsics(K240: np.ndarray) -> np.ndarray:
    K = K240.copy().astype(np.float64)
    K[0, 0] *= 2.0
    K[1, 1] *= 2.0
    K[0, 2] = GEN_W / 2.0
    K[1, 2] = GEN_H / 2.0
    return K


def write_video(frames, path: Path, fps: int = 20) -> None:
    import imageio
    # Near-lossless: the adaptation target should not be limited by codec noise.
    with imageio.get_writer(path.as_posix(), fps=fps, codec="libx264",
                            quality=None, ffmpeg_params=["-crf", "10",
                                                         "-pix_fmt", "yuv420p"]) as w:
        for f in frames:
            w.append_data(np.ascontiguousarray(f.astype(np.uint8)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, required=True,
                    help="dir of .npz clips from build_spoc_clips.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config-out", type=Path, default=None,
                    help="dir for videos.txt/trackings.txt/prompts.txt "
                         "(default: <out>_config)")
    ap.add_argument("--point-radius", type=float, default=0.008)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true", default=True)
    # Rendering is the slow stage (~7.6 s/clip), so it shards across workers.
    # Shards render only; the column files (videos.txt/trackings.txt/prompts.txt)
    # must cover the WHOLE corpus, so they are written by a final unsharded pass
    # that skips the already-rendered clips.
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--no-columns", action="store_true",
                    help="skip writing videos.txt/trackings.txt/prompts.txt "
                         "(set on sharded workers)")
    args = ap.parse_args()

    from demo_da3 import render_tracking_maps_from_cache

    clips = sorted(args.clips.glob("*.npz"))
    if args.limit:
        clips = clips[: args.limit]
    if not clips:
        raise SystemExit(f"no clips in {args.clips}")
    all_clips = clips
    if args.num_shards > 1:
        clips = [c for i, c in enumerate(clips) if i % args.num_shards == args.shard]
        print(f"[render] shard {args.shard}/{args.num_shards}: "
              f"{len(clips)}/{len(all_clips)} clips", flush=True)
    else:
        print(f"[render] {len(clips)} clips", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    cfg_dir = args.config_out or Path(str(args.out) + "_config")
    cfg_dir.mkdir(parents=True, exist_ok=True)

    videos, trackings, prompts = [], [], []
    for i, cp in enumerate(clips):
        d = np.load(cp, allow_pickle=True)
        clip_id = str(d["clip_id"])
        cdir = args.out / clip_id
        vid_p = cdir / "Vid.mp4"
        trk_p = cdir / "Vid_masktarget.mp4"

        if not (args.skip_existing and vid_p.exists() and trk_p.exists()):
            cdir.mkdir(parents=True, exist_ok=True)
            frames = d["frames"]                       # (45,240,240,3)
            rel = d["rel_poses_c2w"].astype(np.float64)  # (45,4,4)
            K = render_intrinsics(d["intrinsics"])

            tracking, _ = render_tracking_maps_from_cache(
                d["points"], d["colors"], K, rel, GEN_H, GEN_W, args.point_radius)

            obs_lb = letterbox(frames[0])
            fut_lb = [letterbox(f) for f in frames[1:1 + FUTURE_LEN]]
            assert len(fut_lb) == FUTURE_LEN, f"{clip_id}: {len(fut_lb)} future frames"
            write_video([obs_lb] * SOURCE_LEN + fut_lb, vid_p)
            write_video(list(tracking[: FUTURE_LEN + 1]), trk_p)
            (cdir / "prompt.txt").write_text(args.prompt)

        # Only list clips whose pair actually exists — a truncated or failed
        # render must not end up in the trainer's column files.
        if vid_p.exists() and trk_p.exists():
            videos.append(str(vid_p.resolve()))
            trackings.append(str(trk_p.resolve()))
            prompts.append(args.prompt)
        else:
            print(f"[render] WARN: {clip_id} incomplete, excluded", flush=True)
        if (i + 1) % 25 == 0:
            print(f"[render] {i+1}/{len(clips)}", flush=True)

    if args.no_columns:
        print(f"[render] shard {args.shard} done: {len(videos)} clips rendered "
              "(columns skipped)", flush=True)
        return

    (cfg_dir / "videos.txt").write_text("\n".join(videos) + "\n")
    (cfg_dir / "trackings.txt").write_text("\n".join(trackings) + "\n")
    (cfg_dir / "prompts.txt").write_text("\n".join(prompts) + "\n")
    (cfg_dir / "manifest.json").write_text(json.dumps(
        {"n_clips": len(videos), "clips_src": str(args.clips)}, indent=2))
    print(f"[render] wrote {len(videos)} clips -> {args.out}\n"
          f"[render] columns -> {cfg_dir}", flush=True)


if __name__ == "__main__":
    main()
