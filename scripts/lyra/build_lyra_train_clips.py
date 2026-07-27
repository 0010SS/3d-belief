#!/usr/bin/env python
"""Build the SPOC adaptation corpus for Lyra-2. Runs in the `lyra2` env.

Emits the on-disk layout ``lyra_2._src.datasets.radym.Radym`` expects:

    <out>/all_filter.lst
    <out>/rgb/<clip>.mp4                 81 frames, 480x832, already fitted
    <out>/pose/<clip>.npz                inds (81,), data (81,4,4) c2w
    <out>/intrinsics/<clip>.npz          inds (81,), data (81,4) [fx,fy,cx,cy]
    <out>/depth/<clip>.npz               inds (81,), data (81,480,832) float32
    <out>/framepack-caption-qwen3-chunk-80-overlap-0/<clip>.pkl
                                         {0: {"embedding": (512,4096) bf16}}

Four decisions, each made to keep training and evaluation seeing the same thing:

**81 frames = one chunk.** Lyra's own recipe uses >1000-frame web video, but the
dataloader takes a configurable ``sample_n_frames`` and 3D-CORE only ever runs
one or two chunks from a single observed frame. At 81 frames the conditioning
*is* the eval protocol — one first frame, no history — so unlike SpMem
(SPMEM.md §10.3) no video-authoring trick is needed. 65% of SPOC train episodes
are long enough.

**Depth is the first frame's, replicated.** ``lyra2_custom_traj_inference.py:487``
replicates the first frame's depth across all N frames at inference. The
training loader would happily read genuine per-frame depth, which the model can
never have at test time. We replicate instead, so the warp sees the same
(degrading-with-distance) signal in both regimes. ``--per-frame-depth`` is the
ablation.

**Depth comes from DA3, not from SPOC ground truth.** At inference Lyra warps
with its own DA3(+MoGe) estimate. Training on GT metric depth would hand the
model geometry it cannot have at eval. ``--gt-depth`` is the ablation.

**Frames are pre-fitted to 480x832 with the same letterbox used at eval.** The
dataloader would otherwise resize a 240x240 clip to ``sample_size`` and crop —
an anisotropic stretch, i.e. a different camera from the one the eval path
feeds. Register the dataset with ``sample_size = crop_size = [480, 832]`` so the
loader's transform is the identity.

Contamination: houses appearing in 3D-CORE are refused, reusing the guard from
``scripts/spmem/build_spoc_clips.py``. 42 of 4,691 train houses overlap.

Usage:
  python scripts/lyra/build_lyra_train_clips.py \
      --out outputs/lyra_train/clips --max-clips 2000
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LYRA2_ROOT = REPO_ROOT / "third_party/lyra/Lyra-2"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "spmem"))

from build_lyra_trajectories import GEN_H, GEN_W, fit_frame, fit_intrinsics  # noqa: E402

CLIP_LEN = 81           # 1 + 80: exactly one Lyra chunk
CAPTION_DIR = "framepack-caption-qwen3-chunk-80-overlap-0"
DEFAULT_CAPTION = ("A camera moves smoothly through an indoor room, showing "
                   "furniture, walls and floor in a consistent static scene.")


def load_spmem_helpers():
    """Reuse the trajectory reader and contamination guard already written."""
    from build_spoc_clips import Trajectory, core_houses  # noqa: E402
    return Trajectory, core_houses


# ── depth ────────────────────────────────────────────────────────────────────

class DepthSource:
    """DA3 depth on the fitted first frame, matching what inference will warp with."""

    def __init__(self, da3_model_name: str, use_moge: bool = True):
        import torch
        from lyra_2._src.inference.depth_utils import load_da3_model, load_moge_model
        from lyra_2._src.inference.lyra2_zoomgs_inference import (
            _da3_infer_depth_intrinsics_single,
        )
        self.torch = torch
        self._infer = _da3_infer_depth_intrinsics_single
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.da3 = load_da3_model(da3_model_name=da3_model_name,
                                  da3_model_path_custom=None, device=dev).eval()
        self.moge = load_moge_model(dev).eval() if use_moge else None

    def __call__(self, frame_480x832: np.ndarray) -> np.ndarray:
        t = self.torch.from_numpy(np.ascontiguousarray(frame_480x832))
        _, depth_hw, _, _ = self._infer(da3_model=self.da3, img_rgb_uint8=t,
                                        target_hw=(GEN_H, GEN_W))
        return depth_hw.float().cpu().numpy()


# ── captions ─────────────────────────────────────────────────────────────────

class CaptionEncoder:
    """T5/UMT5 embeddings in the pickle shape the loader expects."""

    def __init__(self):
        # UMT5EncoderModel resolves its weights relative to cwd, so this must run
        # from the Lyra-2 root (build_lyra_train_clips chdirs there).
        from lyra_2._src.inference.get_t5_emb import get_umt5_embedding
        self._encode = get_umt5_embedding

    def __call__(self, caption: str):
        import torch
        emb = self._encode(caption, device="cuda")
        if emb.dim() == 3:
            emb = emb[0]
        return {0: {"embedding": emb.to(dtype=torch.bfloat16).cpu()}}


# ── clip writing ─────────────────────────────────────────────────────────────

def write_clip(out: Path, clip_id: str, frames: np.ndarray, poses_c2w: np.ndarray,
               depth: np.ndarray, k4: np.ndarray, caption_blob, fps: int) -> None:
    import imageio.v3 as iio

    n = len(frames)
    inds = np.arange(n, dtype=np.int64)
    static_depth = bool(np.all(depth[0] == depth).item()) if len(depth) > 1 else True
    iio.imwrite(out / "rgb" / f"{clip_id}.mp4", frames, fps=fps, codec="libx264",
                macro_block_size=1, output_params=["-crf", "16", "-pix_fmt", "yuv420p"])
    np.savez(out / "pose" / f"{clip_id}.npz",
             inds=inds, data=poses_c2w.astype(np.float32))
    np.savez(out / "intrinsics" / f"{clip_id}.npz",
             inds=inds, data=np.repeat(k4[None], n, 0).astype(np.float32))
    # Depth is constant over time in the default (first-frame-replicated) mode,
    # and deflate cannot collapse the duplicates — its 32 KB window cannot see
    # repeats 1.6 MB apart, so 81 float16 planes cost ~17 MB per clip. Store a
    # single plane tagged inds == [-1]; scripts/lyra/patches/radym_static_depth.patch
    # teaches Radym to broadcast it. Falls back to per-frame storage whenever
    # the depth genuinely varies (--per-frame-depth).
    if static_depth:
        np.savez_compressed(out / "depth" / f"{clip_id}.npz",
                            inds=np.array([-1], dtype=np.int64),
                            data=depth[:1].astype(np.float16))
    else:
        np.savez_compressed(out / "depth" / f"{clip_id}.npz",
                            inds=inds, data=depth.astype(np.float16))

    # Every clip currently shares one fixed caption, so its 4 MB T5 embedding is
    # byte-identical across the corpus. Write it once and hard-link the rest.
    cap = out / CAPTION_DIR / f"{clip_id}.pkl"
    shared = out / CAPTION_DIR / "_shared.pkl"
    if not shared.exists():
        with open(shared, "wb") as f:
            pickle.dump(caption_blob, f)
    if not cap.exists():
        try:
            os.link(shared, cap)
        except OSError:
            with open(cap, "wb") as f:
                pickle.dump(caption_blob, f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj-root", type=Path,
                    default=REPO_ROOT / "data/all_rerendered_root/train")
    ap.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/lyra_train/clips")
    ap.add_argument("--stride", type=int, default=40,
                    help="frame stride between clips cut from one episode")
    ap.add_argument("--clips-per-episode", type=int, default=1)
    ap.add_argument("--max-clips", type=int, default=500,
                    help="depth dominates storage at ~54 MB/clip (float16)")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--episode-seed", type=int, default=4242)
    ap.add_argument("--fit", choices=("letterbox", "stretch"), default="letterbox")
    ap.add_argument("--pad-value", type=int, default=128)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--caption", default=DEFAULT_CAPTION)
    ap.add_argument("--da3-model-name",
                    default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    ap.add_argument("--gt-depth", action="store_true",
                    help="ablation: use SPOC ground-truth metric depth")
    ap.add_argument("--per-frame-depth", action="store_true",
                    help="ablation: real per-frame depth instead of replicating "
                         "the first frame's, which is what inference does")
    ap.add_argument("--allow-contaminated", action="store_true",
                    help="never used for reported numbers; makes the guard explicit")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    # Absolute everything before chdir: UMT5EncoderModel and DA3 resolve their
    # weights relative to cwd (./checkpoints/text_encoder/encoder.pth), so the
    # model loads only work from the Lyra-2 root.
    for attr in ("traj_root", "data_root", "out"):
        setattr(args, attr, getattr(args, attr).resolve())

    Trajectory, core_houses = load_spmem_helpers()
    excluded = set() if args.allow_contaminated else core_houses(args.data_root)
    print(f"[lyra-clips] 3D-CORE houses to exclude: {len(excluded)}")

    episodes = sorted(p for p in args.traj_root.iterdir() if p.is_dir())
    trajs, skipped_short, skipped_contam = [], 0, 0
    for p in episodes:
        t = Trajectory(p)
        if t.house is not None and t.house in excluded:
            skipped_contam += 1
            continue
        if t.n_frames < CLIP_LEN:
            skipped_short += 1
            continue
        trajs.append(t)
    print(f"[lyra-clips] usable episodes: {len(trajs)} "
          f"(contaminated {skipped_contam}, <{CLIP_LEN} frames {skipped_short})")

    random.Random(args.episode_seed).shuffle(trajs)
    if args.max_episodes:
        trajs = trajs[:args.max_episodes]
    if args.num_shards > 1:
        trajs = trajs[args.shard::args.num_shards]

    for sub in ("rgb", "pose", "intrinsics", "depth", CAPTION_DIR):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    import os
    os.chdir(LYRA2_ROOT)
    depth_src = None if args.gt_depth else DepthSource(args.da3_model_name)
    caption_blob = CaptionEncoder()(args.caption)
    k240 = np.array([[93.6, 0, 120.0], [0, 92.4, 120.0], [0, 0, 1.0]])
    kfit = fit_intrinsics(k240, args.fit)
    k4 = np.array([kfit[0, 0], kfit[1, 1], kfit[0, 2], kfit[1, 2]])

    written, houses = [], set()
    for t in trajs:
        if len(written) >= args.max_clips:
            break
        try:
            frames, poses = t.load()
        except Exception as e:                       # a few episodes have bad mp4s
            print(f"[lyra-clips] skip {t.name}: {e}")
            continue
        gt_depth = None
        if args.gt_depth:
            with np.load(t.path / "all_depths.npz") as d:
                gt_depth = d["depths"]

        starts = list(range(0, len(frames) - CLIP_LEN + 1, args.stride))
        for start in starts[:args.clips_per_episode]:
            if len(written) >= args.max_clips:
                break
            clip_id = f"{t.name}_t{start:04d}"
            if (args.out / "rgb" / f"{clip_id}.mp4").exists():
                written.append(clip_id)
                continue
            idx = slice(start, start + CLIP_LEN)
            fitted = np.stack([fit_frame(f, args.fit, args.pad_value)
                               for f in frames[idx]], 0)
            # Poses relative to the clip's first frame, so the trajectory origin
            # matches eval, where path_c2w[0] is the identity.
            rel = np.stack([np.linalg.inv(poses[start]) @ p for p in poses[idx]], 0)

            if args.gt_depth:
                from PIL import Image
                d0 = np.stack([np.asarray(Image.fromarray(gt_depth[start + i])
                                          .resize((GEN_W, GEN_H)))
                               for i in (range(CLIP_LEN) if args.per_frame_depth
                                         else [0] * CLIP_LEN)], 0)
            elif args.per_frame_depth:
                d0 = np.stack([depth_src(f) for f in fitted], 0)
            else:
                d0 = np.repeat(depth_src(fitted[0])[None], CLIP_LEN, 0)

            write_clip(args.out, clip_id, fitted, rel, d0, k4, caption_blob, args.fps)
            written.append(clip_id)
            houses.add(t.house)
            if len(written) % 25 == 0:
                print(f"[lyra-clips] {len(written)}/{args.max_clips}", flush=True)

    assert not (houses & excluded), "CONTAMINATION: a 3D-CORE house reached the clip set"
    (args.out / "all_filter.lst").write_text(
        "\n".join(f"{c}.mp4" for c in sorted(written)) + "\n")
    (args.out / "manifest.json").write_text(json.dumps({
        "clips": len(written), "houses": sorted(h for h in houses if h is not None),
        "clip_len": CLIP_LEN, "fit": args.fit, "pad_value": args.pad_value,
        "intrinsics_fxfycxcy": k4.tolist(),
        "depth_source": "gt" if args.gt_depth else "da3",
        "depth_mode": "per_frame" if args.per_frame_depth else "first_frame_replicated",
        "caption": args.caption, "excluded_houses": len(excluded),
    }, indent=2))
    print(f"[lyra-clips] wrote {len(written)} clips from {len(houses)} houses "
          f"-> {args.out}")
    print(f"[lyra-clips] contamination guard: PASS "
          f"({len(excluded)} 3D-CORE houses excluded)")


if __name__ == "__main__":
    main()
