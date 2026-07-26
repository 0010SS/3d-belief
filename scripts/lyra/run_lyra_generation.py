#!/usr/bin/env python
"""Phase A1b — generate 3D-CORE keyframes with Lyra-2. Runs in the `lyra2` env.

Consumes the per-step inputs written by ``build_lyra_trajectories.py`` and
produces the cache ``Lyra2ReplayModel`` replays:

    outputs/lyra_gen/<tag>/<task>/<episode>/<step>/keyframe_{0..7}.png
    outputs/lyra_gen/<tag>/<task>/<episode>/<step>/meta.json

Design: **drive Lyra's own inference script rather than reimplement it.**

``lyra2_custom_traj_inference.py`` already loads the checkpoint once and loops
over a directory of images with per-image ``<base>.npz`` trajectories and
``<base>.json`` captions, skipping samples whose output already exists. So this
driver stages every (episode, step) as one such "image", then executes that
module unmodified via ``runpy``. We therefore run Lyra exactly as its authors
do — no forked copy of the sampling loop to drift out of sync, resume for free,
and the model is paid for once instead of once per step.

The one thing we intercept is the final save. Lyra writes an H.264 mp4, and
re-decoding it would bake compression artifacts into the eight frames the
benchmark actually scores. Patching ``save_img_or_video`` at its source module
lets us write the keyframe PNGs straight from the lossless float tensor while
still emitting the mp4 for visual inspection. The patch is installed before the
inference module is executed, so its ``from ... import save_img_or_video`` binds
the patched function.

Scale (``room_comp`` only): Lyra expresses camera translations in the units of
the monocular depth it estimates from the first frame, not metres. ``stage
--align-scale`` computes r = median(Lyra's own DA3/MoGe depth) /
median(VGGT-SPOC depth) over the content region and scales the staged
translations by it. VGGT-SPOC, not GT depth — the baseline's information budget
is preserved. ``obj_comp`` and ``obj_perm`` are pure in-place rotations
(scale_mode "identity"), so nothing is scaled there.

Usage:
  python scripts/lyra/run_lyra_generation.py stage \
      --inputs outputs/lyra_inputs/obj_perm --staging outputs/lyra_staging/obj_perm
  python scripts/lyra/run_lyra_generation.py generate \
      --staging outputs/lyra_staging/obj_perm \
      --out outputs/lyra_gen/zeroshot/obj_perm
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
LYRA_ROOT = REPO_ROOT / "third_party" / "lyra" / "Lyra-2"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lyra_trajectories import (  # noqa: E402
    GEN_H, GEN_W, SQUARE, X_OFF, unfit_frame,
)

# Episode and step are joined into one staged basename; "__" cannot occur in a
# 3D-CORE episode name (they use single underscores), so the split is lossless.
SEP = "__"


# ── staging ──────────────────────────────────────────────────────────────────

def stage(args: argparse.Namespace) -> None:
    inputs = Path(args.inputs)
    staging = Path(args.staging)
    steps = sorted(p.parent for p in inputs.rglob("meta.json"))
    if not steps:
        raise SystemExit(f"No built steps under {inputs}. "
                         "Run scripts/lyra/build_lyra_trajectories.py first.")
    if args.num_shards > 1:
        steps = steps[args.shard::args.num_shards]

    for sub in ("images", "trajectories", "captions", "videos"):
        (staging / sub).mkdir(parents=True, exist_ok=True)

    aligner = None
    index = {}
    for step_dir in steps:
        meta = json.loads((step_dir / "meta.json").read_text())
        base = f"{meta['episode']}{SEP}{meta['step']}"
        shutil.copy2(step_dir / "first_frame.png", staging / "images" / f"{base}.png")
        shutil.copy2(step_dir / "captions.json", staging / "captions" / f"{base}.json")

        traj = dict(np.load(step_dir / "trajectory.npz"))
        if meta["scale_mode"] == "mono_align":
            if not args.align_scale:
                raise SystemExit(
                    f"{base} needs mono-depth scale alignment (max translation "
                    f"{meta['max_translation_m']:.2f} m) but --align-scale was not "
                    "passed. Generating with metric translations would put the "
                    "camera path in the wrong units.")
            if aligner is None:
                aligner = _ScaleAligner(args.da3_model_name)
            r = aligner.ratio(staging / "images" / f"{base}.png",
                              meta["vggt_median_depth"], meta["fit"])
            traj["w2c"] = traj["w2c"].copy()
            traj["w2c"][:, :3, 3] *= r
            meta["pose_scale_applied"] = r
        else:
            meta["pose_scale_applied"] = 1.0

        np.savez(staging / "trajectories" / f"{base}.npz", **traj)
        index[base] = {k: meta[k] for k in
                       ("episode", "step", "key_frames", "key_indices", "n_pad",
                        "fit", "num_frames", "scale_mode", "pose_scale_applied")}

    (staging / "index.json").write_text(json.dumps(index, indent=2))
    print(f"[lyra-gen] staged {len(index)} steps -> {staging}")
    if aligner is not None:
        rs = [v["pose_scale_applied"] for v in index.values()]
        print(f"[lyra-gen] pose_scale: min={min(rs):.3f} median="
              f"{float(np.median(rs)):.3f} max={max(rs):.3f}")


class _ScaleAligner:
    """r = median(Lyra's own first-frame depth) / median(VGGT-SPOC depth).

    Uses Lyra's DA3 + MoGe path so the ratio is computed against exactly the
    depth the generator will warp with.
    """

    def __init__(self, da3_model_name: str):
        os.chdir(LYRA_ROOT)
        sys.path.insert(0, str(LYRA_ROOT))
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
        self.moge = load_moge_model(dev).eval()

    def ratio(self, image_path: Path, vggt_median_depth: float, fit: str) -> float:
        if not vggt_median_depth:
            raise SystemExit(
                f"{image_path}: no VGGT median depth in the Phase A0 export, so "
                "the metric scale cannot be recovered. Re-run the export.")
        torch = self.torch
        rgb = torch.from_numpy(np.asarray(Image.open(image_path).convert("RGB")))
        _, depth_hw, _, mask_hw = self._infer(
            da3_model=self.da3, img_rgb_uint8=rgb, target_hw=(GEN_H, GEN_W))
        d, m = depth_hw.cpu().numpy(), mask_hw.cpu().numpy() > 0.5
        if fit == "letterbox":
            # The pad carries hallucinated depth; only the real frame counts.
            keep = np.zeros_like(m)
            keep[:, X_OFF:X_OFF + SQUARE] = True
            m &= keep
        if m.sum() < 100:
            raise SystemExit(f"{image_path}: DA3 produced almost no valid depth")
        return float(np.median(d[m]) / vggt_median_depth)


# ── generation ───────────────────────────────────────────────────────────────

def _install_keyframe_writer(index: dict, out_root: Path, video_dir: Path):
    """Patch save_img_or_video to also emit lossless keyframe PNGs."""
    import lyra_2._ext.imaginaire.visualize.video as vid

    original = vid.save_img_or_video

    def patched(sample_C_T_H_W_in01, save_fp_wo_ext, *a, **kw):
        original(sample_C_T_H_W_in01, save_fp_wo_ext, *a, **kw)
        base = Path(str(save_fp_wo_ext)).name
        entry = index.get(base)
        if entry is None:
            print(f"[lyra-gen] WARNING: no index entry for {base}; "
                  "keyframes not written")
            return
        # (C,T,H,W) in [0,1] -> (T,H,W,C) uint8, before any video codec.
        frames = (sample_C_T_H_W_in01.permute(1, 2, 3, 0)
                  .clamp(0, 1).mul(255).round().byte().cpu().numpy())
        out_dir = out_root / entry["episode"] / entry["step"]
        out_dir.mkdir(parents=True, exist_ok=True)
        n_gen = frames.shape[0]
        for k, f in enumerate(entry["key_frames"]):
            if f >= n_gen:
                raise RuntimeError(
                    f"{base}: keyframe {k} wants generated frame {f} but only "
                    f"{n_gen} were produced. num_frames mismatch between "
                    "build_lyra_trajectories.py and --num_frames.")
            Image.fromarray(unfit_frame(frames[f], entry["fit"])).save(
                out_dir / f"keyframe_{k}.png")
        (out_dir / "meta.json").write_text(json.dumps(
            {**entry, "generated_frames": int(n_gen)}, indent=2))
        print(f"[lyra-gen] wrote {len(entry['key_frames'])} keyframes -> {out_dir}")

    vid.save_img_or_video = patched


def generate(args: argparse.Namespace) -> None:
    staging = Path(args.staging).resolve()
    out_root = Path(args.out).resolve()
    index = json.loads((staging / "index.json").read_text())
    if not index:
        raise SystemExit(f"{staging}/index.json is empty; run `stage` first.")

    num_frames = {v["num_frames"] for v in index.values()}
    if len(num_frames) != 1:
        raise SystemExit(f"staged steps disagree on num_frames: {num_frames}")
    num_frames = num_frames.pop()

    todo = [b for b, v in index.items()
            if not (out_root / v["episode"] / v["step"] / "keyframe_0.png").exists()]
    print(f"[lyra-gen] {len(todo)}/{len(index)} steps still to generate")
    if not todo:
        return

    # The inference module resolves paths relative to cwd (e.g. the negative
    # prompt at checkpoints/text_encoder/negative_prompt.pt).
    os.chdir(LYRA_ROOT)
    sys.path.insert(0, str(LYRA_ROOT))
    _install_keyframe_writer(index, out_root, staging / "videos")

    argv = [
        "lyra2_custom_traj_inference",
        "--input_image_path", str(staging / "images"),
        "--trajectory_path", str(staging / "trajectories"),
        "--captions_path", str(staging / "captions"),
        "--output_path", str(staging / "videos"),
        "--experiment", args.experiment,
        "--checkpoint_dir", args.checkpoint_dir,
        "--num_frames", str(num_frames),
        "--num_samples", str(len(index)),
        "--seed", str(args.seed),
        "--guidance", str(args.guidance),
        "--shift", str(args.shift),
        "--num_sampling_step", str(args.num_sampling_step),
        # Translations are already in Lyra's depth units (see stage
        # --align-scale), so the CLI must not rescale them again. The default
        # is 1.1, which would silently stretch every path by 10%.
        "--pose_scale", "1.0",
        "--resolution", f"{GEN_H},{GEN_W}",
    ]
    if args.use_dmd:
        argv.append("--use_dmd")
    if args.offload:
        argv.append("--offload")
    argv += args.extra

    print("[lyra-gen] running:", " ".join(argv))
    sys.argv = argv
    runpy.run_module("lyra_2._src.inference.lyra2_custom_traj_inference",
                     run_name="__main__")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stage", help="build the flat staging dir Lyra loops over")
    s.add_argument("--inputs", required=True, help="outputs/lyra_inputs/<task>")
    s.add_argument("--staging", required=True)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--num-shards", type=int, default=1)
    s.add_argument("--align-scale", action="store_true",
                   help="required for room_comp; loads DA3+MoGe")
    s.add_argument("--da3-model-name",
                   default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    s.set_defaults(func=stage)

    g = sub.add_parser("generate", help="run Lyra-2 over the staged steps")
    g.add_argument("--staging", required=True)
    g.add_argument("--out", required=True, help="outputs/lyra_gen/<tag>/<task>")
    g.add_argument("--experiment", default="lyra2")
    g.add_argument("--checkpoint_dir", default="checkpoints/model")
    # 4242 is the RESULTS.md seed. scripts/rollouts/reasoning.sh defaults to 42;
    # every row here standardises on 4242.
    g.add_argument("--seed", type=int, default=4242)
    g.add_argument("--guidance", type=float, default=5.0)
    g.add_argument("--shift", type=float, default=5.0)
    g.add_argument("--num_sampling_step", type=int, default=35)
    g.add_argument("--use-dmd", action="store_true",
                   help="4-step distilled sampling; ~15x faster, lower fidelity")
    g.add_argument("--offload", action="store_true")
    g.add_argument("extra", nargs="*", help="extra flags passed through to Lyra")
    g.set_defaults(func=generate)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
