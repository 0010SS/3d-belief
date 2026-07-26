#!/usr/bin/env python
"""Single-scene overfit check for the SpMem adaptation (runs in `spmem` env).

Generates from a clip the model was trained on and compares against that clip's
real future frames. If the adaptation loop is wired correctly, an overfit run
should reproduce the training scene closely; if it does not, nothing downstream
is worth running.

Emits per-frame PSNR/correlation plus a contact sheet
(``comparison.png``: tracking map / generated / ground truth) so the result can
be judged visually, not just numerically.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SPMEM_ROOT = REPO_ROOT / "third_party" / "spmem"
sys.path.insert(0, str(SPMEM_ROOT))
sys.path.insert(0, str(SPMEM_ROOT / "tsdf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_spmem_generation import (  # noqa: E402
    COND_FRAMES, GEN_H, GEN_W, NUM_FRAMES, REF_FRAMES, _generate, build_pipeline,
    letterbox, render_intrinsics, unletterbox,
)

DEFAULT_PROMPT = ("A video of an indoor home scene, the camera moves smoothly "
                  "through the room revealing furniture and walls.")


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse < 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=Path, required=True, help="clip .npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-path", default=str(SPMEM_ROOT / "ckpt" / "spmem_ckpt"))
    ap.add_argument("--checkpoint-path", default=None,
                    help="trained transformer dir; omit for the zero-shot baseline")
    ap.add_argument("--num-inference-steps", type=int, default=50)
    ap.add_argument("--guidance-scale", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--point-radius", type=float, default=0.008)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = ap.parse_args()

    from PIL import Image
    from demo_da3 import render_tracking_maps_from_cache

    args.out.mkdir(parents=True, exist_ok=True)
    d = np.load(args.clip, allow_pickle=True)
    frames = d["frames"]                          # (45,240,240,3) GT
    rel = d["rel_poses_c2w"].astype(np.float64)   # (45,4,4)
    K = render_intrinsics(d["intrinsics"])
    clip_id = str(d["clip_id"])
    print(f"[overfit] clip={clip_id} points={d['points'].shape[0]}")

    # Same 49-frame chunk layout the trainer sees: 5 static cond + 44 along path.
    chunk = np.concatenate([np.repeat(rel[:1], COND_FRAMES, axis=0), rel[1:45]], axis=0)
    assert chunk.shape[0] == NUM_FRAMES, chunk.shape

    tracking, _ = render_tracking_maps_from_cache(
        d["points"], d["colors"], K, chunk, GEN_H, GEN_W, args.point_radius)

    cond_img = letterbox(frames[0])
    cond_pil = [Image.fromarray(cond_img) for _ in range(COND_FRAMES)]
    full_tracking = cond_pil + [Image.fromarray(f) for f in
                                tracking[COND_FRAMES:NUM_FRAMES]]
    ref1 = torch.from_numpy(cond_img).permute(2, 0, 1).float() / 255.0
    ref = ref1.unsqueeze(0).repeat(REF_FRAMES, 1, 1, 1)
    ref = ref.unsqueeze(0).permute(0, 2, 1, 3, 4).to("cuda", torch.bfloat16)

    pipe = build_pipeline(args.model_path, args.checkpoint_path or args.model_path)
    video = _generate(pipe, args.prompt, cond_pil, full_tracking, ref,
                      args.num_inference_steps, args.guidance_scale, args.seed)

    # generated frame i (i>=COND_FRAMES) corresponds to GT frame i-COND_FRAMES+1
    rows, scores = [], []
    for i in range(COND_FRAMES, NUM_FRAMES):
        gt_idx = i - COND_FRAMES + 1
        if gt_idx >= len(frames):
            break
        gen = unletterbox(np.asarray(video[i]))
        gt = frames[gt_idx]
        p = psnr(gen, gt)
        c = np.corrcoef(gen.astype(float).ravel(), gt.astype(float).ravel())[0, 1]
        scores.append({"frame": i, "gt_index": int(gt_idx),
                       "psnr": round(float(p), 3), "corr": round(float(c), 4)})
        if gt_idx in (1, 11, 22, 33, 44):
            trk = unletterbox(np.asarray(full_tracking[i]))
            rows.append(np.concatenate([trk, gen, gt], axis=1))
        Image.fromarray(gen).save(args.out / f"gen_{gt_idx:02d}.png")
        Image.fromarray(gt).save(args.out / f"gt_{gt_idx:02d}.png")

    if rows:
        Image.fromarray(np.concatenate(rows, axis=0)).save(args.out / "comparison.png")

    mean_psnr = float(np.mean([s["psnr"] for s in scores])) if scores else 0.0
    mean_corr = float(np.mean([s["corr"] for s in scores])) if scores else 0.0
    (args.out / "scores.json").write_text(json.dumps(
        {"clip_id": clip_id, "checkpoint": args.checkpoint_path,
         "mean_psnr": mean_psnr, "mean_corr": mean_corr,
         "num_inference_steps": args.num_inference_steps,
         "per_frame": scores}, indent=2))

    print(f"[overfit] mean PSNR={mean_psnr:.2f}dB  mean corr={mean_corr:.4f}")
    print(f"[overfit] contact sheet (tracking | generated | GT) -> "
          f"{args.out/'comparison.png'}")
    print("[overfit] interpretation: a successful single-scene overfit should "
          "reach high PSNR and visually match the GT column.")


if __name__ == "__main__":
    main()
