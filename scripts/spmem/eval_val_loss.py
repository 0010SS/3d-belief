#!/usr/bin/env python
"""Deterministic held-out validation loss for a SpMem checkpoint.

Why this exists
---------------
The training loss printed by the trainer cannot show convergence. Each step draws
a random timestep and random noise, so the value mostly reports *which timestep
was sampled*. Measured on the single-scene overfit run: loss ROSE 20% while
generation quality clearly improved (+1.71 dB PSNR, corr 0.317 -> 0.582).

This removes every source of that variance:
  * fixed held-out clips (never trained on),
  * a fixed grid of timesteps rather than random ones,
  * noise drawn from a fixed seed, identical at every evaluation.

What remains is comparable across checkpoints, so the curve is readable. It is
also cheap: one forward pass per (clip, timestep) — no iterative denoising.

Usage:
  eval_val_loss.py --checkpoint <dir-with-transformer/> --clips <dir of .npz>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SPMEM_ROOT = REPO_ROOT / "third_party" / "spmem"
sys.path.insert(0, str(SPMEM_ROOT))
sys.path.insert(0, str(SPMEM_ROOT / "tsdf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_spmem_generation import (  # noqa: E402
    COND_FRAMES, GEN_H, GEN_W, NUM_FRAMES, letterbox, render_intrinsics,
)

FIXED_PROMPT = ("A video of an indoor home scene, the camera pans smoothly "
                "through the room revealing furniture and walls.")


def build(model_path: str, ckpt: str, device="cuda", dtype=torch.bfloat16):
    from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler
    from transformers import T5EncoderModel, T5Tokenizer
    from models.cogvideox_tracking_ref import CogVideoXTransformer3DModelTrackingRef

    vae = AutoencoderKLCogVideoX.from_pretrained(model_path, subfolder="vae").to(device, dtype)
    vae.enable_slicing(); vae.enable_tiling(); vae.eval()
    txt = T5EncoderModel.from_pretrained(model_path, subfolder="text_encoder").to(device, dtype).eval()
    tok = T5Tokenizer.from_pretrained(model_path, subfolder="tokenizer")
    tr = CogVideoXTransformer3DModelTrackingRef.from_pretrained_2d(ckpt, subfolder="transformer")
    tr = tr.to(device, dtype).eval()
    tr.requires_grad_(False)
    sched = CogVideoXDPMScheduler.from_pretrained(model_path, subfolder="scheduler")
    return vae, txt, tok, tr, sched


@torch.no_grad()
def clip_loss(npz, vae, txt, tok, tr, sched, timesteps, seed, device, dtype):
    from demo_da3 import render_tracking_maps_from_cache

    d = np.load(npz, allow_pickle=True)          # our own file; allow_pickle safe
    frames = d["frames"]
    rel = d["rel_poses_c2w"].astype(np.float64)
    K = render_intrinsics(d["intrinsics"])

    chunk = np.concatenate([np.repeat(rel[:1], COND_FRAMES, 0), rel[1:45]], 0)
    tracking, _ = render_tracking_maps_from_cache(
        d["points"], d["colors"], K, chunk, GEN_H, GEN_W, 0.008)

    obs = letterbox(frames[0])
    # target = 5 conditioning copies + the 44 real future frames, exactly the
    # layout training/dataset_ref.py assembles.
    tgt = [obs] * COND_FRAMES + [letterbox(f) for f in frames[1:1 + NUM_FRAMES - COND_FRAMES]]
    mt = [obs] * COND_FRAMES + list(tracking[1:1 + NUM_FRAMES - COND_FRAMES])

    def enc(seq):
        t = torch.from_numpy(np.stack(seq, 0)).permute(0, 3, 1, 2).float() / 255.0
        t = (t * 2 - 1).unsqueeze(0).permute(0, 2, 1, 3, 4).to(device, dtype)
        return vae.encode(t).latent_dist.sample() * vae.config.scaling_factor

    lat = enc(tgt).permute(0, 2, 1, 3, 4)
    trk = enc(mt).permute(0, 2, 1, 3, 4)

    ids = tok(FIXED_PROMPT, padding="max_length", max_length=226, truncation=True,
              return_tensors="pt").input_ids.to(device)
    emb = txt(ids)[0].to(dtype)

    # Fixed noise: identical tensor at every checkpoint, so differences reflect
    # the model rather than the draw.
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(lat.shape, generator=g).to(device, dtype)

    out = []
    for t in timesteps:
        tt = torch.tensor([t], device=device, dtype=torch.long)
        noisy = sched.add_noise(lat.float(), noise.float(), tt).to(dtype)
        pred = tr(hidden_states=noisy, encoder_hidden_states=emb, timestep=tt,
                  tracking_maps=trk, return_dict=False)[0]
        # v-prediction target, matching CogVideoX's parameterisation
        target = sched.get_velocity(lat.float(), noise.float(), tt)
        out.append(float(torch.nn.functional.mse_loss(pred.float(), target).item()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="dir containing transformer/")
    ap.add_argument("--clips", type=Path, default=Path("outputs/spmem_train/clips_holdout"))
    ap.add_argument("--model-path", default=str(SPMEM_ROOT / "ckpt" / "spmem_ckpt"))
    ap.add_argument("--timesteps", type=int, nargs="*",
                    default=[100, 300, 500, 700, 900])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=Path("outputs/spmem_train/val_loss.jsonl"))
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    clips = sorted(args.clips.glob("*.npz"))
    if not clips:
        raise SystemExit(f"no held-out clips in {args.clips}")
    dev, dt = "cuda", torch.bfloat16
    t0 = time.time()
    vae, txt, tok, tr, sched = build(args.model_path, args.checkpoint, dev, dt)

    per_clip, per_t = [], {t: [] for t in args.timesteps}
    for c in clips:
        L = clip_loss(c, vae, txt, tok, tr, sched, args.timesteps, args.seed, dev, dt)
        per_clip.append({"clip": c.stem, "loss": L, "mean": float(np.mean(L))})
        for t, v in zip(args.timesteps, L):
            per_t[t].append(v)
        print(f"  {c.stem[:44]:<44} mean {np.mean(L):.5f}", flush=True)

    rec = {
        "label": args.label or Path(args.checkpoint).name,
        "checkpoint": str(args.checkpoint),
        "n_clips": len(clips),
        "timesteps": args.timesteps,
        "mean_loss": float(np.mean([c["mean"] for c in per_clip])),
        "per_timestep": {str(t): float(np.mean(v)) for t, v in per_t.items()},
        "seconds": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"\n[val] {rec['label']}: mean held-out loss {rec['mean_loss']:.5f} "
          f"over {len(clips)} clips x {len(args.timesteps)} fixed timesteps "
          f"({rec['seconds']}s)")
    print(f"[val] per-timestep: " +
          "  ".join(f"t={t}:{v:.4f}" for t, v in rec["per_timestep"].items()))
    print(f"[val] appended -> {args.out}")


if __name__ == "__main__":
    main()
