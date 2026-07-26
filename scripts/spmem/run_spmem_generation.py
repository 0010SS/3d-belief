#!/usr/bin/env python
"""Phase A1 — run SpMem generation for exported 3D-CORE steps.

Runs in the `spmem` conda env. Consumes the ``.npz`` files written by
``export_spmem_inputs.py`` (Phase A0) and writes, per (episode, step), the 8
generated keyframes that ``SpMemReplayModel`` will feed back into the unmodified
3D-CORE metric path.

Design notes (see SPMEM.md):
  * The memory point cloud comes from the SPOC-finetuned VGGT (exported in A0),
    NOT from DA3 and NOT from GT depth — so SpMem gets exactly the geometry the
    DFoT-VGGT baseline gets.
  * Poses are already metric and relative to the current camera, so no sim3
    alignment is needed (SPMEM.md M3).
  * 240x240 frames are letterboxed into the central 480x480 of SpMem's native
    480x720 canvas. PyTorch3D's renderer forces the principal point to
    (W/2, H/2), which is exactly correct for a centred pad (SPMEM.md M4).
  * The 49-frame chunk holds the current pose for the 5 conditioning frames and
    traverses the imagination path over the remaining 44 (SPMEM.md M6).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SPMEM_ROOT = REPO_ROOT / "third_party" / "spmem"
sys.path.insert(0, str(SPMEM_ROOT))
sys.path.insert(0, str(SPMEM_ROOT / "tsdf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

GEN_H, GEN_W = 480, 720
SQUARE = 480          # the 240x240 frame upsampled 2x
X_OFF = (GEN_W - SQUARE) // 2   # 120
NUM_FRAMES = 49
COND_FRAMES = 5
REF_FRAMES = 10   # matches --ref_frames in the adaptation recipe
FIXED_PROMPT = ("A video of an indoor home scene, the camera pans smoothly "
                "through the room revealing furniture and walls.")


# ── letterbox helpers ────────────────────────────────────────────────────────

def letterbox(img240: np.ndarray) -> np.ndarray:
    """240x240 uint8 -> 480x720 uint8 with the frame centred (black side bars)."""
    up = np.asarray(Image.fromarray(img240).resize((SQUARE, SQUARE), Image.BICUBIC))
    canvas = np.zeros((GEN_H, GEN_W, 3), dtype=np.uint8)
    canvas[:, X_OFF:X_OFF + SQUARE] = up
    return canvas


def unletterbox(img480x720: np.ndarray) -> np.ndarray:
    """480x720 -> the central 480x480 crop, resized back to 240x240."""
    crop = img480x720[:, X_OFF:X_OFF + SQUARE]
    return np.asarray(Image.fromarray(crop).resize((240, 240), Image.BICUBIC))


def render_intrinsics(K240: np.ndarray) -> np.ndarray:
    """Scale the 240x240 intrinsics to the letterboxed 480x720 canvas.

    fx,fy scale by 2 (240->480). The principal point lands on (W/2, H/2) =
    (360, 240), which is what PyTorch3D's rasteriser assumes.
    """
    K = K240.copy().astype(np.float64)
    K[0, 0] *= 2.0
    K[1, 1] *= 2.0
    K[0, 2] = GEN_W / 2.0
    K[1, 2] = GEN_H / 2.0
    return K


# ── pose path resampling ─────────────────────────────────────────────────────

def resample_path(path_c2w: np.ndarray, n: int) -> np.ndarray:
    """Resample an (N,4,4) c2w path to n poses (slerp on R, lerp on t)."""
    from scipy.spatial.transform import Rotation as R, Slerp

    N = path_c2w.shape[0]
    if N == 1:
        return np.repeat(path_c2w, n, axis=0)
    src_t = np.linspace(0.0, 1.0, N)
    dst_t = np.linspace(0.0, 1.0, n)
    rots = R.from_matrix(path_c2w[:, :3, :3])
    slerp = Slerp(src_t, rots)
    out = np.repeat(np.eye(4)[None], n, axis=0)
    out[:, :3, :3] = slerp(dst_t).as_matrix()
    for i in range(3):
        out[:, i, 3] = np.interp(dst_t, src_t, path_c2w[:, i, 3])
    return out


def build_chunk_poses(path_c2w: np.ndarray):
    """49 poses: 5 static conditioning frames + 44 traversing the path."""
    n_gen = NUM_FRAMES - COND_FRAMES  # 44
    traj = resample_path(path_c2w, n_gen)
    poses = np.concatenate([np.repeat(path_c2w[:1], COND_FRAMES, axis=0), traj], axis=0)
    return poses.astype(np.float64)


def key_indices_to_frames(key_indices: np.ndarray, path_len: int) -> list[int]:
    """Map path indices of the 8 keyframes onto indices in the 49-frame chunk."""
    n_gen = NUM_FRAMES - COND_FRAMES
    if path_len <= 1:
        return [NUM_FRAMES - 1] * len(key_indices)
    out = []
    for ki in key_indices:
        frac = float(ki) / float(path_len - 1)
        out.append(COND_FRAMES + int(round(frac * (n_gen - 1))))
    return out


# ── model loading ────────────────────────────────────────────────────────────

def build_pipeline(model_path: str, checkpoint_path: str, device="cuda",
                   dtype=torch.bfloat16):
    from diffusers import (AutoencoderKLCogVideoX, CogVideoXDDIMScheduler,
                           CogVideoXDPMScheduler)
    from transformers import T5EncoderModel, T5Tokenizer
    from models.cogvideox_tracking_ref import (
        CogVideoXImageToVideoPipelineTracking,
        CogVideoXTransformer3DModelTrackingRef,
    )

    vae = AutoencoderKLCogVideoX.from_pretrained(model_path, subfolder="vae")
    text_encoder = T5EncoderModel.from_pretrained(model_path, subfolder="text_encoder")
    tokenizer = T5Tokenizer.from_pretrained(model_path, subfolder="tokenizer")
    transformer = CogVideoXTransformer3DModelTrackingRef.from_pretrained_2d(
        checkpoint_path, subfolder="transformer")
    transformer.requires_grad_(False)
    scheduler = CogVideoXDDIMScheduler.from_pretrained(model_path, subfolder="scheduler")

    pipe = CogVideoXImageToVideoPipelineTracking(
        vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        transformer=transformer, scheduler=scheduler)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing")
    pipe.transformer.eval(); pipe.text_encoder.eval(); pipe.vae.eval()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    import os as _os
    if _os.environ.get("SPMEM_OFFLOAD", "1") == "1":
        # The full pipeline (5B transformer + T5 text encoder + 3D VAE) plus the
        # 49-frame 480x720 VAE-encode activations do not fit a 44 GB L40S. Offload
        # keeps only the active component on GPU (SpMem itself targets ~80 GB).
        # accelerate's module hooks move each model to GPU on its forward — this
        # also covers the direct pipe.vae.encode() call in _generate.
        pipe.to(dtype=dtype)
        pipe.enable_model_cpu_offload(device=device)
        print("[gen] model CPU offload enabled (fits 44 GB GPUs)", flush=True)
    else:
        pipe.to(device, dtype=dtype)
    return pipe


def caption_for(rgb240: np.ndarray, qwen, tmpdir: Path) -> str:
    if qwen is None:
        return FIXED_PROMPT
    model, processor = qwen
    from qwen_vl_utils import process_vision_info
    p = tmpdir / "cap.png"
    Image.fromarray(rgb240).save(p)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(p)},
        {"type": "text", "text": "Describe this indoor scene in 40 words."}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(messages)
    inputs = processor(text=[text], images=imgs, videos=vids, padding=True,
                       return_tensors="pt").to("cuda")
    ids = model.generate(**inputs, max_new_tokens=96)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True,
                    help="Phase A0 output dir, e.g. outputs/spmem_inputs/obj_comp")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-path", default=str(SPMEM_ROOT / "ckpt" / "spmem_ckpt"))
    ap.add_argument("--checkpoint-path", default=None,
                    help="transformer dir; defaults to --model-path (zero-shot)")
    ap.add_argument("--qwen-path", default=str(SPMEM_ROOT / "ckpt" / "Qwen2.5-VL-7B-Instruct"))
    ap.add_argument("--caption-mode", choices=["qwen", "fixed"], default="qwen")
    ap.add_argument("--num-inference-steps", type=int, default=50)
    ap.add_argument("--guidance-scale", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--point-radius", type=float, default=0.008)
    ap.add_argument("--episodes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--save-debug", action="store_true",
                    help="also dump tracking maps + full 49-frame video")
    args = ap.parse_args()

    from demo_da3 import render_tracking_maps_from_cache

    steps = sorted(args.inputs.rglob("step_*.npz"))
    if args.episodes:
        keep = set(args.episodes)
        steps = [s for s in steps if s.parent.name in keep]
    steps = [s for i, s in enumerate(steps) if i % args.num_shards == args.shard]
    if args.limit:
        steps = steps[: args.limit]
    print(f"[gen] {len(steps)} steps to generate (shard {args.shard}/{args.num_shards})",
          flush=True)
    if not steps:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    tmpdir = args.out / "_tmp"; tmpdir.mkdir(exist_ok=True)

    qwen = None
    if args.caption_mode == "qwen":
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        print("[gen] loading Qwen2.5-VL for captioning ...", flush=True)
        qwen = (Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    args.qwen_path, torch_dtype="auto", device_map="auto"),
                AutoProcessor.from_pretrained(args.qwen_path))

    # Caption once per episode (the observation barely changes across steps and
    # this keeps the text condition constant within an episode).
    caption_cache: dict[str, str] = {}
    cap_file = args.out / "captions.json"
    if cap_file.exists():
        caption_cache = json.loads(cap_file.read_text())
    for s in steps:
        ep = s.parent.name
        if ep not in caption_cache:
            d = np.load(s, allow_pickle=True)
            caption_cache[ep] = caption_for(d["rgb"], qwen, tmpdir)
            print(f"[gen] caption[{ep}] = {caption_cache[ep][:80]}", flush=True)
    cap_file.write_text(json.dumps(caption_cache, indent=2))

    if qwen is not None:
        del qwen
        torch.cuda.empty_cache()

    print("[gen] loading SpMem pipeline ...", flush=True)
    _tl = time.time()
    pipe = build_pipeline(args.model_path, args.checkpoint_path or args.model_path)
    # NOTE: do NOT call enable_xformers_memory_efficient_attention() here — it
    # swaps CogVideoX's specialised attention processor (which splits the fused
    # text+visual sequence back apart) for a generic one that returns the whole
    # sequence, producing a 226-vs-17550 shape mismatch in the block residual.
    # CogVideoX already uses efficient torch SDPA by default.
    print(f"[gen] pipeline ready in {time.time()-_tl:.1f}s", flush=True)

    timings = []
    for si, npz_path in enumerate(steps):
        ep = npz_path.parent.name
        step_id = npz_path.stem
        out_dir = args.out / ep / step_id
        if args.skip_existing and (out_dir / "keyframe_7.png").exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)

        d = np.load(npz_path, allow_pickle=True)
        rgb240 = d["rgb"]
        pts, cols = d["points"], d["colors"]
        path_c2w = d["path_c2w"].astype(np.float64)
        key_idx = d["key_indices"]
        K_render = render_intrinsics(d["intrinsics"])

        chunk_poses = build_chunk_poses(path_c2w)
        frame_ids = key_indices_to_frames(key_idx, path_c2w.shape[0])

        t0 = time.time()
        tracking_frames, _ = render_tracking_maps_from_cache(
            pts, cols, K_render, chunk_poses, GEN_H, GEN_W, args.point_radius)
        t_render = time.time() - t0

        cond_img = letterbox(rgb240)
        cond_pil = [Image.fromarray(cond_img) for _ in range(COND_FRAMES)]
        # Match infer_stream.py: the first cond_frames tracking slots carry the
        # real conditioning frames, the rest carry the point-cloud renders.
        full_tracking = cond_pil + [Image.fromarray(f) for f in
                                    tracking_frames[COND_FRAMES:NUM_FRAMES]]
        full_tracking = full_tracking[:NUM_FRAMES]

        # Only one observation is available per 3D-CORE step (the agent resets
        # the world model each step). The adaptation clips set reference =
        # source[-ref_frames:] = REF_FRAMES copies of the observed frame, so we
        # replicate the single observation REF_FRAMES times here to match the
        # train-time conditioning exactly.
        ref1 = torch.from_numpy(cond_img).permute(2, 0, 1).float() / 255.0
        ref = ref1.unsqueeze(0).repeat(REF_FRAMES, 1, 1, 1)          # (R,3,H,W)
        ref = ref.unsqueeze(0).permute(0, 2, 1, 3, 4).to("cuda", torch.bfloat16)  # (1,3,R,H,W)

        t0 = time.time()
        video = _generate(pipe, caption_cache[ep], cond_pil, full_tracking, ref,
                          args.num_inference_steps, args.guidance_scale, args.seed)
        t_gen = time.time() - t0

        for k, fid in enumerate(frame_ids):
            frame = np.asarray(video[min(fid, len(video) - 1)])
            Image.fromarray(unletterbox(frame)).save(out_dir / f"keyframe_{k}.png")
        if args.save_debug:
            dbg = out_dir / "debug"; dbg.mkdir(exist_ok=True)
            for i, f in enumerate(full_tracking):
                f.save(dbg / f"tracking_{i:02d}.png")
            for i, f in enumerate(video):
                Image.fromarray(np.asarray(f)).save(dbg / f"gen_{i:02d}.png")
        (out_dir / "meta.json").write_text(json.dumps({
            "episode": ep, "step": step_id, "frame_ids": frame_ids,
            "key_indices": key_idx.tolist(), "n_points": int(pts.shape[0]),
            "render_s": round(t_render, 2), "generate_s": round(t_gen, 2),
            "num_inference_steps": args.num_inference_steps, "seed": args.seed,
        }, indent=2))
        timings.append(t_gen)
        print(f"[gen] {si+1}/{len(steps)} {ep}/{step_id} "
              f"render={t_render:.1f}s gen={t_gen:.1f}s "
              f"(mean gen {np.mean(timings):.1f}s)", flush=True)

    print(f"[gen] done. mean generate {np.mean(timings) if timings else 0:.1f}s", flush=True)


def _generate(pipe, prompt, cond_pil, tracking_pil, ref, steps, guidance, seed):
    """Single SpMem chunk, mirroring infer_stream.generate_chunk."""
    import time as _t
    from torchvision.transforms import functional as TF

    _t0 = _t.time()
    # enable_model_cpu_offload hooks fire on a module's .forward(), but vae.encode()
    # calls vae._encode() and bypasses that hook — so the VAE can still be on CPU
    # here. Put it on GPU explicitly for the manual encode (params are ~0.4 GB; the
    # heavy transformer/T5 stay offloaded, leaving room for the 49-frame encode).
    pipe.vae.to("cuda")
    tt = torch.stack([TF.to_tensor(im) for im in tracking_pil], 0)
    tt = tt.float().to("cuda", torch.bfloat16)
    maps = tt.unsqueeze(0).permute(0, 2, 1, 3, 4)
    print(f"    [_gen] encoding tracking maps {tuple(maps.shape)} ...", flush=True)
    with torch.no_grad():
        latent = pipe.vae.encode(maps).latent_dist.sample() * pipe.vae.config.scaling_factor
    tracking_maps = latent.permute(0, 2, 1, 3, 4)
    torch.cuda.empty_cache()
    print(f"    [_gen] VAE encode done in {_t.time()-_t0:.1f}s; starting denoise "
          f"({steps} steps)", flush=True)

    return pipe(
        prompt=prompt,
        negative_prompt=("The video is not of a high quality, it has a low resolution. "
                         "Watermark present in each frame. The background is solid. "
                         "Strange body and strange trajectory. Distortion."),
        video=cond_pil,
        num_videos_per_prompt=1,
        num_inference_steps=steps,
        num_frames=NUM_FRAMES,
        use_dynamic_cfg=True,
        guidance_scale=guidance,
        generator=torch.Generator().manual_seed(seed),
        tracking_maps=tracking_maps,
        tracking_video=tt[:COND_FRAMES],
        height=GEN_H, width=GEN_W,
        reference=ref,
    ).frames[0]


if __name__ == "__main__":
    main()
