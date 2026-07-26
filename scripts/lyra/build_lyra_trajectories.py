#!/usr/bin/env python
"""Phase A1a — turn the shared Phase A0 export into Lyra-2 inference inputs.

Reads ``outputs/spmem_inputs/<task>/<episode>/step_*.npz`` — the
generator-agnostic export written by ``scripts/spmem/export_spmem_inputs.py``,
which reproduces exactly what ``DFoTVGGTModel`` sees at each step — and writes,
per step, the four files ``lyra2_custom_traj_inference.py`` consumes:

    first_frame.png   the observed frame, pre-fitted to the 480x832 canvas
    trajectory.npz    w2c (N,4,4), intrinsics (N,3,3), image_height, image_width
    captions.json     {"0": "<caption>"}  (one chunk key; Lyra reuses the
                      nearest preceding key for later chunks)
    meta.json         which generated frame each of the 8 keyframes lands on,
                      plus the fit mode and the scale contract

This script is pure geometry — numpy/scipy/PIL only — so it runs under either
conda env. Anything that needs a model (the DA3/MoGe scale alignment for
``room_comp``, and captioning) is deferred to ``run_lyra_generation.py``, which
has those weights loaded already.

Two conventions matter and both are asserted rather than assumed:

**Pre-fitting the frame.** Lyra resizes the input image to the target resolution
with a plain ``cv2.resize`` (``lyra2_zoomgs_inference.py:67``) — an anisotropic
stretch, not a letterbox. Feeding a raw 240x240 frame would therefore distort it
to a 1.73 aspect ratio while our intrinsics claimed otherwise. So we fit the
frame to 480x832 ourselves and Lyra's resize becomes a no-op. Both fits keep the
principal point at the canvas centre, so neither depends on off-centre cx/cy
handling:

    letterbox  240^2 -> central 480x480 of a 480x832 canvas, side bars.
               Preserves the ~104 deg FOV. Default.
    stretch    240^2 -> 480x832 anisotropically (fx *= 832/240, fy *= 480/240).
               Geometrically exact but visually distorted; the ablation.

**Exact keyframe landing.** Only 8 frames of the generated video are ever
scored, and they must correspond to the poses the harness selected. Rather than
resampling uniformly and rounding to the nearest frame (which leaves a
sub-keyframe pose error), the frame budget is distributed *between* consecutive
keyframes, so every keyframe lands on an integer output index carrying its exact
GT pose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

# Lyra-2's generation canvas (lyra2_custom_traj_inference.py: --resolution "480,832").
GEN_H, GEN_W = 480, 832
SRC = 240                      # 3D-CORE frame size
SQUARE = 480                   # 240 -> 480 upscale for the letterbox fit
X_OFF = (GEN_W - SQUARE) // 2  # 176
# Lyra generates in chunks of 80 frames after the initial one.
CHUNK = 80
# Beyond this the "no scale alignment needed" claim stops holding; see
# scale_mode below. obj_comp measures <=0.06 m, obj_perm <=0.14 m.
MAX_STATIC_TRANSLATION_M = 0.2


# ── frame fitting ────────────────────────────────────────────────────────────

def fit_frame(img240: np.ndarray, mode: str, pad_value: int) -> np.ndarray:
    """240x240 uint8 -> 480x832 uint8, ready for Lyra's identity resize."""
    if mode == "stretch":
        return np.asarray(
            Image.fromarray(img240).resize((GEN_W, GEN_H), Image.BICUBIC))
    up = np.asarray(Image.fromarray(img240).resize((SQUARE, SQUARE), Image.BICUBIC))
    canvas = np.full((GEN_H, GEN_W, 3), pad_value, dtype=np.uint8)
    canvas[:, X_OFF:X_OFF + SQUARE] = up
    return canvas


def unfit_frame(img: np.ndarray, mode: str) -> np.ndarray:
    """Inverse of fit_frame: 480x832 -> 240x240. Used by run_lyra_generation."""
    if mode == "stretch":
        return np.asarray(Image.fromarray(img).resize((SRC, SRC), Image.BICUBIC))
    crop = img[:, X_OFF:X_OFF + SQUARE]
    return np.asarray(Image.fromarray(crop).resize((SRC, SRC), Image.BICUBIC))


def fit_intrinsics(k240: np.ndarray, mode: str) -> np.ndarray:
    """Scale the 240x240 intrinsics onto the 480x832 canvas.

    Both fits leave the principal point at the canvas centre: the letterbox pad
    is symmetric (120*2 + 176 = 416 = GEN_W/2), and the stretch scales cx by the
    same factor as fx.
    """
    k = k240.astype(np.float64).copy()
    if mode == "stretch":
        k[0, 0] *= GEN_W / SRC
        k[1, 1] *= GEN_H / SRC
    else:
        k[0, 0] *= SQUARE / SRC
        k[1, 1] *= SQUARE / SRC
    k[0, 2] = GEN_W / 2.0
    k[1, 2] = GEN_H / 2.0
    return k


# ── path resampling that lands the keyframes exactly ─────────────────────────

def keyframe_sample_positions(key_indices: np.ndarray, path_len: int,
                              num_frames: int) -> tuple[np.ndarray, list[int]]:
    """Fractional GT indices for ``num_frames`` output frames.

    Guarantees each distinct keyframe index appears at an integer output
    position, so the scored frames carry their exact GT poses rather than an
    interpolation of neighbouring ones.

    Returns ``(positions, out_index_per_key)`` where ``positions`` has length
    ``num_frames`` and ``out_index_per_key`` has one entry per element of
    ``key_indices`` (repeats included — the harness pads the keyframe list by
    repeating the last pose, and the replay model expects all 8 files).
    """
    if path_len <= 1:
        return np.zeros(num_frames), [0] * len(key_indices)

    uniq = sorted({int(k) for k in key_indices})
    if uniq[0] != 0:
        uniq = [0] + uniq
    if uniq[-1] != path_len - 1:
        uniq = uniq + [path_len - 1]

    # Distribute num_frames-1 steps across the segments between consecutive
    # keyframes, proportionally to segment length, with >=1 step each.
    spans = np.diff(uniq).astype(np.float64)
    budget = num_frames - 1
    n_seg = len(spans)
    if budget < n_seg:
        raise ValueError(
            f"num_frames={num_frames} cannot land {n_seg + 1} distinct keyframes "
            "on separate output frames; increase num_frames.")
    alloc = np.maximum(1, np.floor(spans / spans.sum() * budget).astype(int))
    # Hand any rounding remainder to the longest segments.
    while alloc.sum() < budget:
        alloc[int(np.argmax(spans / alloc))] += 1
    while alloc.sum() > budget:
        order = np.argsort(-(spans / alloc))
        for j in order:
            if alloc[j] > 1:
                alloc[j] -= 1
                break

    positions = [float(uniq[0])]
    out_of_gt = {uniq[0]: 0}
    for j, steps in enumerate(alloc):
        a, b = float(uniq[j]), float(uniq[j + 1])
        for s in range(1, steps + 1):
            positions.append(a + (b - a) * s / steps)
        out_of_gt[uniq[j + 1]] = len(positions) - 1

    positions = np.asarray(positions, dtype=np.float64)
    assert len(positions) == num_frames, (len(positions), num_frames)
    assert np.all(np.diff(positions) > 0), "sample positions must be monotone"
    for g, o in out_of_gt.items():
        assert abs(positions[o] - g) < 1e-9, (g, positions[o])

    return positions, [out_of_gt[int(k)] for k in key_indices]


def poses_at(path_c2w: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Sample an (N,4,4) c2w path at fractional indices (slerp R, lerp t)."""
    from scipy.spatial.transform import Rotation, Slerp

    n = path_c2w.shape[0]
    if n == 1:
        return np.repeat(path_c2w.astype(np.float64), len(positions), axis=0)
    src = np.arange(n, dtype=np.float64)
    slerp = Slerp(src, Rotation.from_matrix(path_c2w[:, :3, :3]))
    out = np.repeat(np.eye(4)[None], len(positions), axis=0)
    out[:, :3, :3] = slerp(np.clip(positions, 0, n - 1)).as_matrix()
    for i in range(3):
        out[:, i, 3] = np.interp(positions, src, path_c2w[:, i, 3])
    return out


# ── per-step build ───────────────────────────────────────────────────────────

def build_step(npz_path: Path, out_dir: Path, num_frames: int, fit: str,
               pad_value: int, caption: str) -> dict:
    # allow_pickle: these .npz files are written by our own Phase A0 export.
    with np.load(npz_path, allow_pickle=True) as d:
        rgb = d["rgb"]
        path_c2w = d["path_c2w"].astype(np.float64)
        key_indices = d["key_indices"]
        k240 = d["intrinsics"].astype(np.float64)
        points = d["points"] if "points" in d.files else None
        n_pad = int(d["n_pad"]) if "n_pad" in d.files else 0

    positions, key_frames = keyframe_sample_positions(
        key_indices, path_c2w.shape[0], num_frames)
    c2w = poses_at(path_c2w, positions)

    # path_c2w[0] is the identity (the trajectory is expressed in the observed
    # camera's frame) which is exactly the frame Lyra expects. Verify rather
    # than trust: a shifted origin would silently offset every generated view.
    assert np.allclose(path_c2w[0], np.eye(4), atol=1e-5), \
        f"{npz_path}: path_c2w[0] is not identity"

    max_t = float(np.abs(c2w[:, :3, 3]).max())
    if max_t <= MAX_STATIC_TRANSLATION_M:
        # Pure in-place rotation: Lyra's mono-depth scale normalisation has
        # nothing to act on, so metric translations pass through untouched.
        scale_mode = "identity"
    else:
        # run_lyra_generation.py computes r = median(DA3/MoGe depth) /
        # median(VGGT-SPOC depth) and passes it as --pose_scale. VGGT, not GT
        # depth, so the baseline's information budget is preserved.
        scale_mode = "mono_align"

    w2c = np.linalg.inv(c2w)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "trajectory.npz",
             w2c=w2c.astype(np.float32),
             intrinsics=np.repeat(fit_intrinsics(k240, fit)[None], num_frames, 0
                                  ).astype(np.float32),
             image_height=np.int32(GEN_H), image_width=np.int32(GEN_W))
    Image.fromarray(fit_frame(rgb, fit, pad_value)).save(out_dir / "first_frame.png")
    (out_dir / "captions.json").write_text(json.dumps({"0": caption}, indent=2))

    meta = {
        "episode": npz_path.parent.name,
        "step": npz_path.stem,
        "num_frames": num_frames,
        "num_chunks": (num_frames - 1) // CHUNK,
        "fit": fit,
        "pad_value": pad_value,
        "key_indices": [int(k) for k in key_indices],
        "key_frames": key_frames,
        "n_pad": n_pad,
        "path_len": int(path_c2w.shape[0]),
        "max_translation_m": max_t,
        "scale_mode": scale_mode,
        # Median VGGT-SPOC depth of the observed frame, so the generator can
        # compute the mono-alignment ratio without re-reading the export.
        "vggt_median_depth": (float(np.median(points[:, 2]))
                              if points is not None and len(points) else None),
        "caption": caption,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True,
                    help="Phase A0 export root, e.g. outputs/spmem_inputs/obj_perm")
    ap.add_argument("--out", required=True,
                    help="e.g. outputs/lyra_inputs/obj_perm")
    ap.add_argument("--num-frames", type=int, default=161,
                    help="must be 1 + 80k; 81 = one chunk, 161 = two")
    ap.add_argument("--fit", choices=("letterbox", "stretch"), default="letterbox")
    ap.add_argument("--pad-value", type=int, default=128,
                    help="letterbox bar intensity. Mid-grey rather than black: "
                         "DA3 hallucinates depth in the pad and black tends to "
                         "produce extreme values that leak into the warp.")
    ap.add_argument("--captions", default=None,
                    help="JSON mapping episode name -> caption. Missing episodes "
                         "fall back to --default-caption.")
    ap.add_argument("--default-caption", default=(
        "A camera pans smoothly around an indoor room, showing furniture, "
        "walls and floor in a consistent static scene."))
    ap.add_argument("--limit", type=int, default=None,
                    help="build only the first N steps (pilot runs)")
    args = ap.parse_args()

    if (args.num_frames - 1) % CHUNK != 0 or args.num_frames < CHUNK + 1:
        ap.error(f"--num-frames must be 1 + {CHUNK}k (81, 161, 241, ...); "
                 f"got {args.num_frames}")

    captions = json.loads(Path(args.captions).read_text()) if args.captions else {}
    inputs, out_root = Path(args.inputs), Path(args.out)
    npzs = sorted(inputs.rglob("step_*.npz"))
    if not npzs:
        raise SystemExit(f"No step_*.npz under {inputs}. "
                         "Run scripts/spmem/export_spmem_inputs.py first.")
    if args.limit:
        npzs = npzs[:args.limit]

    modes: dict[str, int] = {}
    for p in npzs:
        episode = p.parent.name
        meta = build_step(
            p, out_root / episode / p.stem, args.num_frames, args.fit,
            args.pad_value, captions.get(episode, args.default_caption))
        modes[meta["scale_mode"]] = modes.get(meta["scale_mode"], 0) + 1

    print(f"[lyra-traj] built {len(npzs)} steps -> {out_root}")
    print(f"[lyra-traj] num_frames={args.num_frames} "
          f"({(args.num_frames - 1) // CHUNK} chunks), fit={args.fit}")
    print(f"[lyra-traj] scale_mode: {modes}")


if __name__ == "__main__":
    main()
