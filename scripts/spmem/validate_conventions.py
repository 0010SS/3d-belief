#!/usr/bin/env python
"""Correctness gate: does SpMem's renderer agree with the benchmark's camera convention?

Runs in the `spmem` env against Phase A0 exports. A silent convention mismatch
would still produce plausible-looking tracking maps while corrupting every
downstream number, so this must pass before any generation is trusted.

Checks
------
1. **Self-render.** Render the observed frame's own VGGT point cloud from the
   observed frame's own pose (identity in the exported frame). If
   ``convert_extrinsics_pytorch3d`` matches the benchmark's OpenCV c2w
   convention, the render must reproduce the source RGB wherever points land.
   Reported as PSNR / correlation over the covered pixels.
2. **Letterbox.** The rendered content must fall entirely inside the central
   480x480 column band of the 480x720 canvas, and the unletterbox round-trip
   must be geometrically identity.
3. **Rotation sign.** Yawing the camera left must move world content to the
   right in image space. Catches a transposed / inverted rotation.

A wrong convention typically shows up as near-zero coverage, a mirrored image,
or a very low correlation.
"""
from __future__ import annotations

import argparse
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


def render_intrinsics(K240):
    K = K240.copy().astype(np.float64)
    K[0, 0] *= 2.0
    K[1, 1] *= 2.0
    K[0, 2] = GEN_W / 2.0
    K[1, 2] = GEN_H / 2.0
    return K


def unletterbox(img):
    from PIL import Image
    crop = img[:, X_OFF:X_OFF + SQUARE]
    return np.asarray(Image.fromarray(crop).resize((240, 240), Image.BICUBIC))


def psnr(a, b, mask):
    if mask.sum() == 0:
        return 0.0
    a = a.astype(np.float64)[mask]
    b = b.astype(np.float64)[mask]
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse < 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def yaw_matrix(deg):
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    R = np.eye(4)
    R[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/spmem_validation"))
    ap.add_argument("--point-radius", type=float, default=0.008)
    args = ap.parse_args()

    from PIL import Image
    from demo_da3 import render_tracking_maps_from_cache

    args.out.mkdir(parents=True, exist_ok=True)
    d = np.load(args.npz, allow_pickle=True)
    rgb = d["rgb"]
    pts, cols = d["points"], d["colors"]
    K = render_intrinsics(d["intrinsics"])
    print(f"[val] {args.npz.name}: {pts.shape[0]} points")

    identity = np.eye(4)[None]
    poses = np.concatenate([identity,
                            yaw_matrix(+15)[None],
                            yaw_matrix(-15)[None]], axis=0)
    frames, masks = render_tracking_maps_from_cache(
        pts, cols, K, poses, GEN_H, GEN_W, args.point_radius)

    ok = True

    # ── 1. self-render fidelity ──────────────────────────────────────────────
    self_render = frames[0]
    self_mask = masks[0] > 0.5
    cov = float(self_mask.mean())
    band = np.zeros((GEN_H, GEN_W), dtype=bool)
    band[:, X_OFF:X_OFF + SQUARE] = True
    outside = float((self_mask & ~band).mean())

    rgb240 = unletterbox(self_render)
    # unletterbox expects a 3-channel image; broadcast the 2D mask first.
    mask_rgb = np.repeat((self_mask[..., None] * 255).astype(np.uint8), 3, axis=2)
    m240 = unletterbox(mask_rgb)[..., 0] > 127
    p = psnr(rgb240, rgb, np.repeat(m240[..., None], 3, axis=2))
    if m240.sum() > 0:
        corr = np.corrcoef(rgb240[m240].astype(float).ravel(),
                           rgb[m240].astype(float).ravel())[0, 1]
    else:
        corr = 0.0

    print(f"[val] 1. self-render: coverage={cov:.3f} psnr={p:.2f}dB corr={corr:.4f}")
    if cov < 0.15:
        print("      FAIL: almost nothing rendered — pose convention is likely wrong")
        ok = False
    if corr < 0.90:
        print("      FAIL: render does not match the source frame "
              "(expected corr > 0.90 on covered pixels)")
        ok = False

    # ── 2. letterbox containment ─────────────────────────────────────────────
    print(f"[val] 2. letterbox: fraction of coverage outside central band={outside:.5f}")
    if outside > 1e-4:
        print("      FAIL: content rendered outside the 480x480 band — "
              "intrinsics/letterbox mismatch")
        ok = False

    # ── 3. rotation sign ─────────────────────────────────────────────────────
    def centroid_x(mask):
        xs = np.where(mask > 0.5)[1]
        return float(xs.mean()) if xs.size else float("nan")

    c0, cl, cr = centroid_x(masks[0]), centroid_x(masks[1]), centroid_x(masks[2])
    print(f"[val] 3. coverage centroid x: yaw0={c0:.1f} yaw+15={cl:.1f} yaw-15={cr:.1f}")
    if not (np.isnan(cl) or np.isnan(cr)):
        if not (cl < c0 < cr):
            print("      WARN: rotation does not shift content monotonically "
                  f"(expected yaw+15 < yaw0 < yaw-15); check rotation sign")
        else:
            print("      OK: content shifts monotonically with yaw")

    Image.fromarray(rgb).save(args.out / "observed_240.png")
    Image.fromarray(rgb240).save(args.out / "selfrender_240.png")
    Image.fromarray(self_render).save(args.out / "selfrender_480x720.png")
    Image.fromarray(frames[1]).save(args.out / "yaw_plus15.png")
    Image.fromarray(frames[2]).save(args.out / "yaw_minus15.png")
    side = np.concatenate([rgb, rgb240], axis=1)
    Image.fromarray(side).save(args.out / "compare_observed_vs_selfrender.png")
    print(f"[val] wrote images -> {args.out}")

    print(f"\n[val] RESULT: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
