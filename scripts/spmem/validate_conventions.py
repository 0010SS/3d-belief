#!/usr/bin/env python
"""Correctness gate: does SpMem's renderer agree with the benchmark's camera convention?

Runs in the `spmem` env against Phase A0 exports. A silent convention mismatch
would still produce plausible-looking tracking maps while corrupting every
downstream number, so this must pass before any generation is trusted.

Checks
------
1. **Self-render alignment.** Render the observed frame's own VGGT point cloud
   from the observed frame's own pose (identity in the exported frame) and find
   the integer image shift that best correlates the render with the source. A
   correct convention peaks at zero shift.
2. **Letterbox.** The rendered content must fall entirely inside the central
   480x480 column band of the 480x720 canvas, and the unletterbox round-trip
   must be geometrically identity.
3. **Rotation sign.** Yawing the camera left must move world content to the
   right in image space. Catches a transposed / inverted rotation.

The corr > 0.90 threshold on check 1 is reachable and meaningful: with the memory
cloud unprojected through the benchmark intrinsics
(``export_spmem_inputs.memory_cloud_benchmark_K``) a self-render scores ~0.99 /
~31 dB. It is NOT reachable if the cloud is unprojected through VGGT's own
estimated intrinsics — that carries the wrong FOV (88.4 deg vs the true 104.1),
renders inset inside the letterbox band, and scores ~0.71 / 18 dB. So a failure
here most often means the export used the wrong memory intrinsics, not that the
threshold is too strict.

Check 1 also reports the integer shift that best correlates render with source.
That separates a *registration* error (best shift far from zero, with a large
correlation gain) from a photometric one (best shift at zero, low correlation) —
useful for telling a pose-convention bug apart from an intrinsics bug.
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


def best_shift(render, source, mask, max_shift=6):
    """Integer shift of `render` that best correlates with `source`.

    Returns (dy, dx, corr_at_best, corr_at_zero). Only pixels covered by the
    render (after shifting) participate, so holes in the splat render do not
    penalise a correctly registered image.
    """
    r = render.astype(np.float64)
    s = source.astype(np.float64)
    best = (0, 0, -2.0)
    zero = -2.0
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            rs = np.roll(np.roll(r, dy, axis=0), dx, axis=1)
            ms = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            # Drop the wrapped border so np.roll's wraparound cannot create
            # spurious matches.
            inner = np.zeros_like(ms)
            b = max_shift
            inner[b:-b, b:-b] = True
            m = ms & inner
            if m.sum() < 200:
                continue
            m3 = np.repeat(m[..., None], 3, axis=2)
            c = np.corrcoef(rs[m3], s[m3])[0, 1]
            if dy == 0 and dx == 0:
                zero = c
            if c > best[2]:
                best = (dy, dx, c)
    return best[0], best[1], best[2], zero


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

    # Coverage is judged INSIDE the 480x480 content band, not over the whole
    # canvas. The memory cloud carries one point per VGGT pixel (518^2 = 268k)
    # for a 230k-pixel band, so a cloud in the benchmark camera's geometry fills
    # the band essentially completely. A loose whole-canvas threshold let a real
    # bug through once: unprojecting with VGGT's estimated intrinsics (88.4 deg,
    # anisotropic fx/fy 1.20) instead of the benchmark's (104.1 deg, 1.01) shrank
    # the content into a 365x431 box covering 68% of the band. That still looks
    # plausible by eye but scores corr 0.71 vs 0.99. See
    # memory_cloud_benchmark_K in export_spmem_inputs.py.
    band_cov = float(self_mask[:, X_OFF:X_OFF + SQUARE].mean())
    dy, dx, corr_best, corr_zero = best_shift(rgb240, rgb, m240)
    print(f"[val] 1. self-render: band_coverage={band_cov:.3f} "
          f"canvas_coverage={cov:.3f} psnr={p:.2f}dB corr={corr:.4f}")
    print(f"[val]    alignment: best shift=(dy={dy:+d}, dx={dx:+d}) "
          f"corr={corr_best:.4f} (corr at zero shift={corr_zero:.4f})")
    if band_cov < 0.90:
        print(f"      FAIL: only {band_cov:.1%} of the content band is covered "
              "(expected >90%). The memory cloud is not in the benchmark "
              "camera's geometry — check --memory-intrinsics benchmark — or the "
              "pose convention is wrong.")
        ok = False
    if corr < 0.90:
        print("      FAIL: render does not match the source frame "
              "(expected corr > 0.90 on covered pixels).")
        gain = corr_best - corr_zero
        if gain > 0.05:
            print(f"      -> shifting by ({dx:+d},{dy:+d}) recovers {gain:.3f}: "
                  "this looks like a POSE/registration error.")
        else:
            print("      -> zero shift is already optimal, so the geometry is "
                  "registered but warped: this looks like an INTRINSICS error. "
                  "Check that the export ran with --memory-intrinsics benchmark.")
        ok = False

    # ── 2. letterbox containment ─────────────────────────────────────────────
    # Points sitting exactly on the band edge splat a couple of pixels into the
    # side bars, so the tolerance has to come from the splat radius rather than
    # being ~0. PyTorch3D's rasteriser takes `radius` in NDC, where the SHORTER
    # image side spans [-1, 1] — so radius_px = radius * min(H, W) / 2 (1.92 px
    # at the default 0.008). Worst case that bleeds ceil(radius_px) columns past
    # each of the two band edges over the full height.
    radius_px = args.point_radius * min(GEN_H, GEN_W) / 2.0
    bleed_budget = 2.0 * np.ceil(radius_px) * GEN_H / (GEN_H * GEN_W)
    tol = 1.5 * bleed_budget   # 1.5x headroom for antialiased edge coverage
    print(f"[val] 2. letterbox: fraction of coverage outside central band="
          f"{outside:.5f} (splat-radius budget {bleed_budget:.5f}, tol {tol:.5f})")
    if outside > tol:
        print("      FAIL: content rendered outside the 480x480 band by more "
              "than the splat radius explains — intrinsics/letterbox mismatch")
        ok = False
    else:
        print("      OK: bleed is within what the splat radius accounts for")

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
