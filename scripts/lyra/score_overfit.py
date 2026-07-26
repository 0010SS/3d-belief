#!/usr/bin/env python
"""Quantify whether the overfit run is actually converging onto its one clip.

The visualization callback writes a vertical grid: the generated sample on top,
then the condition states. The sample is longer than the training clip because
it carries the framepack history in front of the generated chunk, so the two are
aligned from the END:

    sample[-len(train):]  <->  train[0:]

Verified on this setup: a 177-frame sample against an 81-frame clip, where
sample frames 0..95 all match train frame 0 at similarity ~1.00 (the repeated
history) and the tail tracks the real trajectory.

Two numbers per iteration:

* **align** — mean cosine similarity between 64x64 contrast-normalised
  grayscale descriptors, frame-by-frame along that alignment. Structural, so it
  tolerates the appearance drift a half-trained model still has.
* **psnr** — straight pixel PSNR on the same alignment. Harsher, and the one
  that should climb hardest as the model memorises a single clip.

Both should rise monotonically-ish. Diffusion training loss is sampled at a
random timestep each step and is far too noisy to serve as the gate on its own.

Usage:
  python scripts/lyra/score_overfit.py
  python scripts/lyra/score_overfit.py --job lyra2_overfit --clips <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BLOCK_H = 480   # one grid block == the generation height


def descriptors(frames: np.ndarray, n: int = 64) -> np.ndarray:
    from PIL import Image
    out = []
    for f in frames:
        g = np.asarray(Image.fromarray(f).convert("L").resize((n, n), Image.BILINEAR),
                       dtype=np.float64)
        g -= g.mean()
        s = np.linalg.norm(g)
        out.append((g / s).ravel() if s > 1e-8 else g.ravel())
    return np.stack(out)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", type=Path,
                    default=REPO_ROOT / "outputs/lyra_train")
    ap.add_argument("--job", default="lyra2_overfit")
    ap.add_argument("--clips", type=Path,
                    default=REPO_ROOT / "outputs/lyra_train/overfit_clip")
    args = ap.parse_args()

    import imageio.v3 as iio

    viz = args.output_root / "lyra_2" / "lyra2" / args.job / "visualizations"
    mp4s = sorted(viz.glob("sample_iter_*.mp4"))
    if not mp4s:
        raise SystemExit(f"no visualizations under {viz}")
    train_mp4 = next(iter(sorted((args.clips / "rgb").glob("*.mp4"))), None)
    if train_mp4 is None:
        raise SystemExit(f"no training clip under {args.clips}/rgb")

    gt = np.asarray(iio.imread(train_mp4))
    G = descriptors(gt)
    print(f"train clip: {train_mp4.stem[:48]}  {gt.shape}")
    print(f"{'iter':>8} {'frames':>7} {'align':>7} {'psnr':>7}   {'trend':<8}")

    prev = None
    rows = []
    for p in mp4s:
        grid = np.asarray(iio.imread(p))
        sample = grid[:, :BLOCK_H]                 # top block only
        n = min(len(gt), len(sample))
        tail = sample[len(sample) - n:]            # align from the end
        a = float(np.mean(np.sum(descriptors(tail) * G[:n], axis=1)))
        ps = psnr(tail, gt[:n])
        it = int(p.stem.split("_")[-1])
        trend = "" if prev is None else ("up" if a > prev else "down")
        print(f"{it:>8} {len(sample):>7} {a:>7.3f} {ps:>7.2f}   {trend:<8}")
        rows.append((it, a, ps))
        prev = a

    if len(rows) >= 2:
        first, last = rows[0], rows[-1]
        d_align, d_psnr = last[1] - first[1], last[2] - first[2]
        print(f"\niter {first[0]} -> {last[0]}: align {first[1]:.3f} -> {last[1]:.3f} "
              f"({d_align:+.3f}), psnr {first[2]:.2f} -> {last[2]:.2f} ({d_psnr:+.2f} dB)")
        ok = d_align > 0.02 or d_psnr > 0.5
        print("VERDICT:", "CONVERGING — the model is memorising its one clip"
              if ok else "NOT converging yet — more iterations, or the data path is wrong")
    else:
        print("\nonly one visualization so far; need at least two to see a trend")


if __name__ == "__main__":
    main()
