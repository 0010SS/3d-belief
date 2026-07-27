#!/usr/bin/env python
"""Is the training loss actually going down, or is that just noise?

Lyra-2's training loss is flow-matching loss evaluated at a **randomly sampled
diffusion timestep** each step. Measured on this setup it spans 0.006-0.075 —
a 12.6x spread — with a coefficient of variation near 80%. A single step's loss
says almost nothing, and eyeballing the printed values is worse than useless
because the eye reads the noise as signal.

So this reports the only thing the loss can honestly support: whether a
least-squares trend over the whole run is distinguishable from zero slope, with
a p-value. It also prints a block-averaged curve, which cancels the timestep
noise the way a single value cannot.

What this does NOT tell you:

* **Generalisation.** The loss is on training clips. It measures fit, not
  transfer to 3D-CORE.
* **Convergence.** At 500 iterations x global batch 4 = 2,000 samples over a
  4,402-clip corpus (~0.45 epochs), this run is a light domain adaptation, not
  a converged fit. A flat trend here is expected and is not evidence of failure.

The signal that actually decides whether adaptation helped is the downstream
obj_comp metric (BEV IoU / 3D IoU / Chamfer / SigLIP / Recognition) evaluated
from the iteration-250 and iteration-500 checkpoints. Everything here is a
cheap sanity check in the meantime.

Usage:
  python scripts/lyra/loss_trend.py
  python scripts/lyra/loss_trend.py --job lyra2_spoc --blocks 10
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def read_scalars(event_files: list[str], tag_filter: str = "loss"):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    steps, vals, tags_seen = [], [], set()
    for f in sorted(event_files):
        acc = EventAccumulator(f, size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags().get("scalars", [])
        tags_seen.update(tags)
        for t in tags:
            if tag_filter not in t.lower():
                continue
            for e in acc.Scalars(t):
                steps.append(e.step)
                vals.append(e.value)
    order = np.argsort(steps)
    return np.asarray(steps)[order], np.asarray(vals)[order], sorted(tags_seen)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", type=Path,
                    default=REPO_ROOT / "outputs/lyra_train")
    ap.add_argument("--job", default="lyra2_spoc")
    ap.add_argument("--blocks", type=int, default=10,
                    help="block-average the run into this many buckets")
    ap.add_argument("--tag", default="loss")
    ap.add_argument("--all-runs", action="store_true",
                    help="pool every tfevents file in the directory. Off by "
                         "default: the directory accumulates across restarts, "
                         "and pooling a killed run with the current one splices "
                         "two different corpora into one trend line.")
    args = ap.parse_args()

    tb = args.output_root / "lyra_2" / "lyra2" / args.job / "tensorboard"
    files = sorted(glob.glob(str(tb / "*tfevents*")), key=lambda f: Path(f).stat().st_mtime)
    if not files:
        raise SystemExit(f"no tfevents under {tb}")
    if not args.all_runs:
        files = files[-1:]
        print(f"using the most recent run only: {Path(files[0]).name}")
        print("(pass --all-runs to pool restarts; note that splices corpora)")

    steps, vals, tags = read_scalars(files, args.tag)
    if len(vals) < 4:
        print(f"only {len(vals)} scalar points matching '{args.tag}'. Tags present: {tags}")
        return

    print(f"tags: {tags}")
    print(f"points: {len(vals)}  steps {steps.min()}..{steps.max()}")
    print(f"raw: mean {vals.mean():.4f}  std {vals.std():.4f}  "
          f"min {vals.min():.4f}  max {vals.max():.4f}  "
          f"(spread {vals.max()/max(vals.min(),1e-9):.1f}x)")

    # block averages: the timestep noise is zero-mean, so averaging reveals trend
    print(f"\n{'block':>7} {'steps':>15} {'n':>5} {'mean loss':>11}")
    edges = np.linspace(steps.min(), steps.max() + 1, args.blocks + 1)
    centers, means = [], []
    for i in range(args.blocks):
        m = (steps >= edges[i]) & (steps < edges[i + 1])
        if m.sum() == 0:
            continue
        centers.append(steps[m].mean()); means.append(vals[m].mean())
        bar = "#" * max(1, int(40 * vals[m].mean() / vals.max()))
        print(f"{i:>7} {int(edges[i]):>6}-{int(edges[i+1]):<8} {m.sum():>5} "
              f"{vals[m].mean():>11.4f}  {bar}")

    # least-squares slope with a p-value, on the raw points
    try:
        from scipy import stats
        r = stats.linregress(steps, vals)
        per1k = r.slope * 1000
        print(f"\nleast-squares slope: {per1k:+.5f} per 1000 steps  (p={r.pvalue:.3f})")
        if r.pvalue > 0.05:
            print("VERDICT: no statistically significant trend. Expected for a short "
                  "adaptation — this is NOT evidence the run is failing.")
        elif r.slope < 0:
            print("VERDICT: significant downward trend — the model is fitting the corpus.")
        else:
            print("VERDICT: significant UPWARD trend — investigate (lr too high?).")
    except ImportError:
        print("\n(scipy unavailable; skipping significance test)")

    print("\nReminder: this is training-set fit, not generalisation. The decision on "
          "whether adaptation helped is the obj_comp metric from the iter-250 vs "
          "iter-500 checkpoints.")


if __name__ == "__main__":
    main()
