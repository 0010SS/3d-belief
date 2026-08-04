#!/usr/bin/env python
"""Per-episode metrics interpolated at fixed visibility levels.

    scripts/spmem/py3db scripts/lyra/interp_table.py \
        --run "Lyra2-VGGT=outputs/spoc_obj_completion_lyra2_vggt"

**Why this exists.** ``obj_comp_metrics.py`` bins *steps* by visibility and
averages the steps that land in each bin. Episodes here are only ~4.5 steps long
and visibility rises from ~0 to 1.0 across them (the run stops the moment it
reaches 1.0), so the mass piles up at both ends and the middle bins are
transient. Measured on the Lyra-2 row: the 0.55 bin draws on **51 of 232
episodes (22%)**, while the 0.05 and 0.95 bins draw on 210 and 221.

That makes the mid-visibility rows both noisy and non-representative -- and each
row is averaged over a *different* subset of episodes, so the rows are not
mutually comparable either.

This computes, per episode, a linear interpolation of each metric against
visibility at the requested level, then averages across episodes. Every episode
that brackets the level contributes exactly once, so coverage rises to
**211/232 (91%)** at 0.55 and each level is averaged over a comparable
population.

Caveats, stated plainly:

* It is an approximation -- metrics are interpolated between the two straddling
  steps, not measured at that visibility.
* Episodes that never bracket the level are excluded (at 0.55: 2 never reach it,
  19 start above it). The count is reported per level.
* ``vlm_obj_recognition`` is binary per step; interpolating yields a fractional
  expected value.
* This is a **protocol change**, so it is only meaningful if every row in a
  comparison is computed the same way. It does not replace the published binned
  table; it is a companion view.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]

METRICS = [
    ("metric_bev_iou", "BEV IoU ↑"),
    ("metric_iou_3d", "3D IoU ↑"),
    ("metric_chamfer", "Chamfer ↓"),
    ("siglip_similarity", "SigLIP ↑"),
    ("vlm_obj_recognition", "Recognition ↑"),
]


def episode_series(ep_dir: Path):
    fs = glob.glob(str(ep_dir / "trace" / "metrics" / "metrics_*.json"))
    if not fs:
        return None
    fs.sort(key=lambda p: int(p.split("_")[-1][:-5]))
    vis, vals = [], {k: [] for k, _ in METRICS}
    for f in fs:
        try:
            with open(f) as fh:
                d = json.load(fh)
        except Exception:
            continue
        v = d.get("visibility")
        if v is None:
            continue
        vis.append(float(v))
        for k, _ in METRICS:
            x = d.get(k)
            try:
                x = float(x)
            except (TypeError, ValueError):
                x = np.nan
            vals[k].append(x)
    if len(vis) < 2:
        return None
    order = np.argsort(vis)
    return np.asarray(vis)[order], {k: np.asarray(v)[order] for k, v in vals.items()}


def interp_at(vis, series, level, detected_only=False, siglip=None):
    if not (vis.min() <= level <= vis.max()):
        return None
    out = {}
    for k, _ in METRICS:
        y = series[k]
        m = np.isfinite(y)
        if detected_only and siglip is not None:
            m = m & (siglip != 0.0)
        if m.sum() < 2 or not (vis[m].min() <= level <= vis[m].max()):
            return None
        out[k] = float(np.interp(level, vis[m], y[m]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=TRACE_DIR")
    ap.add_argument("--levels", default="0.05,0.55,0.95")
    ap.add_argument("--detected-only", action="store_true",
                    help="interpolate only over steps whose mask decoded "
                         "(siglip != 0); the rest are penalty values, not "
                         "measurements")
    args = ap.parse_args()
    levels = [float(x) for x in args.levels.split(",")]

    print("| Model | Visibility | Episodes | " + " | ".join(n for _, n in METRICS) + " |")
    print("|---" * (3 + len(METRICS)) + "|")
    for spec in args.run:
        label, _, path = spec.partition("=")
        root = REPO / path
        eps = []
        for ep in sorted(os.listdir(root)):
            d = root / ep
            if d.is_dir():
                s = episode_series(d)
                if s:
                    eps.append(s)
        for lv in levels:
            got = []
            for vis, series in eps:
                r = interp_at(vis, series, lv,
                              args.detected_only, series.get("siglip_similarity"))
                if r:
                    got.append(r)
            if not got:
                continue
            cells = [f"{np.mean([g[k] for g in got]):.3f}" for k, _ in METRICS]
            print(f"| {label} | {lv:.2f} | {len(got)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
