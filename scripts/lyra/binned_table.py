#!/usr/bin/env python
"""Visibility-binned obj_comp table with the two protocol choices made explicit.

    scripts/spmem/py3db scripts/lyra/binned_table.py \
        --run "Lyra2-VGGT=outputs/spoc_obj_completion_lyra2_vggt" \
        --run "DFoT-VGGT=outputs/spoc_obj_completion_dfot_vggt" \
        --filter both --weight both

``scripts/calculate_metrics/obj_comp_metrics.py`` is the benchmark's own script
and stays the source of truth for the headline numbers. This exists to expose two
choices that script makes silently, and that materially change the result.

**1. Weighting.** ``_per_bin_stats`` computes ``np.mean`` over every *step record*
in a bin. Each step counts equally, so an episode contributing 8 steps to a bin
carries 8x the weight of one contributing 1 step -- i.e. results are implicitly
weighted by episode length. ``--weight episode`` instead averages within each
episode first, then across episodes, giving every episode equal say.

**2. The >0.3 episode filter that does not run.**
``_discover_metric_files``'s docstring promises it keeps only episodes whose last
metrics file has ``metric_bev_iou`` and ``metric_iou_3d`` both > 0.3, and the body
even says ``# Must have both metrics and both strictly > 0.3``. But it binds
``bev_val``/``iou3d_val`` and never compares them, so every episode with parseable
metrics is kept. Measured: 232 episodes reported "Included" where 16 qualify. The
filtered subset is by construction where the model already succeeded, so the two
populations differ enormously. ``--filter both`` prints each.

Binning replicates the benchmark exactly, including its two quirks: ``visibility
== 0`` is its own bin 0, and any non-zero sample that lands in bin 0 is pushed to
bin 1 (obj_comp_metrics.py:189-195). Getting this wrong inflated bin 0 from 238
to 315 records in an earlier version of this script.

Unlike the benchmark script, the "last" step of an episode is chosen numerically
rather than by ``sorted(glob(...))``, which is lexicographic and puts
``metrics_10.json`` before ``metrics_2.json``.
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
CENTRES = [(0, "0.05"), (5, "0.55"), (9, "0.95")]
NBINS = 10


def bin_of(vis: float) -> int:
    """Replicate obj_comp_metrics.py's binning, quirks included."""
    edges = np.linspace(0.0, 1.0, NBINS + 1)
    b = int(np.clip(np.digitize([vis], edges, right=False)[0] - 1, 0, NBINS - 1))
    if vis == 0.0:
        return 0
    if b == 0:          # non-zero samples never stay in bin 0
        return 1
    return b


def load_episodes(trace: Path):
    """-> {episode: [step_dict, ...]} with steps ordered numerically."""
    out = {}
    if not trace.is_dir():
        return out
    for ep in sorted(os.listdir(trace)):
        d = trace / ep
        if not d.is_dir():
            continue
        fs = glob.glob(str(d / "trace" / "metrics" / "metrics_*.json"))
        if not fs:
            continue
        fs.sort(key=lambda p: int(p.split("_")[-1][:-5]))
        steps = []
        for f in fs:
            try:
                with open(f) as fh:
                    s = json.load(fh)
                if isinstance(s, dict) and "visibility" in s:
                    steps.append(s)
            except Exception:
                pass
        if steps:
            out[ep] = steps
    return out


def keep_detected(eps):
    out = {}
    for ep, steps in eps.items():
        sub = [s for s in steps if _num(s.get("siglip_similarity")) not in (None, 0.0)]
        if sub:
            out[ep] = sub
    return out


def passes_filter(steps) -> bool:
    last = steps[-1]
    bev, i3d = last.get("metric_bev_iou"), last.get("metric_iou_3d")
    if bev is None or i3d is None:
        return False
    try:
        return float(bev) > 0.3 and float(i3d) > 0.3
    except (TypeError, ValueError):
        return False


def cell(values) -> str:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return f"{np.mean(vals):.3f}" if vals else "—"


def row_for(eps, b: int, weight: str):
    """Return (n, [metric strings]) for bin b under the given weighting."""
    if weight == "step":
        pool = [s for steps in eps.values() for s in steps
                if bin_of(float(s["visibility"])) == b]
        if not pool:
            return 0, None
        return len(pool), [cell([_num(s.get(k)) for s in pool]) for k, _ in METRICS]

    # episode weighting: average within an episode, then across episodes
    per_ep = {k: [] for k, _ in METRICS}
    n_eps = 0
    for steps in eps.values():
        sub = [s for s in steps if bin_of(float(s["visibility"])) == b]
        if not sub:
            continue
        n_eps += 1
        for k, _ in METRICS:
            vals = [_num(s.get(k)) for s in sub]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            if vals:
                per_ep[k].append(float(np.mean(vals)))
    if not n_eps:
        return 0, None
    return n_eps, [cell(per_ep[k]) for k, _ in METRICS]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=TRACE_DIR")
    ap.add_argument("--filter", choices=["on", "off", "both"], default="both")
    ap.add_argument("--weight", choices=["step", "episode", "both"], default="both")
    ap.add_argument("--detected-only", action="store_true",
                    help="keep only steps where Gemini actually detected the target. "
                         "On a detection miss _calculate_rendered_metrics returns "
                         "early and hard-zeros EVERY metric: rendered_bbox_3d=None "
                         "(both IoUs -> 0.0), empty point cloud (chamfer -> the "
                         "default_chamfer_from_gt penalty), rendered_bbox_image=None "
                         "(SigLIP -> 0.0) and vlm_obj_recognition -> 0. Those steps "
                         "measure the detector, not the world model. Since "
                         "gemini-2.5-flash is a moving alias whose behaviour has "
                         "provably changed (its mask format did), conditioning on "
                         "detection is the closest thing to a drift-robust "
                         "comparison. Proxy: siglip_similarity != 0.")
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, _, path = spec.partition("=")
        eps = load_episodes(REPO / path)
        if args.detected_only:
            eps = keep_detected(eps)
        runs.append((label, eps))

    filters = {"on": [True], "off": [False], "both": [False, True]}[args.filter]
    weights = {"step": ["step"], "episode": ["episode"], "both": ["step", "episode"]}[args.weight]

    for apply_filter in filters:
        for weight in weights:
            unit = "step records" if weight == "step" else "episodes"
            print(f"\n### {'WITH' if apply_filter else 'WITHOUT'} the >0.3 episode filter"
                  f"  |  {weight}-weighted\n")
            print("| Model | Visibility | N (" + unit + ") | "
                  + " | ".join(n for _, n in METRICS) + " |")
            print("|---" * (3 + len(METRICS)) + "|")
            for label, eps in runs:
                sel = {e: s for e, s in eps.items()
                       if not apply_filter or passes_filter(s)}
                for b, centre in CENTRES:
                    n, cells = row_for(sel, b, weight)
                    if not cells:
                        continue
                    print(f"| {label} | {centre} | {n} | " + " | ".join(cells) + " |")
            for label, eps in runs:
                sel = {e: s for e, s in eps.items()
                       if not apply_filter or passes_filter(s)}
                print(f"\n- `{label}`: {len(sel)} episodes included")


if __name__ == "__main__":
    main()
