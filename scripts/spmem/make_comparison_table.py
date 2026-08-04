#!/usr/bin/env python
"""Emit a RESULTS.md-style 3D-CORE table from one or more eval runs.

Reads the ``per_bin_stats.csv`` produced by
``scripts/calculate_metrics/obj_comp_metrics.py`` for each run and prints the
visibility rows RESULTS.md reports (bin centres 0.05 / 0.55 / 0.95, i.e. bins
0 / 5 / 9 of the default 10-bin split).

Also reports **the number of episodes each row was averaged over**. That script
silently drops any episode whose last step does not reach BEV IoU > 0.3 and 3D
IoU > 0.3 (obj_comp_metrics.py:63-106), so two rows can be averaged over
different episode subsets. Publishing the retained count next to each row keeps
that visible instead of hidden.

Usage:
  python scripts/spmem/make_comparison_table.py \
      --run "DFoT-VGGT=outputs/eval/zeroshot/obj_completion_dfot_vggt/_analysis" \
      --run "SpMem-VGGT (zero-shot)=outputs/eval/zeroshot/obj_completion_spmem_vggt/_analysis"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# RESULTS.md reports these three of the ten default visibility bins.
BINS = [(0, "0.05"), (5, "0.55"), (9, "0.95")]
COLS = [
    ("metric_bev_iou", "BEV IoU ↑", "{:.3f}"),
    ("metric_iou_3d", "3D IoU ↑", "{:.3f}"),
    ("metric_chamfer", "Chamfer ↓", "{:.3f}"),
    ("siglip_similarity", "SigLIP ↑", "{:.3f}"),
    ("vlm_obj_recognition", "Recognition ↑", "{:.3f}"),
]


def load_run(analysis_dir: Path):
    csv = analysis_dir / "per_bin_stats.csv"
    if not csv.exists():
        return None, None, f"missing {csv}"
    df = pd.read_csv(csv)
    allm = analysis_dir / "all_metrics_concatenated.csv"
    n_eps = None
    if allm.exists():
        allm_df = pd.read_csv(allm)
        # Do NOT trust the `episode_id` column: obj_comp_metrics.py fills it from
        # the wrong path component, so every row reads "trace" and nunique() is
        # always 1. Derive the episode from the metrics path instead -- it is the
        # directory immediately above `trace/metrics/`:
        #   outputs/<row>/<EPISODE>/trace/metrics/metrics_0.json
        n_eps = (allm_df["file"].astype(str)
                 .str.extract(r"([^/]+)/trace/metrics/")[0]
                 .nunique())
    return df, n_eps, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=PATH",
                    help="repeatable; LABEL=path/to/_analysis")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows, notes = [], []
    for spec in args.run:
        label, _, path = spec.partition("=")
        df, n_eps, err = load_run(Path(path))
        if err:
            notes.append(f"- `{label}`: {err}")
            continue
        for b, centre in BINS:
            sub = df[df["vis_bin"] == b]
            if sub.empty:
                continue
            r = {"Model": label, "Visibility": centre,
                 "N": int(sub["count"].iloc[0])}
            for key, disp, fmt in COLS:
                col = f"{key}_mean"
                r[disp] = fmt.format(sub[col].iloc[0]) if col in sub else "—"
            rows.append(r)
        notes.append(f"- `{label}`: {n_eps} episodes retained after the "
                     f"obj_comp_metrics.py >0.3 filter")

    if not rows:
        print("No runs produced metrics yet.")
        for n in notes:
            print(n)
        return

    table = pd.DataFrame(rows)
    header = ["Model", "Visibility", "N"] + [d for _, d, _ in COLS]
    table = table[header]

    lines = ["### 3D Contextual Reasoning (3D-CORE) — object completion", "",
             "| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join(str(r[h]) for h in header) + " |")
    lines += ["", "**Episode counts**", ""] + notes
    lines += ["", "> `N` is the number of per-step metric records in that "
              "visibility bin. Rows are only comparable when the retained "
              "episode sets are similar — see the counts above."]

    out = "\n".join(lines)
    print(out)
    if args.out:
        args.out.write_text(out + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
