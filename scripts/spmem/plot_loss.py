#!/usr/bin/env python
"""Loss curve for a SpMem finetune run.

Diffusion loss at a randomly-sampled timestep is dominated by the noise level, so
the raw trace is nearly flat regardless of learning. Plot a long moving average
and an EMA on top of the raw points, and print bucket means, so a real trend is
separable from that sampling noise.

Reads the trainer's stdout log (tqdm postfix carries loss= and lr=).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

LOSS_RE = re.compile(r"loss=([0-9.]+)")
LR_RE = re.compile(r"lr=([0-9.eE+-]+)")
STEP_RE = re.compile(r"Steps:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)")


def parse(log: Path):
    """-> (loss, lr, step) arrays, one entry per tqdm refresh."""
    loss, lr, step = [], [], []
    cur_step = 0
    for line in log.read_text(errors="ignore").splitlines():
        for chunk in line.split("\r"):
            m = STEP_RE.search(chunk)
            if m:
                cur_step = int(m.group(1))
            ml, mr = LOSS_RE.search(chunk), LR_RE.search(chunk)
            if ml:
                loss.append(float(ml.group(1)))
                lr.append(float(mr.group(1)) if mr else np.nan)
                step.append(cur_step)
    return np.array(loss), np.array(lr), np.array(step)


def ema(x, alpha=0.02):
    out = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc = alpha * v + (1 - alpha) * acc
        out[i] = acc
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/spmem_train/loss_curve.png"))
    ap.add_argument("--window", type=int, default=200, help="moving-average window")
    args = ap.parse_args()

    loss, lr, step = parse(args.log)
    if len(loss) < 5:
        raise SystemExit(f"only {len(loss)} loss samples in {args.log} — nothing to plot yet")

    w = min(args.window, max(3, len(loss) // 10))
    ma = np.convolve(loss, np.ones(w) / w, mode="valid")
    ma_step = step[w - 1:]
    e = ema(loss)

    print(f"samples={len(loss)}  steps={step.max()}  window={w}")
    print(f"\n  segment            mean     median")
    nseg = 8
    for i in range(nseg):
        a, b = i * len(loss) // nseg, (i + 1) * len(loss) // nseg
        c = loss[a:b]
        if len(c) < 2:
            continue
        print(f"  step {step[a]:>5d}-{step[b-1]:<5d}  {c.mean():.4f}   {np.median(c):.4f}")
    h = len(loss) // 2
    d = 100 * (loss[h:].mean() - loss[:h].mean()) / loss[:h].mean()
    print(f"\n  first half {loss[:h].mean():.4f} -> second half {loss[h:].mean():.4f}  ({d:+.1f}%)")
    if len(ma) > 1:
        print(f"  moving avg: {ma[0]:.4f} -> {ma[-1]:.4f}  "
              f"({100*(ma[-1]-ma[0])/ma[0]:+.1f}%)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.scatter(step, loss, s=3, alpha=0.18, color="#8899a6", label="raw (per logged step)")
    ax.plot(ma_step, ma, color="#1f6feb", lw=2, label=f"moving avg (w={w})")
    ax.plot(step, e, color="#d1495b", lw=1.4, alpha=0.9, label="EMA (a=0.02)")
    ax.set_ylabel("diffusion loss")
    ax.set_title(f"SpMem SPOC finetune — loss  ({args.log.name}, {step.max()} steps)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.25)
    ax.set_ylim(0, np.percentile(loss, 99.5) * 1.05)

    ax2.plot(step, lr, color="#2e7d32", lw=1.6)
    ax2.set_ylabel("lr"); ax2.set_xlabel("optimizer step")
    ax2.grid(alpha=0.25)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
