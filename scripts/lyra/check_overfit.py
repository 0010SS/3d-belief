#!/usr/bin/env python
"""Single-scene overfit gate for the Lyra-2 SPOC adaptation. Runs in `lyra2`.

Purpose: prove the training path actually learns *before* spending GPU-days on
it. Train on exactly one SPOC clip and watch the sampler converge onto that clip.
If it does, the data layout, the pose/intrinsics/depth conventions, the caption
embeddings and the trainable-module selection are all wired correctly. If it
does not, no amount of corpus size will help.

This is the same gate `scripts/spmem/check_overfit.py` provides for SpMem.

What it does:

1. builds a one-clip corpus with ``build_lyra_train_clips.py`` (81 frames,
   480x832, DA3 depth replicated from the first frame — i.e. exactly the
   eval-time conditioning);
2. registers it as a Hydra dataset option;
3. runs ``scripts.train`` with the visualization callback firing often;
4. assembles ``overfit_progress.png`` — the training clip on top, then one row
   per sampled iteration, so convergence is judged by eye rather than by loss.

The sampler grid the callback writes stacks the generated video with the
condition states, so each row also shows what the model was conditioned on.

Usage:
  python scripts/lyra/check_overfit.py --iters 300 --viz-every 25 --gpus 1
  python scripts/lyra/check_overfit.py --report-only     # rebuild the sheet
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LYRA2_ROOT = REPO_ROOT / "third_party/lyra/Lyra-2"
SCRIPTS = REPO_ROOT / "scripts" / "lyra"
BLOCK_H = 480   # one visualization grid block == the generation height
DATASET_NAME = "spoc_3dcore_overfit"
JOB_NAME = "lyra2_overfit"


def run(cmd: list[str], **kw) -> None:
    print(f"\n$ {' '.join(str(c) for c in cmd)}\n", flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def viz_dir(output_root: Path) -> Path:
    # imaginaire: path_local = $IMAGINAIRE_OUTPUT_ROOT/<project>/<group>/<name>
    return output_root / "lyra_2" / "lyra2" / JOB_NAME / "visualizations"


def build_sheet(clips: Path, output_root: Path, out_png: Path,
                cols: int = 8) -> None:
    """Training clip on top, one row per sampled iteration below."""
    import imageio.v3 as iio
    from PIL import Image

    mp4s = sorted(viz_dir(output_root).glob("sample_iter_*.mp4"))
    if not mp4s:
        raise SystemExit(f"no visualizations under {viz_dir(output_root)}; "
                         "did training reach the callback interval?")

    gt_mp4 = next(iter(sorted((clips / "rgb").glob("*.mp4"))), None)
    rows, labels = [], []
    if gt_mp4 is not None:
        rows.append(np.asarray(iio.imread(gt_mp4)))
        labels.append(f"TRAIN CLIP  {gt_mp4.stem[:40]}")
    for p in mp4s:
        # The callback writes a vertical grid of 480px blocks: block 0 is the
        # generated sample, the rest are condition states. Only block 0 moves
        # during training, so showing the whole grid buries the signal.
        grid = np.asarray(iio.imread(p))
        rows.append(grid[:, :BLOCK_H])
        labels.append(f"iter {int(p.stem.split('_')[-1])}")

    # The sample carries framepack history in front of the generated chunk, so
    # align it with the training clip from the end (see score_overfit.py).
    n_gt = len(rows[0]) if gt_mp4 is not None else None
    if n_gt:
        rows = [rows[0]] + [r[len(r) - n_gt:] if len(r) > n_gt else r
                            for r in rows[1:]]

    tile_w = 220
    tiles = []
    for frames in rows:
        n = len(frames)
        idx = np.linspace(0, n - 1, cols).round().astype(int)
        h, w = frames.shape[1:3]
        tile_h = max(1, round(tile_w * h / w))
        tiles.append([np.asarray(Image.fromarray(frames[i]).resize((tile_w, tile_h)))
                      for i in idx])

    pad, label_h = 4, 16
    row_hs = [t[0].shape[0] + label_h for t in tiles]
    W = cols * tile_w + (cols - 1) * pad
    sheet = np.full((sum(row_hs) + pad * len(tiles), W, 3), 20, np.uint8)
    y = 0
    for r, (row, lab) in enumerate(zip(tiles, labels)):
        for c, t in enumerate(row):
            x = c * (tile_w + pad)
            sheet[y + label_h:y + label_h + t.shape[0], x:x + t.shape[1]] = t
        y += row_hs[r] + pad

    img = Image.fromarray(sheet)
    try:
        from PIL import ImageDraw
        d = ImageDraw.Draw(img)
        y = 0
        for r, lab in enumerate(labels):
            d.text((4, y + 3), lab, fill=(255, 220, 120))
            y += row_hs[r] + pad
    except Exception:
        pass
    img.save(out_png)
    print(f"\n[overfit] wrote {out_png}")
    print("[overfit] top row is the training clip; each row below is the "
          "sampler at that iteration. It should visibly converge onto the top "
          "row. If it does not, stop and fix the data path before training on "
          "the full corpus.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path,
                    default=REPO_ROOT / "outputs/lyra_train/overfit_clip")
    ap.add_argument("--output-root", type=Path,
                    default=REPO_ROOT / "outputs/lyra_train")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--viz-every", type=int, default=25)
    ap.add_argument("--viz-steps", type=int, default=35)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--context-parallel", type=int, default=1,
                    help="split the sequence across this many ranks. FSDP shards "
                         "weights but NOT activations: with batch_size=1 each "
                         "rank still holds a full sample, so adding GPUs alone "
                         "does not fix OOM. Context parallelism is what divides "
                         "activation memory. Must divide --gpus.")
    ap.add_argument("--lr", type=float, default=None,
                    help="override experiment lr (default 3e-5); a single clip "
                         "usually overfits faster at 1e-4")
    ap.add_argument("--checkpoint-dir", default="checkpoints/model",
                    help="released Lyra-2 dcp checkpoint to adapt FROM. The "
                         "stock experiment config points at a Wan2.1 base we do "
                         "not download.")
    ap.add_argument("--master-port", type=int, default=0,
                    help="0 picks a free port; a fixed one collides with a "
                         "previous run's lingering rendezvous server")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("extra", nargs="*", help="extra Hydra overrides")
    args = ap.parse_args()

    if args.gpus % max(args.context_parallel, 1):
        raise SystemExit(f"--context-parallel {args.context_parallel} must "
                         f"divide --gpus {args.gpus}")

    if not args.master_port:
        import socket
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            args.master_port = sk.getsockname()[1]

    out_png = args.output_root / "overfit_progress.png"
    if args.report_only:
        build_sheet(args.clips, args.output_root, out_png)
        return

    py = sys.executable
    if not args.skip_build and not (args.clips / "all_filter.lst").exists():
        run([py, SCRIPTS / "build_lyra_train_clips.py",
             "--out", args.clips, "--max-clips", 1, "--clips-per-episode", 1])
    run([py, SCRIPTS / "register_dataset.py",
         "--name", DATASET_NAME, "--clips", args.clips])

    env = dict(os.environ)
    env["IMAGINAIRE_OUTPUT_ROOT"] = str(args.output_root.resolve())
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    # ~/.local holds packages with broken metadata that hijack imports in this
    # env (SPMEM.md §10.8 hazard 1).
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("PYTHONPATH", str(LYRA2_ROOT))
    # This node exposes ~1,444 veth interfaces; torch.distributed's interface
    # discovery walks them all and wedges the launcher in D state at
    # netlink_dump before any rank starts. Single-node, so pin to loopback
    # (SPMEM.md §10.8 hazard 2 — the same failure hit the SpMem trainer).
    env.setdefault("NCCL_SOCKET_IFNAME", "lo")
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    env.setdefault("NCCL_IB_DISABLE", "1")
    env["MASTER_ADDR"] = "127.0.0.1"
    # The hostname is not in /etc/hosts, so c10d's startup hostname lookup
    # blocks ~25 s on flaky DNS and wedges the launcher. Fail fast instead.
    env.setdefault("RES_OPTIONS", "timeout:1 attempts:1")
    # The trainer pulls the xlm-roberta-large tokenizer for the CLIP encoder.
    # With DNS this unreliable, run cache-only: a missing asset then fails fast
    # with a clear message instead of retrying into a name-resolution hang.
    env.setdefault("HF_HOME", str(REPO_ROOT / "third_party/hf_cache"))
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    overrides = [
        "experiment=lyra2",
        f"data_train={DATASET_NAME}",
        f"data_val={DATASET_NAME}",
        f"job.name={JOB_NAME}",
        f"trainer.max_iter={args.iters}",
        "trainer.logging_iter=5",
        f"trainer.callbacks.frame_pack_viz_sampling.every_n={args.viz_every}",
        f"trainer.callbacks.frame_pack_viz_sampling.num_sampling_step={args.viz_steps}",
        "trainer.callbacks.frame_pack_viz_sampling.run_at_start=True",
        f"checkpoint.load_path={args.checkpoint_dir}",
        # A gate, not a run to keep: writing 14B-scale shards every 100 steps
        # would fill the disk for no benefit.
        f"checkpoint.save_iter={args.iters + 1}",
        f"model_parallel.context_parallel_size={args.context_parallel}",
    ]
    if args.lr is not None:
        overrides.append(f"optimizer.lr={args.lr}")
    overrides += args.extra

    # `torchrun` on PATH is /home/ubuntu/.local/bin/torchrun running under the
    # SYSTEM python, which would spawn workers with the wrong torch entirely.
    # Go through this interpreter's own torch.distributed.run instead.
    run([py, "-m", "torch.distributed.run", f"--nproc_per_node={args.gpus}",
         "--nnodes=1", "--local-addr=127.0.0.1",
         f"--master_addr=127.0.0.1", f"--master_port={args.master_port}",
         "-m", "scripts.train",
         "--config=lyra_2/_src/configs/config.py", "--", *overrides],
        cwd=LYRA2_ROOT, env=env)

    build_sheet(args.clips, args.output_root, out_png)


if __name__ == "__main__":
    main()
