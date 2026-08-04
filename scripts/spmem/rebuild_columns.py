#!/usr/bin/env python
"""Rebuild the trainer's column files from the RENDERED clips.

Why this exists: ``render_spoc_clips.py`` enumerates clips by globbing the source
``*.npz``. That is correct for a one-shot render, but the batched builder
(``build_wide_corpus.sh``) deletes each npz once its mp4 pair exists, to keep peak
disk down. So a later column pass sees only the npz still in flight and rewrites
videos.txt with just those — silently shrinking the corpus manifest from 15,000
entries to 7,614 while every mp4 was still on disk.

The rendered directories are the ground truth: a clip counts if and only if both
``Vid.mp4`` and ``Vid_masktarget.mp4`` are present and non-empty.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_PROMPT = ("A video of an indoor home scene, the camera moves smoothly "
                  "through the room revealing furniture and walls.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rendered", type=Path, required=True,
                    help="dir of per-clip render dirs (each with Vid.mp4)")
    ap.add_argument("--config-out", type=Path, default=None,
                    help="default: <rendered>_config")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--min-bytes", type=int, default=1024,
                    help="treat smaller mp4s as truncated and drop them")
    args = ap.parse_args()

    cfg = args.config_out or Path(str(args.rendered) + "_config")
    cfg.mkdir(parents=True, exist_ok=True)

    videos, trackings, prompts = [], [], []
    incomplete = 0
    for d in sorted(p for p in args.rendered.iterdir() if p.is_dir()):
        v, t = d / "Vid.mp4", d / "Vid_masktarget.mp4"
        if (v.exists() and t.exists()
                and v.stat().st_size >= args.min_bytes
                and t.stat().st_size >= args.min_bytes):
            videos.append(str(v.resolve()))
            trackings.append(str(t.resolve()))
            # a per-clip prompt.txt wins if the renderer wrote one
            pf = d / "prompt.txt"
            prompts.append(pf.read_text().strip() if pf.exists() else args.prompt)
        else:
            incomplete += 1

    if not videos:
        raise SystemExit(f"no complete clips under {args.rendered}")

    (cfg / "videos.txt").write_text("\n".join(videos) + "\n")
    (cfg / "trackings.txt").write_text("\n".join(trackings) + "\n")
    (cfg / "prompts.txt").write_text("\n".join(prompts) + "\n")
    (cfg / "manifest.json").write_text(json.dumps(
        {"n_clips": len(videos), "rendered_root": str(args.rendered),
         "incomplete_dropped": incomplete}, indent=2))
    print(f"[columns] {len(videos)} complete clips -> {cfg}"
          f"{f'  ({incomplete} incomplete dropped)' if incomplete else ''}")


if __name__ == "__main__":
    main()
