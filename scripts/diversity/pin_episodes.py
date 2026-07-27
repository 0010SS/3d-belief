#!/usr/bin/env python
"""Pin a fixed episode set for the K-hypothesis diversity sweep.

`run_vision_predictions.sample_episodes` draws its episode set from
`random.Random(args.seed)`. If the sweep varied `--seed` per hypothesis
without pinning episodes, each hypothesis would sample a *different* scene
set and the K runs would not be comparable. This script calls the existing
`sample_episodes` once (seed=0, num-episodes=30 by default) and writes the
result to disk so `run_hypotheses.sh` can pass every episode back in via
repeated `--episode scene,start,kf1,kf2` flags — pinning the scenes so the
K sweep's `--seed` only affects sampling noise.

CPU-only: builds the SPOC dataset and calls the sampler, no model is loaded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VISION_METRICS_DIR = REPO_ROOT / "scripts" / "vision_metrics"
for _path in (REPO_ROOT, VISION_METRICS_DIR):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from common import (  # noqa: E402
    DEFAULT_ADJACENT_ANGLE,
    DEFAULT_ADJACENT_DISTANCE,
    DEFAULT_DATASET_ROOT,
    parse_episode_token,
    resolve_stage,
    write_json,
)
from run_vision_predictions import build_dataset, sample_episodes  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "diversity"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pin the evaluation episode set for the diversity sweep by calling "
            "run_vision_predictions.sample_episodes once and freezing the result."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--stage", default="test")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scan-max-frames", type=int, default=80)
    parser.add_argument("--max-start-candidates", type=int, default=8)
    parser.add_argument("--adjacent-angle", type=float, default=DEFAULT_ADJACENT_ANGLE)
    parser.add_argument("--adjacent-distance", type=float, default=DEFAULT_ADJACENT_DISTANCE)
    parser.add_argument("--allow-nonmonotonic", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.stage = resolve_stage(args.dataset_root, args.stage)
    # sample_episodes(dataset, args) only takes the --episode override path if
    # args.episode is truthy; leave it empty so it goes through the RNG path.
    args.episode = []

    print(
        f"[pin_episodes] dataset_root={args.dataset_root} stage={args.stage} "
        f"seed={args.seed} num_episodes={args.num_episodes}"
    )
    dataset = build_dataset(
        args.dataset_root, args.stage, args.image_size, args.adjacent_angle, args.adjacent_distance
    )
    episodes = sample_episodes(dataset, args)

    if not episodes:
        raise RuntimeError("sample_episodes returned zero episodes; nothing to pin.")
    if len(episodes) < args.num_episodes:
        print(
            f"[pin_episodes] WARNING: requested {args.num_episodes} episodes but only "
            f"{len(episodes)} valid ones were found. Writing {len(episodes)} — not padding, not faking."
        )

    tokens: list[str] = []
    for episode in episodes:
        token = f"{episode.scene_idx},{episode.start_idx},{episode.kf1_idx},{episode.kf2_idx}"
        try:
            reparsed = parse_episode_token(token)
        except ValueError as exc:
            raise RuntimeError(f"[pin_episodes] token failed to parse: {token!r}: {exc}") from exc
        reparsed_key = (reparsed.scene_idx, reparsed.start_idx, reparsed.kf1_idx, reparsed.kf2_idx)
        original_key = (episode.scene_idx, episode.start_idx, episode.kf1_idx, episode.kf2_idx)
        if reparsed_key != original_key:
            raise RuntimeError(
                f"[pin_episodes] round-tripped token mismatch for {token!r}: "
                f"parsed={reparsed_key} original={original_key}"
            )
        tokens.append(token)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes_txt = args.output_dir / "episodes.txt"
    episodes_json = args.output_dir / "episodes.json"
    episodes_txt.write_text("\n".join(tokens) + "\n")
    write_json(
        episodes_json,
        {
            "dataset_root": str(args.dataset_root),
            "stage": args.stage,
            "seed": args.seed,
            "num_episodes_requested": args.num_episodes,
            "num_episodes_pinned": len(episodes),
            "adjacent_angle": args.adjacent_angle,
            "adjacent_distance": args.adjacent_distance,
            "scan_max_frames": args.scan_max_frames,
            "max_start_candidates": args.max_start_candidates,
            "episodes": [episode.to_dict() for episode in episodes],
        },
    )
    print(f"[pin_episodes] round-tripped {len(tokens)}/{len(tokens)} tokens through parse_episode_token OK")
    print(f"[pin_episodes] wrote {len(tokens)} episodes -> {episodes_txt}")
    print(f"[pin_episodes] wrote episode records -> {episodes_json}")


if __name__ == "__main__":
    main()
