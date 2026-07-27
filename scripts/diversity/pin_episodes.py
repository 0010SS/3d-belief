#!/usr/bin/env python
"""Pin a fixed episode set for the K-hypothesis diversity sweep.

`run_vision_predictions.sample_episodes` draws its episode set from
`random.Random(args.seed)`. If the sweep varied `--seed` per hypothesis
without pinning episodes, each hypothesis would sample a *different* scene
set and the K runs would not be comparable. This script calls the existing
`sample_episodes` once and writes the result to disk so `run_hypotheses.sh`
can pass every episode back in via repeated `--episode scene,start,kf1,kf2`
flags — pinning the scenes so the K sweep's `--seed` only affects sampling
noise.

`sample_episodes` scans scene-by-scene and can return several overlapping
windows from the same scene before moving on (e.g. `113,86,92,97` and
`113,87,92,97` — same keyframes, start off by one frame). Task D treats the
pinned episodes as independent samples (mean +/- std, paired Wilcoxon), so a
set with repeated/near-duplicate scenes would understate variance and inflate
apparent precision. To keep episodes statistically independent, this script
over-samples a large candidate pool from `sample_episodes`, then keeps at
most `--max-per-scene` episodes per distinct `scene_idx` (first-accepted, in
scan order) until it has `--num-episodes` pinned. Default `--max-per-scene=1`
enforces one scene per episode, asserted at the end.

CPU-only: builds the SPOC dataset and calls the sampler, no model is loaded.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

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
    EpisodeSpec,
    parse_episode_token,
    resolve_stage,
    write_json,
)
from run_vision_predictions import build_dataset, sample_episodes  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "diversity"
DEFAULT_SCAN_POOL_SIZE = 2000  # > 135 scenes * max_start_candidates=8; scans (near) all scenes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pin the evaluation episode set for the diversity sweep by calling "
            "run_vision_predictions.sample_episodes once and freezing a scene-diverse subset."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--stage", default="test")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-episodes", type=int, default=30, help="Target number of pinned episodes.")
    parser.add_argument(
        "--max-per-scene",
        type=int,
        default=1,
        help="Cap on episodes kept per distinct scene_idx. Default 1 keeps episodes statistically "
        "independent (Task D treats them as independent samples); asserted at the end when =1.",
    )
    parser.add_argument(
        "--scan-pool-size",
        type=int,
        default=DEFAULT_SCAN_POOL_SIZE,
        help="num_episodes passed to the underlying sample_episodes() call, i.e. the candidate pool "
        "size to filter down from. Large enough to scan (near) all scenes before pinning.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scan-max-frames", type=int, default=80)
    parser.add_argument("--max-start-candidates", type=int, default=8)
    parser.add_argument("--adjacent-angle", type=float, default=DEFAULT_ADJACENT_ANGLE)
    parser.add_argument("--adjacent-distance", type=float, default=DEFAULT_ADJACENT_DISTANCE)
    parser.add_argument("--allow-nonmonotonic", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def filter_by_scene_cap(
    pool: Sequence[EpisodeSpec], target: int, max_per_scene: int
) -> list[EpisodeSpec]:
    """Keep at most `max_per_scene` episodes per scene_idx, in pool order, until `target` is reached."""
    selected: list[EpisodeSpec] = []
    per_scene_count: Counter[int] = Counter()
    for episode in pool:
        if per_scene_count[episode.scene_idx] >= max_per_scene:
            continue
        selected.append(episode)
        per_scene_count[episode.scene_idx] += 1
        if len(selected) >= target:
            break
    return selected


def validate_scene_cap(episodes: Sequence[EpisodeSpec], max_per_scene: int) -> Counter[int]:
    """Raise loudly if any scene appears more than `max_per_scene` times; return the per-scene counts."""
    scene_counts: Counter[int] = Counter(episode.scene_idx for episode in episodes)
    violations = {scene: count for scene, count in scene_counts.items() if count > max_per_scene}
    if violations:
        raise RuntimeError(
            f"[pin_episodes] max-per-scene={max_per_scene} violated for scenes: {violations}"
        )
    if max_per_scene == 1 and len(scene_counts) != len(episodes):
        raise RuntimeError(
            f"[pin_episodes] max-per-scene=1 but {len(episodes)} episodes span only "
            f"{len(scene_counts)} distinct scenes: {dict(scene_counts)}"
        )
    return scene_counts


def main() -> None:
    args = parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.stage = resolve_stage(args.dataset_root, args.stage)
    # sample_episodes(dataset, args) only takes the --episode override path if
    # args.episode is truthy; leave it empty so it goes through the RNG path.
    args.episode = []

    print(
        f"[pin_episodes] dataset_root={args.dataset_root} stage={args.stage} seed={args.seed} "
        f"target_episodes={args.num_episodes} max_per_scene={args.max_per_scene} "
        f"scan_pool_size={args.scan_pool_size}"
    )
    dataset = build_dataset(
        args.dataset_root, args.stage, args.image_size, args.adjacent_angle, args.adjacent_distance
    )

    # Over-sample a large candidate pool, then filter down to a scene-diverse subset below.
    # sample_episodes reads args.num_episodes directly; a plain attribute swap is enough since
    # it never mutates args itself.
    pool_args = argparse.Namespace(**vars(args))
    pool_args.num_episodes = args.scan_pool_size
    pool = sample_episodes(dataset, pool_args)
    pool_scene_count = len(set(episode.scene_idx for episode in pool))
    print(f"[pin_episodes] candidate pool: {len(pool)} episodes across {pool_scene_count} distinct scenes")

    episodes = filter_by_scene_cap(pool, target=args.num_episodes, max_per_scene=args.max_per_scene)

    if not episodes:
        raise RuntimeError("No episodes survived the scene-diversity filter; nothing to pin.")
    if len(episodes) < args.num_episodes:
        print(
            f"[pin_episodes] WARNING: requested {args.num_episodes} episodes (max_per_scene="
            f"{args.max_per_scene}) but only {len(episodes)} were available from the candidate pool. "
            "Writing the real count — not padding, not relaxing max-per-scene to hit the target."
        )

    scene_counts = validate_scene_cap(episodes, args.max_per_scene)
    print(f"[pin_episodes] scene distribution ({len(scene_counts)} distinct scenes): {dict(sorted(scene_counts.items()))}")
    if args.max_per_scene == 1:
        print(f"[pin_episodes] invariant OK: {len(episodes)} episodes == {len(scene_counts)} distinct scenes")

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
            "max_per_scene": args.max_per_scene,
            "distinct_scenes_pinned": len(scene_counts),
            "scene_distribution": dict(sorted(scene_counts.items())),
            "scan_pool_size": args.scan_pool_size,
            "candidate_pool_size": len(pool),
            "candidate_pool_distinct_scenes": pool_scene_count,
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
