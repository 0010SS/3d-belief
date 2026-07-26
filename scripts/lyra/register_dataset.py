#!/usr/bin/env python
"""Register a SPOC clip directory as a Lyra-2 training dataset.

`third_party/lyra` is gitignored, so this has to be re-runnable on a fresh node
rather than committed as a source edit. It appends an entry to
``lyra_2/_src/datasets/config_dataverse.py``; ``lyra_register_dataloaders()``
then turns every key in ``DATAVERSE_CONFIG`` into a ``data_train``/``data_val``
Hydra config-group option automatically, so no other file needs patching:

    torchrun ... -m scripts.train --config=lyra_2/_src/configs/config.py -- \
        experiment=lyra2 data_train=<name> data_val=<name>

The registered entry sets ``sample_size = crop_size = [480, 832]``. Our clips are
already fitted to that canvas by ``build_lyra_train_clips.py``, so the loader's
Resize+CenterCrop becomes the identity. Leaving the stock ``[480, 854]`` would
re-stretch every frame and quietly train on a different camera from the one the
eval path feeds.

Idempotent: re-running replaces an entry of the same name.

Usage:
  python scripts/lyra/register_dataset.py --name spoc_3dcore \
      --clips outputs/lyra_train/clips
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATAVERSE = (REPO_ROOT / "third_party/lyra/Lyra-2/lyra_2/_src/datasets/config_dataverse.py")
MARK = "# --- registered by scripts/lyra/register_dataset.py ---"
CAPTION_DIR = "framepack-caption-qwen3-chunk-80-overlap-0"


def entry(name: str, clips: Path, n_frames: int) -> str:
    return f'''
DATAVERSE_CONFIG["{name}"] = {{
    "dataset_cfg": {{
        "target": "lyra_2._src.datasets.radym.Radym",
        "params": {{
            "root_path": "{clips}",
            "filter_list_path": "{clips}/all_filter.lst",
        }},
    }},
    "data_name": "{name}",
    "sample_n_frames": {n_frames},
    "video_mirror": False,
    "video_mirror_when_short_only": True,
    # Clips are pre-fitted to this canvas, so Resize+CenterCrop is the identity.
    "sample_size": [480, 832],
    "crop_size": [480, 832],
    "t5_embedding_path": "{clips}/{CAPTION_DIR}",
}}
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--clips", required=True, type=Path)
    ap.add_argument("--n-frames", type=int, default=81)
    ap.add_argument("--remove", action="store_true")
    args = ap.parse_args()

    if not DATAVERSE.exists():
        raise SystemExit(f"{DATAVERSE} not found; clone third_party/lyra first")
    clips = args.clips.resolve()
    if not args.remove and not (clips / "all_filter.lst").exists():
        raise SystemExit(f"{clips}/all_filter.lst not found; build the clips first")

    src = DATAVERSE.read_text()
    head, _, tail = src.partition(MARK)
    blocks = {}
    for m in re.finditer(r'DATAVERSE_CONFIG\["([^"]+)"\] = \{.*?\n\}\n',
                         tail, flags=re.S):
        blocks[m.group(1)] = m.group(0)

    blocks.pop(args.name, None)
    if not args.remove:
        blocks[args.name] = entry(args.name, clips, args.n_frames).strip() + "\n"

    DATAVERSE.write_text(
        head.rstrip() + f"\n\n\n{MARK}\n" + "\n".join(blocks[k] for k in sorted(blocks)))

    # Import it back to prove the file is still valid and the entry is visible.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_dv", DATAVERSE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names = sorted(mod.DATAVERSE_CONFIG)
    print(f"[register] DATAVERSE_CONFIG now has: {names}")
    if not args.remove:
        assert args.name in names, f"{args.name} did not register"
        cfg = mod.DATAVERSE_CONFIG[args.name]
        n = len((clips / "all_filter.lst").read_text().split())
        print(f"[register] {args.name}: {n} clips, sample_n_frames="
              f"{cfg['sample_n_frames']}, crop={cfg['crop_size']}")


if __name__ == "__main__":
    main()
