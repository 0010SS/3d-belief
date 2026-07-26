"""Lyra-2.0 world model for the 3D-CORE benchmark.

Lyra-2 ("Project Lyra: Open Generative 3D World Models", NVIDIA Toronto AI Lab,
https://github.com/nv-tlabs/lyra/tree/main/Lyra-2) takes a single image, a
camera trajectory and per-chunk captions, and generates a camera-controlled
video. That is exactly the 3D-CORE contract — the harness hands the world model
one observed frame plus every remaining GT pose — so unlike SpMem no
conditioning workaround is needed (contrast SPMEM.md M6).

All of the replay machinery lives in
``wm_baselines/world_model/cached_gen_model.py`` and is shared with the SpMem
baseline, so both cached rows and the DFoT-VGGT row differ *only* in the video
generator. This module only names the generator.

The generated frames are produced offline by
``scripts/lyra/run_lyra_generation.py`` under the `lyra2` conda env (torch
2.7.1 / flash-attn 2.6.3 / transformer_engine, incompatible with this env), from
the same Phase A0 export SpMem consumes. See LYRA2.md.
"""
from __future__ import annotations

from wm_baselines.world_model.cached_gen_model import (  # noqa: F401
    CachedGenReplayModel,
    rgb_key,
)


class Lyra2ReplayModel(CachedGenReplayModel):
    """DFoT-VGGT with the video generator replaced by cached Lyra-2 output."""

    generator_name = "lyra2"
    regenerate_hint = "scripts/lyra/run_lyra_generation.py"

    def __init__(
        self,
        lyra_cache_dir: str,
        lyra_inputs_dir: str,
        strict: bool = True,
        **kwargs,
    ):
        super().__init__(
            cache_dir=lyra_cache_dir,
            inputs_dir=lyra_inputs_dir,
            strict=strict,
            **kwargs,
        )
