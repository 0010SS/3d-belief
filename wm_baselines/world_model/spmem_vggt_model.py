"""SpMem world model for the 3D-CORE benchmark.

All of the replay machinery lives in
``wm_baselines/world_model/cached_gen_model.py`` and is shared with the Lyra-2
baseline, so every cached generative row runs through one byte-identical eval
path. This module only names the generator and keeps the ``spmem_*`` kwarg
spelling used by the existing configs.

The generated frames are produced offline by
``scripts/spmem/run_spmem_generation.py`` under the `spmem` conda env. See
SPMEM.md §4.1-4.2 for why generation is lifted out of the rollout.
"""
from __future__ import annotations

from wm_baselines.world_model.cached_gen_model import (  # noqa: F401
    CachedGenReplayModel,
    _IdentityAlgo,
    rgb_key,
)


class SpMemReplayModel(CachedGenReplayModel):
    """DFoT-VGGT with the video generator replaced by cached SpMem output."""

    generator_name = "spmem"
    regenerate_hint = "scripts/spmem/run_spmem_generation.py"

    def __init__(
        self,
        spmem_cache_dir: str,
        spmem_inputs_dir: str,
        strict: bool = True,
        **kwargs,
    ):
        super().__init__(
            cache_dir=spmem_cache_dir,
            inputs_dir=spmem_inputs_dir,
            strict=strict,
            **kwargs,
        )

    # Historical attribute names, kept so existing scripts keep working.
    @property
    def spmem_cache_dir(self):
        return self.cache_dir

    @property
    def spmem_inputs_dir(self):
        return self.inputs_dir
