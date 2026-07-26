"""Replay a cached generative world model through the 3D-CORE metric path.

``CachedGenReplayModel`` subclasses ``DFoTVGGTModel`` and overrides exactly one
method — ``_predict_key_video_autoregressive``, the only place DFoT produces
pixels. Everything downstream (the SPOC-finetuned VGGT depth lift, the
intrinsics-based depth rescale, ``_make_pcd_from_pointmap``, ``RenderOutput``
packing) is inherited unchanged, so a replayed row and the DFoT-VGGT row differ
*only* in the video generator. That is the core fairness property of these
baselines; see SPMEM.md §4.1.

The frames themselves are produced offline, under the generator's own conda env,
because both SpMem (torch 2.7.1 / diffusers 0.32 / pytorch3d) and Lyra-2
(torch 2.7.1 / flash-attn 2.6.3 / transformer_engine) pin dependency sets that
cannot coexist with this environment. 3D-CORE is open-loop, so lifting
generation out of the rollout changes nothing about what the model is asked to
predict (SPMEM.md §4.2).

Both generators consume the *same* Phase A0 export
(``scripts/spmem/export_spmem_inputs.py``, which is generator-agnostic), so this
one class serves every cached baseline. Subclasses exist only to name the
generator in diagnostics and to keep their historical kwarg spellings:

    SpMemReplayModel   -> wm_baselines/world_model/spmem_vggt_model.py
    Lyra2ReplayModel   -> wm_baselines/world_model/lyra2_vggt_model.py

Steps are matched to their cached generation by hashing the observed RGB frame,
which avoids threading episode/step identifiers through the agent API and makes
a cache/episode mismatch impossible to miss.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from wm_baselines.world_model.dfot_vggt_model import DFoTVGGTModel


def rgb_key(rgb: np.ndarray) -> str:
    """Stable content hash of an observed frame."""
    arr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    return hashlib.sha1(arr.tobytes()).hexdigest()


class _IdentityAlgo:
    """Stand-in for DFoT's ``algo``.

    ``update_observation`` normalises the RGB tensor through
    ``dfot_model.algo._normalize_x`` (dfot_vggt_model.py:307). The replay model
    never generates from ``current_rgb``, so identity is correct here and keeps
    the rest of ``update_observation`` — VGGT inference, occupancy integration —
    byte-identical to the baseline.
    """

    @staticmethod
    def _normalize_x(x):
        return x

    @staticmethod
    def _unnormalize_x(x):
        return x


class CachedGenReplayModel(DFoTVGGTModel):
    """DFoT-VGGT with the video generator replaced by cached frames on disk."""

    #: Used only in log lines and error messages.
    generator_name: str = "cached-gen"
    #: Which script to point the user at when a step has not been generated.
    regenerate_hint: str = "the Phase A1 generation script"

    def __init__(
        self,
        cache_dir: str,
        inputs_dir: str,
        strict: bool = True,
        **kwargs,
    ):
        self.cache_dir = Path(cache_dir)
        self.inputs_dir = Path(inputs_dir)
        self.strict = strict
        self._index: Dict[str, tuple[str, str]] = {}
        self._current_key: Optional[str] = None
        self._missing: List[str] = []
        super().__init__(**kwargs)
        self._build_index()

    # -- generation is offline; no DFoT checkpoint is loaded ------------------
    def _build_dfot_model(self) -> Any:
        self.dfot_model = type("_Stub", (), {"algo": _IdentityAlgo()})()

    def _build_index(self) -> None:
        """Map observed-frame hash -> (episode, step) using the Phase A0 inputs."""
        npzs = sorted(self.inputs_dir.rglob("step_*.npz"))
        if not npzs:
            raise FileNotFoundError(
                f"No Phase A0 inputs under {self.inputs_dir}. "
                "Run scripts/spmem/export_spmem_inputs.py first.")
        # The index is keyed purely by observed-frame content, so it is shared
        # across generators reading the same export — hence it lives with the
        # inputs rather than with the cache.
        cache_file = self.inputs_dir / "rgb_index.json"
        if cache_file.exists():
            self._index = {k: tuple(v) for k, v in
                           json.loads(cache_file.read_text()).items()}
            return
        for p in npzs:
            # allow_pickle is safe here: these .npz files are written by our own
            # Phase A0 export (scripts/spmem/export_spmem_inputs.py), not fetched.
            with np.load(p, allow_pickle=True) as d:
                self._index[rgb_key(d["rgb"])] = (p.parent.name, p.stem)
        cache_file.write_text(json.dumps(
            {k: list(v) for k, v in self._index.items()}, indent=2))
        print(f"[{self.generator_name}-replay] indexed {len(self._index)} "
              "observed frames")

    def update_observation(self, observation: Dict[str, Any], force_update: bool):
        self._current_key = rgb_key(observation["rgb"])
        return super().update_observation(observation, force_update)

    def _predict_key_video_autoregressive(
        self,
        key_frame_poses: Sequence[torch.Tensor],
        intrinsics_flat: Sequence[float],
    ) -> torch.Tensor:
        """Load the cached keyframes for the current step.

        Returns (1, T, 3, H, W) float in [0, 1] — the same contract DFoT's
        implementation satisfies (dfot_vggt_model.py:596).
        """
        n = len(key_frame_poses)
        if self._current_key is None or self._current_key not in self._index:
            return self._on_missing("observed frame not found in Phase A0 index", n)

        episode, step = self._index[self._current_key]
        step_dir = self.cache_dir / episode / step
        frames = []
        for k in range(n):
            fp = step_dir / f"keyframe_{k}.png"
            if not fp.exists():
                return self._on_missing(f"missing {fp}", n)
            img = np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
            frames.append(torch.from_numpy(img).permute(2, 0, 1))
        video = torch.stack(frames, 0).unsqueeze(0).to(self.device)
        return video.clamp(0.0, 1.0)

    def _on_missing(self, why: str, n: int) -> torch.Tensor:
        if self.strict:
            raise FileNotFoundError(
                f"[{self.generator_name}-replay] {why}. Refusing to fabricate "
                "frames — a silent fallback would corrupt the metrics. Generate "
                f"this step with {self.regenerate_hint}, or pass strict=false to "
                "score it as a failed prediction.")
        self._missing.append(why)
        h = w = self.camera.h
        return torch.zeros(1, n, 3, h, w, device=self.device)

    @property
    def missing_steps(self) -> List[str]:
        return list(self._missing)
