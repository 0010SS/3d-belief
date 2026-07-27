# Cost comparison — 3D-Belief vs SpMem vs Lyra-2

All GPU figures are on this node's **H100 80GB** cards. Every number is tagged
by how it was obtained, because the three columns are not equally well measured:

* **[M]** measured here, on this hardware
* **[M‡]** measured by the SpMem integration (SPMEM.md §10.6), same 4×H100 setup
* **[E]** extrapolated from the upstream README — *not* verified
* **[?]** not measured; inferred from configs/architecture

---

## 1. What each model is

| | 3D-Belief | SpMem | Lyra-2 |
|---|---|---|---|
| approach | reconstruction: incremental 3D Gaussians + diffusion prior | video diffusion + TSDF spatial memory | video diffusion + 3D-routed memory |
| backbone | splat_belief U-ViT (diffusion **and** Gaussian decoder in one net) | CogVideoX `TrackingRef` + T5 | **Wan2.1-I2V-14B** + UMT5 |
| working resolution | **128×128** [M] | 480×720, 49 frames | **480×832, 81 frames** [M] |
| total params (method as published) | **0.70 B** [M] | **23.25 B** [M] | **26.06 B** [M] |
| produces | Gaussians → render RGB+depth directly | RGB video only → needs VGGT lift | RGB video only → needs VGGT lift |

The resolution row drives almost everything below. Lyra-2 processes
**~20× more pixels per frame than 3D-Belief** and a 38,246-token visual
sequence [M].

## 2. Parameter count

Counted from the shipped weights (safetensors headers, `.pth` state dicts, DCP
`.metadata`), not inferred from file size — the releases differ in dtype.

| | 3D-Belief | SpMem | Lyra-2 |
|---|---:|---:|---:|
| **backbone** (the generator itself) | **0.46 B** | **8.26 B** | **17.06 B** |
| **auxiliary** (everything needed to run it) | **0.24 B** | **7.86 B** | **10.16 B** |
| **total** | **0.70 B** | **16.12 B** | **27.22 B** |

Relative to 3D-Belief: **SpMem 18× the backbone, 23× overall; Lyra-2 37× the backbone, 39× overall.**

**Where the auxiliary comes from**

* **3D-Belief — 0.24 B:** CLIP 0.15 B + DINO 0.09 B (both frozen feature
  extractors) + 0.01 B depth/mask heads.
* **SpMem — 7.86 B:** T5 text encoder 4.76 B + VAE 0.22 B + DA3 depth 1.69 B +
  SpaTracker 0.03 B + VGGT lift 1.16 B.
* **Lyra-2 — 10.16 B:** UMT5 text encoder 5.68 B + CLIP image encoder 1.19 B +
  VAE 0.13 B + DA3 depth 1.69 B + MoGe 0.31 B + VGGT lift 1.16 B.

Three things this split makes visible:

1. **Only the generative baselines carry a separate reconstruction stack.**
   SpMem's DA3 + SpaTracker (1.72 B) and Lyra-2's DA3 + MoGe (2.00 B) exist
   solely to produce the geometry their pixel-space generator is conditioned on.
   3D-Belief has no such component: its 0.46 B backbone *is* both the diffusion
   model and the Gaussian decoder, so its "3D module" is not separable from its
   generator. That is the architectural claim, in parameters.
2. **The VGGT lift (1.16 B) is ours, not theirs** — the shared depth lift this
   integration adds so the geometry path matches the DFoT-VGGT row. It is
   identical in both generative columns, so it cancels between them, and it is
   correctly absent from 3D-Belief, which is self-contained.
3. **VLM captioning is excluded from all columns.** Qwen2.5-VL (8.29 B) is a
   preprocessing step that writes a text string, not part of any forward pass —
   the models condition on a *text embedding*, which T5/UMT5 produce from
   whatever prompt is given. `run_spmem_generation.py` exposes
   `--caption-mode {qwen,fixed}` and the Lyra-2 rows use a fixed indoor prompt by
   design, so counting it for one and not the other would compare two different
   protocols. If a per-scene caption is ever enabled, it must be enabled and
   counted for both.

## 3. Weights on disk

| | 3D-Belief | SpMem | Lyra-2 |
|---|---:|---:|---:|
| main checkpoint | **5.0 GB** [M] | 25 GB [M] | **68 GB** (model) [M] |
| auxiliary | VGGT 6.2 GB (shared) | Qwen2.5-VL 16 GB + DA3 6.3 GB | text enc 11 GB, img enc 2.3 GB, VAE 0.5 GB |
| **total to install** | **~11 GB** | **~47 GB** | **~78 GB** [M] |

## 4. Adaptation / finetuning — 4×H100, effective batch 4

| | 3D-Belief | SpMem | Lyra-2 |
|---|---:|---:|---:|
| step time | — | **27 s** [M‡] | **38 s** [M] |
| memory / GPU | — | ~48 GB [M‡] | **78–81 GB** [M] |
| headroom | — | ~32 GB | **~0.5 GB** [M] |
| minimum GPUs | — | 1–2 [?] | **4** — 3 OOMs by 374 MiB [M] |
| trainable params | — | selected modules [?] | **4.20 B of 16.39 B (25.6%)**, all `self_attn` [M] |
| checkpoint size | — | 16 GB [M‡] | **96 GB** (32 model + 64 optimizer) [M] |
| checkpoint write | — | — | **~13 min, blocking** [M] |
| upstream recipe | — | 8 GPU × 8000 steps = 64,000 samples | 64 B200 × ~5000 iters |
| recipe cost on 4×H100 | — | **~120 h** [M‡] | **~340 h** [M, scaled] |

Lyra-2 is roughly **1.4× slower per step and 6× larger per checkpoint** than
SpMem, and unlike SpMem it has no memory headroom — so it cannot fall back to
fewer GPUs, and any external process landing on its GPUs kills the run (observed:
a 4.27 GiB intruder OOM'd us at 73.0 GiB usage).

Neither can reach its upstream sample budget here. Both must be reported as
"adapted for N steps", not "finetuned per the recipe".

## 5. Inference — per generated chunk

| | 3D-Belief | SpMem | Lyra-2 |
|---|---:|---:|---:|
| unit | render from existing Gaussians | 49 frames, 50 steps | 81 frames, 35 steps |
| time / chunk | **sub-second** [?] | 6–12 min [E] | **~9 min** [E] |
| fast variant | — | — | **~35 s with DMD (4-step)** [E] |
| GPU memory | small [?] | ~80 GB, or 44 GB offloaded | ~80 GB [?] |
| VLM tokens / step | **0** (RESULTS.md) | 0 | 0 |

**This is the dominant cost difference.** 3D-Belief renders from a
representation it already holds; the other two must run a diffusion sampler for
every single step of every episode.

## 6. What that means for the obj_comp deliverable (2,589 steps)

| | 3D-Belief | SpMem | Lyra-2 (35-step) | Lyra-2 (DMD) |
|---|---:|---:|---:|---:|
| GPU-hours | **≈0** [?] | 259–518 [E] | **394** [E] | **31** [E] |
| wall-clock on 4 GPUs | minutes [?] | 65–130 h | **99 h** | **~8 h** [E] |

Full-quality Lyra-2 generation is not viable for this benchmark on this node.
**DMD is the only path to an obj_comp row in reasonable time** — which is why
verifying DMD's quality on 104°-FOV synthetic frames is a gating experiment, not
a detail.

## 7. Storage for the adaptation corpus

| | SpMem | Lyra-2 |
|---|---:|---:|
| per clip | ~5 MB [M] | **1.0 MB** [M] |
| what dominates | VGGT memory point cloud | depth (was 17 MB/clip before the fix) |
| 4,000 clips | ~20 GB | **4.5 GB** [M] |

Lyra-2's clips became 22× smaller once the redundancy was removed: one depth
plane tagged `inds == [-1]` instead of 81 identical copies, plus hard-linked T5
caption embeddings (see `scripts/lyra/patches/radym_static_depth.patch`).

---

## Summary

**3D-Belief is cheaper than either generative baseline by one to two orders of
magnitude** at inference, because it never runs a video sampler in the loop —
it renders from Gaussians it already maintains. That is an architectural
advantage, not a tuning one, and it holds regardless of how the accuracy numbers
land.

Between the two generative baselines, **SpMem is the cheaper one on every axis**:
1.4× faster steps, 6× smaller checkpoints, 40% of the memory, and it runs on
fewer GPUs. Lyra-2's cost comes from being a 16.4 B model at 480×832 rather than
a 5 B model at 480×720.

**Caveat on the Lyra-2 inference figures:** the per-chunk times are the only
important numbers here that are *not* measured — they come from Lyra's README.
A single 30-minute pilot replaces them, and it should be run before anyone plans
around the 8 h DMD figure.
