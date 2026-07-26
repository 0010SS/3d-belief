# CLAUDE.md — SpMem on 3D-CORE

Context for an agent picking up this work (e.g. on a fresh 5090 or H100 node).
Read this and [`SPMEM.md`](SPMEM.md) before touching anything. `SPMEM.md` is the
design doc + fairness protocol; this file is the operational cheat-sheet.

> ## READ FIRST: [`scripts/spmem/USER_INSTRUCTIONS.md`](scripts/spmem/USER_INSTRUCTIONS.md)
> Standing operator instructions. The ones that bite hardest:
> **GPUs 0–3 only**; only `splat_belief` training jobs may ever be killed;
> **notify the operator when the full finetune starts**; adapt SpMem exactly the
> way DFoT was adapted (no eval-informed corpus filtering); and **keep the disk
> clean** — the volume runs ~99% full, so run `scripts/spmem/cleanup_disk.sh`
> after any stage that writes tens of GB.

## Goal

Add **SpMem** ("Video World Models with Long-term Spatial Memory", NeurIPS 2025,
https://github.com/spmem/spmem) as a **generative-scene-reconstruction baseline**
on the **3D-CORE** benchmark, producing rows comparable to `RESULTS.md`. The
deliverable is a *fair* SpMem-vs-DFoT-VGGT comparison: first zero-shot, then
after adapting SpMem on SPOC.

"Fair" = SpMem and the DFoT-VGGT baseline differ **only** in the video
generator. Everything downstream (VGGT depth lift, geometry, occupancy/BEV/IoU
metrics) is shared code.

## Architecture: two phases, two conda envs (they are dependency-incompatible)

3D-CORE is **open-loop** (the world model's output never changes which
observation comes next), so generation is lifted out of the rollout:

- **Phase A — generation** (`spmem` env): build the VGGT memory point cloud +
  camera path per episode/step, render tracking maps (PyTorch3D), run CogVideoX
  to produce frames, cache them to `outputs/spmem_gen/<tag>/<task>/...`.
- **Phase B — eval** (`3d-belief` env): `SpMemReplayModel` loads the cached
  frames and runs the **unmodified** 3D-CORE rollout + metric code.

`SpMemReplayModel` (`wm_baselines/world_model/spmem_vggt_model.py`) subclasses
`DFoTVGGTModel` and overrides exactly one method,
`_predict_key_video_autoregressive` (loads cached frames instead of running
DFoT). The VGGT lift and metric path are inherited unchanged — this is the core
fairness property. Steps are matched to cached generations by SHA-hashing the
observed RGB frame.

| | `3d-belief` env | `spmem` env |
|---|---|---|
| holds | AI2-THOR, VGGT, metrics, Phase B | PyTorch3D, CogVideoX/SpMem, Phase A |
| torch | 2.10.0+cu128 | 2.7.1+cu126 |

## Repo / data / checkpoints

- Repo root: this directory. `origin` = `github.com/3D-Belief/3d-belief` (public).
  Working branch: **`spmem-integration`**.
- **All node-specific paths live in one file: `scripts/spmem/node_env.sh`.** Every
  script and wrapper sources it, so moving nodes means editing that file only.
  On the current 8×H100 node it points at
  `/home/ubuntu/jhu-tianmin/{zwen19/3d-belief, miniconda3}`.
- `data/` and `checkpoints/` are **symlinks**; on this node into
  `/home/ubuntu/jhu-tianmin/yyin34/3d-belief/{data,checkpoints}`. Key ones:
  `data/3d-core/{object_completion,room_completion,object_permanence}`,
  `data/all_rerendered_root/train` (the SPOC train split — the adaptation corpus,
  see SPMEM.md §10.2), `data/spoc_trajectories_val`,
  `checkpoints/{vggt_spoc.pt,dfot_finetune_spoc.ckpt}`.
- **Gitignored, must be recreated on a new node** (see setup below):
  `third_party/spmem` (SpMem clone + ~47 GB weights), `third_party/vggt`,
  `third_party/hf_cache`, `outputs/`, `logs/`.

## Setup on a fresh node

```bash
# 0. point node_env.sh at this node's repo root / conda base / CUDA, then:
git clone --recursive https://github.com/spmem/spmem.git third_party/spmem
git clone --depth 1 https://github.com/facebookresearch/vggt.git third_party/vggt
<3d-belief-python> -m pip install -e third_party/vggt --no-deps   # editable, no deps

# 1. apply ALL THREE SpMem patches (see SPMEM.md §10.7 for what each fixes)
for p in scripts/spmem/patches/*.patch; do
  git -C third_party/spmem apply "../../$p" || echo "FAILED: $p"
done

# 2. build the `spmem` conda env
bash scripts/spmem_setup_env.sh

# 3. download SpMem weights (spmem_ckpt ~25 GB, Qwen2.5-VL-7B, DA3NESTED-GIANT-LARGE)
bash scripts/spmem_download_weights.sh

# 4. gate: pose/intrinsics/letterbox correctness. MUST pass before trusting output.
scripts/spmem/py3db  scripts/spmem/export_spmem_inputs.py --task obj_perm --episodes 4
scripts/spmem/pyspmem scripts/spmem/validate_conventions.py \
  --npz outputs/spmem_inputs/obj_perm/*/step_000.npz
# expect: band_coverage 1.000, corr 0.97-0.99, PSNR ~30 dB, best shift (0,0)
```

> **CUDA / arch note:** the env is built for `cu128` to match this node's system
> nvcc 12.8, and PyTorch3D compiles from source against `CUDA_HOME`, so the
> toolkit and torch build must agree. `TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0"` covers
> A100/L40S/H100; add `12.0` for Blackwell (5090), which needs cu128 — cu126 has
> no `sm_120` kernels.

> **Two hazards on this node will silently break things** — both handled by
> `node_env.sh`, do not remove: `PYTHONNOUSERSITE=1` (`~/.local` hijacks
> `pandas`/`dask`/`xarray` imports in *both* envs and makes pip skip deps), and
> loopback pinning for NCCL/Gloo (~1,440 veth interfaces wedge `accelerate
> launch` in D state at `netlink_dump`). Full detail in SPMEM.md §10.8.

## Memory + attention gotchas (already fixed — do not re-break)

- The full pipeline (CogVideoX-5B + T5 + 49-frame VAE encode) needs **~80 GB**
  for the native path (OOMs on a 44 GB L40S). `run_spmem_generation.py` supports
  `SPMEM_OFFLOAD=1` (default) → `enable_model_cpu_offload()` to fit ~44 GB; set
  `SPMEM_OFFLOAD=0` on an 80 GB GPU for speed.
- Loading the 5B model + T5 needs **>48 GB CPU RAM** — request **≥160 GB**.
- **Do NOT** call `enable_xformers_memory_efficient_attention()` — it replaces
  CogVideoX's attention processor and breaks the text/visual token split
  (226-vs-17550 shape error). CogVideoX uses efficient SDPA natively.
- The manual `pipe.vae.encode()` in `_generate` bypasses the offload hook, so it
  explicitly moves the VAE to GPU first — keep that.

## Key scripts (`scripts/spmem/`)

| script | env | what |
|---|---|---|
| `export_spmem_inputs.py` | 3d-belief | Phase A0: VGGT memory + camera path per episode/step → `outputs/spmem_inputs/<task>/` |
| `run_spmem_generation.py` | spmem | Phase A1: tracking render + CogVideoX → cached keyframes |
| `spmem_vggt_model.py` (in `wm_baselines/world_model/`) | 3d-belief | Phase B replay model |
| `validate_conventions.py` | spmem | pose/letterbox correctness gate (already passed visually) |
| `build_spoc_clips.py` / `render_spoc_clips.py` | 3d-belief / spmem | adaptation corpus (contamination-guarded) |
| `check_overfit.py` | spmem | single-scene overfit visual gate before full finetune |
| `full_pipeline.sh` | both | run gen → eval → overfit finetune in ONE session |
| `make_comparison_table.py` | 3d-belief | RESULTS.md-style table with per-row episode counts |
| `py3db` | — | wrapper: runs the 3d-belief python with the right `LD_LIBRARY_PATH` (open3d needs libGL) |

## Running it

- `slurm/*.sbatch` are the batch jobs; `scripts/spmem/full_pipeline.sh` runs
  everything on one interactive/held node.
- **obj_perm needs NO API keys** (geometric occupancy metric + local
  SigLIP/LPIPS) — it's the first achievable comparison. **obj_comp** (the
  RESULTS.md headline) and **room_comp** need `GEMINI_API_KEY` (segmentation) +
  `OPENAI_API_KEY` (`gpt-5-mini` recognition) in the metric path.
- Seed **4242** everywhere (RESULTS.md value; the rollout scripts default to 42).

## Fairness invariants — do not violate

1. `SpMemReplayModel` overrides only the generator; geometry + metrics inherited.
2. Adaptation corpus excludes every house appearing in 3D-CORE (asserted in
   `build_spoc_clips.py`). 66/135 val houses overlap — the clean set is 41
   houses / 438 clips.
3. Memory point cloud comes from the SPOC-finetuned VGGT — same geometry the
   baseline gets, not GT depth, not DA3.
4. SpMem and DFoT rows run on the identical episode subset + seed.
5. `dfot_finetune_spoc.ckpt` was tuned on the full SPOC train split; we adapt
   SpMem on contamination-free SPOC *val* trajectories — a documented asymmetry
   (see `SPMEM.md` §10.2).

## Status / next steps

See `outputs/SPMEM_RUN_STATE.md` (regenerated per run). As of handoff: pipeline
built + fixed end-to-end; convention gate passed visually; the memory/attention
bugs above are resolved. Not yet done: a completed generation run and the eval
numbers (was blocked on GPU queue latency), and the SPOC finetune. On a
dedicated node these run via `full_pipeline.sh`.
