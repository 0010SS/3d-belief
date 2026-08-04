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

## Scoring an obj_comp row — READ THIS BEFORE TRUSTING ANY NUMBER

Established while producing the Lyra-2 row (2026-07-29/31). Full detail in
[`GEMINI_EVAL_BREAKAGE.md`](GEMINI_EVAL_BREAKAGE.md). Applies identically to
SpMem — nothing here is Lyra-specific.

### The eval silently produced all-zero geometry, and it was not the model

`gemini-2.5-flash` stopped returning masks as base64 PNG; it now emits
`<start_of_mask><seg_N>...` codebook tokens. `supervision 0.29.1` decodes those
to an **all-zero mask while parsing the box correctly**, so nothing raises: the
log cheerfully prints `Object 'x' detected by VLM`, the masked point cloud comes
back empty, `rendered_bbox_3d` is None, **`metric_bev_iou` and `metric_iou_3d`
are exactly 0.0**, and `metric_chamfer` silently substitutes
`default_chamfer_from_gt` — a penalty, not a measurement.

Measured on a full DFoT-VGGT run: **744 detections, 744 empty masks (100%)**.
Two false leads were eliminated first: VGGT depth was fine (57,600/57,600 finite
pixels, 0.73-11.38 m) and the letterbox crop was fine.

**If you see BEV IoU = 3D IoU = 0.000, do not report it as a model result and do
not debug the generator. Check the mask first.**

The fix is already in `wm_baselines/agent/vlm/object_detection.py` and matches
the collaborator's protocol — **do not change it, and do not diverge from it**:

* `MODEL_NAME = "gemini-robotics-er-1.6-preview"` (chosen for mask-area
  stability: sd 1.3% vs 3.3% for `gemini-3.5-flash`, which returned a usable
  mask in 0/5 trials)
* `_detections_from_gemini` replaces `sv.Detections.from_vlm`, handling polygon
  `[y,x]`, rectangle unions `[y0,x0,y1,x1]`, a flat alternating `y,x` run, and
  legacy base64 PNG — **discriminated by element arity, because the format
  varies per call even for a fixed model**
* undecodable detections are **dropped**, never passed downstream as a blank
  mask

Everything else is untouched: `obj_comp_metrics.py`, the task manager, the
reasoning agent, and the metric implementations.

### How to run it

```bash
bash scripts/lyra/run_eval_row.sh <agent_key> <trace_dir_name> <gpus> <passes>
# SpMem:
bash scripts/lyra/run_eval_row.sh obj_comp_spmem_vggt spoc_obj_completion_spmem_vggt 4,5,6,7 4
```

It wraps the README entry point (`scripts/rollouts/reasoning.sh`) unchanged and
adds only what long runs need: episode sharding across GPUs, retry passes, and
orphan cleanup. Then score with the stock aggregator:

```bash
scripts/spmem/py3db scripts/calculate_metrics/obj_comp_metrics.py \
    outputs/<trace_dir_name> --outdir outputs/analysis/<tag> --bins 10
scripts/spmem/py3db scripts/spmem/make_comparison_table.py --run "SpMem-VGGT=outputs/analysis/<tag>"
```

Check progress/completeness with
`scripts/spmem/py3db scripts/lyra/eval_status.py --trace outputs/<dir> [--no-gen-check]`.
An episode is complete only when its `metrics_*.json` count equals its exported
`step_*.npz` count.

### Operational traps that cost hours

* **Use GPUs 4-7.** GPUs 0-2 wedge in AI2-THOR init on this node — three shards
  sat 54 minutes without starting a single episode while 4-7 ran normally.
* **Reap orphaned renderers.** `thor-CloudRendering` outlives its parent python
  and re-parents to init; 11 orphans from killed runs starved every new
  `CreateHouse` call. `run_eval_row.sh` does this per pass; do it manually after
  any kill. Nothing else on this node runs AI2-THOR.
* **Stagger shard launches ~25 s.** 5 s was not enough; concurrent `CreateHouse`
  calls time out.
* **A transient Gemini 503 abandons an episode mid-way**, and because the
  workspace's bare `except:` still calls `save()`, the truncated episode looks
  finished. `obj_comp_metrics.py` then scores it at whatever step it died on.
  The retry passes handle this — do not skip them.
* **`ep_save_path` crash.** The stock per-episode `except:` calls
  `self.save(ep_save_path)` before that variable is assigned, so an AI2-THOR
  `reset()` failure raises `UnboundLocalError`, escapes the handler and kills the
  whole run (cost: ~30 episodes). The DFoT and Lyra-2 workspaces are patched with
  `ep_save_path = None`; **apply the same one-line guard to the SpMem workspace.**
* **Episode `96_27_ObjaSock|5|35` cannot complete** — `to_pil(gt_bbox_image)` →
  `np.nanmax` on a zero-size GT crop raises `ValueError`. Pre-existing; drop it
  symmetrically from every row (231/232).

### Reading the numbers honestly

* **The `>0.3` episode filter never runs.** `_discover_metric_files` documents it
  and even comments `# Must have both metrics and both strictly > 0.3`, but binds
  `bev_val`/`iou3d_val` and never compares them. 232 episodes are "Included"
  where 16 qualify. `git log` shows the threshold was never present in any
  commit, so published numbers are unfiltered too — it is a constant, not a
  discrepancy. **Do not "fix" it for one row only.**
* **`N` counts step records, not episodes**, and mid-visibility bins are thin:
  episodes average 4.5 steps and visibility jumps ~0 → 1.0, so the 0.55 bin draws
  on **51 of 232 episodes (22%)** while 0.05/0.95 draw on 210/221. Report the
  per-row episode count.
* **Chamfer is centroid-centred and squared.** Both point clouds are translated
  to the origin before comparison, so it measures **shape only — all translation
  error is removed** — and `chamfer_np(squared=True)` returns m², so 0.12 is
  ~0.25 m RMS, not 12 cm. It can also reward under-segmentation.
* **~53% of steps yield no usable mask**, but that tracks visibility (75% at
  0.05, ~33% at 0.85) — at low visibility the target genuinely is not in frame,
  so returning nothing is correct. Those steps hard-zero **all five** metrics via
  the early return, which is why absolute values sit below the old protocol's.
* **Report the standard binned `obj_comp_metrics.py` output** in the paper table,
  because that is what the re-run baselines use. `scripts/lyra/interp_table.py`
  (per-episode interpolation at fixed visibility, 4x the coverage) and
  `--detected-only` are companion analyses — **only valid if every row is
  recomputed the same way.**

## Fairness invariants — do not violate

1. `SpMemReplayModel` overrides only the generator; geometry + metrics inherited.
2. Adaptation corpus excludes every house appearing in 3D-CORE (asserted in
   `build_spoc_clips.py`). 66/135 val houses overlap — the clean set is 41
   houses / 438 clips.
3. Memory point cloud comes from the SPOC-finetuned VGGT — same geometry the
   baseline gets, not GT depth, not DA3.
4. SpMem and DFoT rows run on the identical episode subset + seed.
4b. **Every row in a comparison must be scored with the same segmentation model
   and mask parser.** `gemini-robotics-er-1.6-preview` + `_detections_from_gemini`
   is now the protocol. A row scored with the old `gemini-2.5-flash` path has
   BEV/3D IoU of exactly 0.0 and a penalty chamfer, and is not comparable to
   anything — including the published `RESULTS.md` rows, which predate the API
   change. See the scoring section above.
5. `dfot_finetune_spoc.ckpt` was tuned on the full SPOC train split; we adapt
   SpMem on contamination-free SPOC *val* trajectories — a documented asymmetry
   (see `SPMEM.md` §10.2).

## Status / next steps

See `outputs/SPMEM_RUN_STATE.md` (regenerated per run). As of handoff: pipeline
built + fixed end-to-end; convention gate passed visually; the memory/attention
bugs above are resolved. Not yet done: a completed generation run and the eval
numbers (was blocked on GPU queue latency), and the SPOC finetune. On a
dedicated node these run via `full_pipeline.sh`.
