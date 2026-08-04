# The 3D-CORE obj_comp metrics are broken by an upstream Gemini change

Written 2026-07-30 for whoever maintains `scripts/calculate_metrics/` and
`wm_baselines/agent/vlm/object_detection.py`.

**Summary.** Running the official pipeline today produces `metric_bev_iou` and
`metric_iou_3d` of **exactly 0.0 for every episode of every model**, and a
`metric_chamfer` that is a fallback penalty rather than a measurement. Nothing
raises, nothing warns. The cause is entirely outside this repo: `gemini-2.5-flash`
changed the format of its segmentation masks. A second, independent effect from
the same API depresses SigLIP and Recognition.

Neither is a bug in the metric formulas, and neither is caused by any particular
world model.

---

## Cause 1 — the segmentation mask no longer decodes (fatal, deterministic)

### What changed

`segment_label_with_gemini` (`object_detection.py:210`) asks for
`box_2d`, `mask`, `label` as JSON. Gemini used to return `mask` as a base64 PNG
data URI. As of 2026-07 it returns a **codebook token sequence**:

```json
[{"box_2d": [543, 0, 998, 489],
  "mask": "<start_of_mask><seg_93><seg_14><seg_20><seg_58>...",
  "label": "the sofa"}]
```

Verified against the live API: `has data:image = False`, `seg_tok = True`.

### Where it breaks

`sv.Detections.from_vlm(vlm=sv.VLM.GOOGLE_GEMINI_2_5, ...)` in
`supervision 0.29.1` looks for `data:image/png;base64,...`. It finds none, and
returns a detection with a correctly parsed **box** and an **all-zero mask**.
No exception is raised.

### Why the failure is silent and total

`spoc_obj_completion_task_manager.py::_calculate_rendered_metrics` guards only
against *no detection at all*:

```python
if len(detections) == 0 or detections.mask is None:
    ...return empty...
```

An empty-but-present mask passes this guard, and the code proceeds to print
`Object 'sofa' detected by VLM.` It then does:

```python
target_pcd = self._masked_depth_to_world_pcd(depth, target_mask, ...)
if len(target_pcd.points) > 0: box_aabb = box3d_from_aabb(...)
else:                          box_aabb = None      # "Rendered target PCD is empty."
```

`_masked_depth_to_world_pcd` computes
`valid = mask & isfinite(depth) & (depth > 1e-6)`. With an all-zero mask,
`valid` is empty, so the point cloud is empty and `rendered_bbox_3d` is `None`.
Then in `obj_comp_reasoning_agent.py:103-104`:

```python
metric_bev_iou = bev_iou(...) if (rendered_bbox_3d is not None and ...) else 0.0
metric_iou_3d  = iou_3d(...)  if (rendered_bbox_3d is not None and ...) else 0.0
```

both take the `0.0` branch, and `metric_chamfer` silently substitutes
`default_chamfer_from_gt(gt_pcd)` — a penalty, not a measurement. So a broken
mask reads as "the model predicted nothing useful".

### Evidence it is universal and model-independent

Instrumented print from inside `_masked_depth_to_world_pcd`, one step:

```
depth(240,240) finite=57600 min=0.728 max=11.378 | mask(240,240) true=0 | valid=0
```

The depth is perfect. The mask is empty.

Full **DFoT-VGGT** run (this repo's own baseline, its own checkpoint and
workspace, 232 episodes):

```
Gemini detections (n>=1)      : 744
detections with an EMPTY mask : 744     (100%)
```

Per call the pattern is `1/1`, `2/2`, `3/3` … `12/12` empty — not a single
usable mask in the entire run. The same holds for the GT side? No: the GT path
does **not** use Gemini. It uses AI2-THOR's own semantic buffer by exact colour
match (`np.all(np.array(semantic) == np.array(color), axis=-1)`), which is why
GT masks are fine (e.g. 6788 true pixels) while rendered masks are empty.

### No clean restoration exists

* `gemini-2.0-flash` and `gemini-2.5-flash-lite`: **404** for this key.
* Prompting explicitly for base64 PNG: still returns `<seg_>` tokens.
* `_extract_mask_seeded` in the task manager is **dead code** — nothing calls it,
  and `_calculate_rendered_metrics` takes a `seed=` argument it never uses.

### Workarounds implemented here (opt-in, off by default)

`object_detection.py` now has two repairs, both gated by env var, both no-ops
unless enabled. `MASK_MODE` in `scripts/lyra/run_eval_row.sh` selects them.

* `WM_MASK_FROM_BOX=1` — fill an empty mask with its own `box_2d` rectangle.
  Functional, but a box is much looser than an instance mask: it admits
  background pixels at other depths and inflates the object's 3D extent, so
  geometry numbers are **not** comparable to previously published ones.
* `WM_MASK_SAM=1` — prompt `facebook/sam-vit-base` with Gemini's `box_2d` to get
  a tight instance mask. Closer to the original semantics and independent of
  Gemini's mask format. **Not yet validated** — the test is whether a DFoT-VGGT
  row scored this way returns to its published values.

Whichever is used must be used for **every row in a comparison, or none**.

---

## Cause 2 — the detection gate (partial, affects all five metrics)

Separately from the mask, Gemini sometimes returns **no detection at all**. That
path *is* handled — and it hard-zeroes everything:

```python
ret = {"rendered_bbox_2d": None, "rendered_bbox_image": None,
       "rendered_target_pcd": o3d.geometry.PointCloud(), "rendered_bbox_3d": None}
if self.vlm is not None: ret["vlm_obj_recognition"] = 0
```

`rendered_bbox_image = None` then forces `clip_similarity = 0.0`,
`siglip_similarity = 0.0`, `lpips_distance = 1.0` in the agent. So a detection
miss contributes a hard zero to **all five** reported metrics.

Measured over 1040 steps per model:

| | steps with `siglip == 0.0` |
|---|---|
| DFoT-VGGT | 289 / 1040 (**27.8%**) |
| Lyra2-VGGT | 314 / 1040 (**30.2%**) |

Effect on the reported means (DFoT-VGGT):

| | SigLIP | Recognition |
|---|---:|---:|
| all steps | 0.652 | 0.549 |
| detected steps only | **0.903** | **0.760** |
| *published RESULTS.md* | *0.857* | *0.838* |

The published values sit next to the **detected-only** means, not the all-steps
means — i.e. the original run behaved like a population where detection mostly
succeeded.

Note this gate also silently suppresses geometry: a detection miss produces the
same empty point cloud as Cause 1, from a different branch.

---

## What is *not* the cause (each checked)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| The metric formulas are wrong | No | `bev_iou`, `iou_3d`, `chamfer_np`, `obj_comp_metrics.py` all unmodified (`git diff` empty) |
| Wrong seed | No | Both runs `SEED=4242` per RESULTS.md:3; `reasoning.sh:173` defaults to 42, so the README default alone would be wrong |
| Different episode set | No | Both rows over the same 232 episodes, producing **identical per-bin step counts** (238/72/265) |
| Gemini run-to-run randomness | Not sufficient | Same seed, same 20 episodes, run twice: only 47.9% of steps bit-identical, but **aggregate BEV IoU moved 0.197 → 0.192 (0.005)** against a 0.187 gap to published — ~37x smaller than the effect being explained |
| The `>0.3` episode filter | Not a *difference* | See below |
| A particular world model's output | No | 744/744 empty masks on DFoT-VGGT, which shares no generator code with the new baseline |

### On the `>0.3` filter — a real bug, but not an explanation

`_discover_metric_files` documents *"only … episodes whose last metrics file has
both `metric_bev_iou` and `metric_iou_3d` > 0.3"* and carries the comment
`# Must have both metrics and both strictly > 0.3`, but the code binds
`bev_val` / `iou3d_val` and **never compares them to 0.3**. Every episode with
parseable metrics is included (232 reported "Included" where 16 qualify).

`git log --follow` shows the file has exactly **one commit** and the threshold was
never present, so this was equally inert for the published numbers. It is a real
bug worth fixing, but it is a *constant* across old and new runs and therefore
does not explain any discrepancy.

Same function, second bug: `sorted(metrics_dir.glob("metrics_*.json"))` sorts
lexicographically, so `metrics_10.json` precedes `metrics_2.json` and the "last"
metrics file is not the final step for episodes with >10 steps (17 of 232 here).

---

## Questions for whoever ran the published numbers

1. When `obj_comp_metrics.py` ran, roughly how many episodes did it print as
   `Including episode:` — ~200, or ~20? That settles whether the `>0.3` filter
   was inert then too.
2. Roughly what fraction of steps logged `Object '<x>' NOT detected by VLM`?
   That calibrates how much of Cause 2 is recent drift versus longstanding.
3. Was `gemini-2.5-flash` pinned to a dated snapshot, or the floating alias?
4. Were the `UnboundLocalError` (`ep_save_path` referenced before assignment in
   the per-episode `except`) and the `to_pil` zero-size-crop `ValueError` hit,
   and how were dropped episodes handled?

## Why the format changed (measured, plus one inference)

Masks were **always** `<seg_>` codebook tokens internally (PaliGemma-style); the
**API layer** decoded them into base64 PNG before returning. That is why
segmentation only ever cost ~123 output tokens despite the verbose JSON — the PNG
was synthesised server-side, not generated by the model.

What is measurable now:

| model | mask format returned |
|---|---|
| `gemini-2.5-flash` | raw `<seg_>` tokens (**undecodable**) |
| `gemini-2.5-pro` | raw `<seg_>` tokens |
| `gemini-2.5-flash-lite`, `gemini-2.0-flash` | **404 — retired** |
| `gemini-3-flash-preview`, `gemini-3.5-flash` | **polygon** vertices |
| `gemini-robotics-er-1.6-preview` | RLE string (~65 KB) |
| **`gemini-robotics-er-2-preview`** | **polygon vertices (~230 B)** |

`gemini-2.5-flash` **no longer appears in `models.list()`** at all, yet calls to
it still resolve — it is a deprecated hidden alias. The inference (not confirmed
by any changelog) is that it now routes to a backend that skips the retired PNG
decoder, so the raw tokens leak through, while newer generations moved to
polygons. The 2.5 aliases are stranded between the two.

Corroborating oddity: forcing `response_mime_type='application/json'` on
`gemini-2.5-flash` returns base64 of an *undocumented binary* format
(`\x80\x04\x96...`, not PNG), 87 KB for a single mask and truncated by the output
limit. A different broken path, same missing decoder.

## Recommendation

**Use `gemini-robotics-er-2-preview` and rasterise its polygon.** It is Google's
embodied-reasoning model — the right tool for a spatial benchmark — the output is
~230 bytes instead of 87 KB, and a filled polygon is a genuine tight instance
mask, which is what the original base64 PNG provided.

Implemented here as `WM_MASK_POLY=1` with `WM_SEG_MODEL=gemini-robotics-er-2-preview`
(`_detections_from_polygon_json`). Both `box_2d` and the polygon vertices are
`[y, x]` normalised to 0-1000; verified by checking the rasterised polygon lands
inside `box_2d` (x∈[2,118], y∈[131,240] against box y 131-240, x 0-118).

Fallback if changing the segmentation model is unacceptable: `WM_MASK_SAM=1`
keeps `gemini-2.5-flash` as the *detector* (so detection behaviour matches the
published run) and uses local SAM prompted with its box for the *mask* only,
removing the API-format dependency permanently.

**Either option must be validated the same way:** score DFoT-VGGT with it and
check whether it returns to its published 0.372 / 0.242 / 0.189 at visibility
0.95. Until that calibration passes, the geometry columns of the existing table
cannot be reproduced by anyone, for any model.
