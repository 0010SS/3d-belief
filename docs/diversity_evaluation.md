# Diversity and Calibration of 3D-Belief's Multi-Hypothesis Belief

Response to the reviewer question:

> *"Are there quantitative metrics for the diversity or calibration of the
> multi-hypothesis belief? Do the sampled hypotheses truly capture the actual
> uncertainty, or do they collapse into a single mode?"*

That is three questions. The short answer is that the hypotheses are **structurally
diverse but quantitatively overconfident**: they do *not* collapse to a single
mode, but their spread is roughly 6–10× too small relative to the model's own
error.

---

## 1. What we ran

**Setup.** For each of **N = 40** scenes we take a *single* observation and draw
**K = 10** beliefs from it, varying only the diffusion sampling seed
(`4242 + k`). Every belief is conditioned on identical inputs, so all variation
between them is the model's own sampling stochasticity — this is *conditional*
diversity, the quantity the reviewer is asking about, as opposed to FID/FVD which
measure distributional match over a dataset.

| | |
|---|---|
| Model | 3D-Belief (`3d_belief_spoc.pt`) |
| Scenes | 40, from SPOC `test`, **one observation per distinct scene** |
| Hypotheses | K = 10 per observation (400 belief samples total) |
| Output per belief | 3D Gaussian point cloud (~32.8k points before filtering) |
| Ground truth | back-projected SPOC depth + pose from frames the model did **not** observe |
| Compute | one GPU, ~55 min sampling; metrics computed offline on CPU |

**Why one observation per scene.** Drawing several windows from the same house
would make episodes statistically dependent and shrink confidence intervals
artificially. An early version of this experiment drew 30 windows from only 6
houses; that was corrected to a strict one-per-scene rule, enforced by assertion.

**Ground truth needs no annotations.** Because SPOC ships per-frame depth and
pose, the true scene geometry is just those depth maps back-projected into world
coordinates. No VLM, no segmentation, no object labels are involved anywhere in
this evaluation.

### The evaluation region Ω

This is the methodological core, and the results are meaningless without it.

```
Ω  =  { region ground truth actually covers }  ∩  { NOT visible in the context frame }
```

Both halves are load-bearing:

- **Excluding context-visible space.** ~73% of each belief's points fall in the
  region the model *already saw*. All hypotheses trivially agree there, so
  including it dilutes measured diversity toward zero.
- **Excluding never-observed space.** ~6% of belief points land where no GT
  camera ever looked. There is no ground truth to be right or wrong about, so
  scoring them as "error" would penalise the model for the very behaviour we are
  measuring.
- **The remaining ~21% is Ω** — where the model must genuinely predict *and*
  where ground truth exists to check against.

Crucially, **spread and error are both measured over Ω**. Computing them over
different supports makes their ratio uninterpretable, and in early runs it
changed the answer by 2–3×.

**GT coverage is computed by ray-sweep**, marching from each GT camera to each
pixel's measured 3D endpoint and marking every cell along the way as covered.
This distinguishes *swept-and-seen-to-be-empty* (a hallucination there is a real
error) from *never-seen* (unknowable). An earlier version used proximity to GT
points instead, which silently hid hallucinated geometry in known-empty space and
inflated one scene's score from 0.31 to 0.66. That version was discarded.

**Filtering.** Gaussians are kept if `opacity ≥ 0.1` and largest axis `≤ 0.3 m`,
the repository's own thresholds for distinguishing real surfaces from
"uncertainty blobs." We deliberately did *not* apply the repo's
`occupancy_max_range_m = 4.0` cut: that is a near-field constraint for local
occupancy-grid ingestion, not a validity filter, and it truncates legitimate
geometry in rooms larger than 4 m.

---

## 2. The metrics

| Metric | Definition | What it answers |
|---|---|---|
| **TMD** (Total Mutual Difference) | mean pairwise Chamfer distance among the K beliefs, over Ω | Are the hypotheses different at all? |
| **CD-to-GT** | mean Chamfer from each belief to ground truth, over Ω | How wrong is a typical hypothesis? |
| **Spread–error ratio** | TMD / CD-to-GT | **Calibration.** Is the spread the right *size*? |
| **Participation ratio** | `(Σλ)² / Σλ²` over eigenvalues of the K×K belief-similarity matrix | Effective number of distinct modes |
| **Best-of-K** | min over K of CD-to-GT, vs. the mean | Does the hypothesis set *contain* the truth? |

**The spread–error ratio is the key metric**, and it is the one that answers the
reviewer's actual question. It comes from ensemble forecasting: a well-calibrated
ensemble disagrees with itself about as much as it disagrees with reality, giving
a ratio near 1. A ratio far below 1 means the ensemble is **overconfident** — it
produces variation, but far too little of it. This is "collapsed toward a single
mode" expressed as a measurement rather than an assertion.

**The participation ratio separates two failure modes that a diversity number
alone conflates.** It reads ≈1 if all hypotheses are effectively identical, and
≈K if they are mutually unrelated. Two tight clusters read ≈2. This distinguishes
*genuine multimodality* ("the sofa is against the left wall, or the right wall")
from *per-sample jitter*, which a raw distance cannot.

**Validation.** The entire measurement chain was verified against a
**zero-diversity control**: K identical beliefs pushed through the identical
pipeline, which must yield TMD exactly 0 and participation ratio exactly 1. It
does, on all control scenes — exactly, not approximately.

---

## 3. Results

**N = 39 scenes** (40 sampled; 1 excluded by a numerical eigendecomposition
failure, `episode_000073`, reported rather than silently dropped).

### Headline

| Quantity | Value |
|---|---|
| **Spread–error ratio (weighted)** | **0.155** |
| Spread–error ratio (unweighted mean) | 0.183 |
| Bootstrap 95% CI | **[0.101, 0.231]** |
| Median TMD | 0.105 m |
| Median CD-to-GT | 1.085 m |
| **Participation ratio** | **median 4.12 of K=10** (min 3.00, max 4.91) |
| Best-of-10 improvement over mean CD | 5.7% median (10.4% mean) |

Per-scene ratio distribution (min / Q1 / median / Q3 / max):
**0.009 / 0.036 / 0.087 / 0.267 / 1.060**

- 37 of 39 scenes below 0.5
- 27 of 39 below 0.25
- 1 of 39 at or above 1

The weighted headline weights each scene by its Ω point count, so scenes with
thin evaluation regions contribute proportionally less. This weighting rule, the
Ω definition, the filters, and K were all **fixed in writing before the data
existed**.

---

## 4. Analysis

### The two questions have different answers

**"Do they collapse into a single mode?" — No.**
The participation ratio is **4.12 of a possible 10**, and never drops below 3.00
on any scene. Genuine collapse would read ≈1. The hypotheses form roughly four
structurally distinct modes; this is not jitter around a single mean.

**"Do they capture the actual uncertainty?" — No.**
The spread–error ratio is **0.155**, with a confidence interval that excludes 1
decisively. A typical pair of hypotheses differs by 0.105 m while a typical
hypothesis is 1.085 m from truth — the ensemble disagrees with itself about **ten
times less** than it disagrees with reality.

The honest summary: **the belief is diverse but overconfident.** It proposes
several genuinely different world states, but they are clustered far too tightly
around one another given how wrong they actually are.

### Best-of-K corroborates this independently

Taking the best of 10 hypotheses improves Chamfer by only **5.7%** over the mean.
If the hypotheses spanned the true uncertainty, drawing ten samples should
frequently land one much closer to the truth. That it barely helps is a second,
independent signature of under-dispersion — and it does not rely on the
spread–error ratio at all.

### Per-scene variance is large and should not be hidden

The ratio spans 0.009 to 1.060, a >100× range, and the median (0.087) sits well
below the mean (0.183), so the distribution is strongly right-skewed. A handful
of scenes are close to calibrated; most are severely overconfident. Any summary
that reports only the mean overstates how uniform the finding is.

### A concern that did not materialise

Chamfer distance violates the triangle inequality, so the similarity matrix fed
to the participation ratio is not guaranteed positive semi-definite, and negative
eigenvalues would be silently clipped. We measured the clipped mass explicitly:
it is **0.0 on all 39 scenes**. The participation ratio is therefore trustworthy
here rather than resting on discarded negative mass.

---

## 5. Scope and limitations

- **3D-Belief only.** DFoT-VGGT was not run; conditioning it on a single
  observation needs different plumbing and was deferred.
- **Single observation, not closed-loop navigation.** These numbers describe the
  belief conditioned on one frame, not belief evolution during a rollout.
- **K = 10.** Both TMD and the participation ratio depend on K; the participation
  ratio in particular is bounded above by K.
- **N = 39 usable scenes**, with wide per-scene variance.
- **Ω is ~21% of belief output.** The remaining ~73% is trivially observed and
  ~6% is unfalsifiable. This is a property of the setup, not a defect, but it
  means the metrics speak to a fifth of what the model emits.
- One scene failed numerically (`episode_000073`); recovery with a more robust
  eigensolver has not yet been attempted.

---

## 6. Suggested framing for the response

The reviewer's suspicion is **partly correct, and we should say so directly.**
The hypotheses do not collapse — that specific concern is answered with a number
(participation ratio 4.12 of 10). But they are meaningfully under-dispersed, and
claiming otherwise would not survive a reviewer running this measurement
themselves.

### Important: which mechanism this measures — UNRESOLVED

This evaluation measures **posterior sampling**: K draws of the belief from one
fixed observation and one fixed target view, varying only the diffusion noise.
For a diffusion model that is what "sample the belief K times" means — the noise
is the hypothesis, and there is no separate mechanism to invoke.

However, a code audit found **no native multi-hypothesis machinery**:
- every `.sample()` call in the belief path uses `batch_size=1`
  (`belief_3d_model.py:429,558,634`; `compare_samplers.py:210,240`;
  `temporal_inference.py:364,405`)
- no code path draws multiple samples of the *same* view
- the planner's `k` is `sample_simple_frontier_goals(..., k: int = 3, ...)` —
  **three frontier goal candidates**, each imagined exactly once by
  `render_goal_images`

If the paper's "three hypotheses per planning step" refers to that `k`, then it
is diversity in *where to look*, not in *what might be there*, and the
45.83% → 35.14% single-hypothesis ablation tests goal-candidate breadth rather
than posterior spread. **Those are different quantities and must not be conflated
in the response.** An earlier draft of this document linked them; that link was
wrong and has been removed.

This does not affect the validity of the numbers above — they characterise the
belief posterior, which is what the reviewer's "do they capture the actual
uncertainty" asks about. It affects only which of the paper's claims they speak
to. **Resolve which mechanism the paper describes before drafting the response.**
