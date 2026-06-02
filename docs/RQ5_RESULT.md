# RQ5 — Perturbation-sensitivity diagnostics (result)

*Result for the lighter RQ5 (2026-06-02). Diagnostic only; builds on the leakage-controlled
clean models from RQ1/RQ2. Design + caveats: [`RQ5_DESIGN.md`](RQ5_DESIGN.md). Raw numbers:
[`../runs/rq5_shortcut.json`](../runs/rq5_shortcut.json).*

## What this is — and what it is not

We push **test-time** perturbed inputs through the three already-trained clean backbones
(EfficientNetB0, EfficientNetV2S, MobileNetV2; one seed each, lesion-grouped clean test
`T`, n=897, 757 benign) and measure how their malignancy scores move. Because these inputs are
out-of-distribution, the result is a **sensitivity** measurement — *"does blanking/altering this
region change the score?"* — **not** a reliance claim about natural inference. We do not report a
specificity-drop magnitude or a correct-vs-misclassified error tie-in; those need real-artifact
labels or a lesion segmenter and are deferred.

Two diagnostics, each with a paired bootstrap CI (2000 resamples on `T`):

1. **Occlusion.** full vs **center-only** (periphery blanked, center disk = coarse lesion proxy)
   vs **periphery-only** (center disk blanked). Run under **two fills** — `zero` (black) and
   `mean` (the image's mean colour) — because a black disk is itself a strong OOD edge cue, so
   mean-fill is the control that isolates *region information* from *fill artifact*.
2. **Synthetic artifacts on benign images.** add a synthetic ink blob / ruler ticks and measure the
   mean shift in predicted malignancy probability (Winkler-style stress test, synthetic artifacts).

## Headline numbers

AUC on `T` (full) and under occlusion. The **mean-fill** column is the trustworthy one for the
occlusion comparison (see "The fill matters" below).

| model            | full AUC | center-only (mean) | periphery-only (mean) | center-only (zero) | periphery-only (zero) |
|------------------|:--------:|:------------------:|:---------------------:|:------------------:|:---------------------:|
| EfficientNetB0   | 0.933    | 0.804 [.767,.839]  | **0.858** [.829,.884] | 0.807              | 0.833                 |
| EfficientNetV2S  | 0.928    | 0.764 [.723,.804]  | 0.781 [.739,.824]     | 0.829              | 0.776                 |
| MobileNetV2      | 0.920    | **0.820** [.783,.855] | 0.678 [.633,.724]  | 0.635              | 0.545                 |

Synthetic-artifact mean prob shift on benign images (positive = pushed toward "malignant", the
Winkler direction):

| model            | ink shift [95% CI]        | ruler shift [95% CI]      |
|------------------|---------------------------|---------------------------|
| EfficientNetB0   | **−0.039** [−.044, −.034] | +0.015 [.014, .017]       |
| EfficientNetV2S  | −0.006 [−.013, +.002] (n.s.) | −0.003 [−.005, −.000]  |
| MobileNetV2      | **+0.027** [.020, .032]   | +0.007 [.006, .008]       |

## Findings

**1. The three backbones differ markedly in how much they lean on non-lesion context.** Under the
mean-fill control, MobileNetV2 retains the most discrimination from the center/lesion region
(center-only 0.820) and the least from the periphery (0.678) — comparatively the most
**lesion-centric**. EfficientNetB0 is the opposite: periphery-only AUC (0.858) is actually
*higher* than center-only (0.804), so it pulls substantial signal from skin/context pixels.
EfficientNetV2S sits in between and roughly balanced (~0.78 both). All periphery-only AUCs stay
well above chance, so every model is at least somewhat context-sensitive — but the degree is an
architecture property, not a constant.

**2. The occlusion fill is itself a confound — and the control changed a conclusion.** Switching
zero→mean barely moves the EfficientNets (≤0.03 AUC) but swings MobileNetV2 hard: center-only
0.635→0.820, periphery-only 0.545→0.678. Under zero-fill alone, MobileNetV2 looks near-chance
everywhere, which would have read as "uses neither region." That is an artifact of its
`mobilenet_v2.preprocess_input` mapping black to a strong OOD input, not a property of the lesion
signal. **Without the mean-fill control we would have mis-concluded.** (Codex flagged this in the
sanity check; the result confirms the flag was load-bearing, not pedantic.)

**3. Honest negative: our synthetic ink does not reproduce the Winkler melanoma-inflation effect
across architectures.** Winkler (2019) showed surgical ink inflates real models' melanoma scores.
With *synthetic* ink, only MobileNetV2 moves in that direction (+0.027, CI excludes 0);
EfficientNetB0 moves the *opposite* way (−0.039, ink pushes benign cases more benign) and
EfficientNetV2S is null. Ruler shifts are tiny (≤0.015) regardless. The effects are small,
inconsistent in sign, and architecture-dependent — consistent with the design's OOD caveat: a
crude synthetic decal is not the real surgical-ink distribution, so this is a **negative result on
the synthetic proxy**, not evidence that the models are artifact-robust. Testing the real Winkler
effect needs real-artifact-stratified data, which HAM10000 does not label.

## Takeaways for the program

- **A real "reliance" claim needs masks/real-artifact labels.** Test-time occlusion measures
  sensitivity, and synthetic injection is a weak proxy. The defensible next step on shortcuts is
  real-artifact stratification or an off-the-shelf lesion segmenter — out of scope for the lighter
  RQ5, noted for later.
- **Architecture-dependent context-reliance** is a genuine (if modest) finding and a reason the
  RQ2 ensemble's diversity is more than noise: these backbones are reading different pixels.
- **Methodology lesson worth keeping:** perturbation diagnostics need a fill/normalisation control
  per backbone, because the perturbation can collide with each model's preprocessing.

*Scope honesty: single seed per backbone (diagnostic, not an estimator); center disk is a coarse
lesion proxy, not a true mask; CIs are bootstrap over the fixed `T` conditional on the trained
models.*
