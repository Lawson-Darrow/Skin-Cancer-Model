# RQ4 — Skin-tone fairness on DDI (result)

*Result for RQ4 (2026-06-02). Design + Codex reviews: [`RQ4_DESIGN.md`](RQ4_DESIGN.md). Raw numbers:
[`../runs/rq4_fairness_forkA.json`](../runs/rq4_fairness_forkA.json),
[`../runs/rq4_fairness_forkB.json`](../runs/rq4_fairness_forkB.json). Dataset: DDI (Daneshjou 2022),
656 clinical photos / 570 patients, biopsy-confirmed, FST tertiles I–II (n=208, 49 malignant),
III–IV (n=241, 74), V–VI (n=207, 48). DDI ships **no patient/lesion ID**, so all CV here is
**image-disjoint exploratory**, not patient-disjoint.*

## What this is

Two analyses of skin-tone performance for malignant-vs-non-malignant classification, staged so the
second controls the confound in the first. Primary metric: **sensitivity at a fixed 80% specificity**
(equalized-specificity: fix specificity globally, then compare per-group sensitivity), with AUC and
partial-AUC (specificity ≥ 0.8) as **threshold-free key secondary** metrics. Bootstrap CIs are used
for all subgroup/gap claims; seed mean ± std is reported as run-to-run *stability*, not sampling
uncertainty.

- **Fork A — cross-modality source-locked stress test.** The 3 leakage-controlled clean models
  (trained on HAM10000 *dermoscopy*) with their operating point frozen on HAM validation, pushed onto
  DDI *clinical photos*. This is a **stress test under severe domain shift, not a clean fairness
  estimate.**
- **Fork B — within-clinical target-domain fine-tune.** EfficientNetV2S fine-tuned *on DDI itself*
  (image-disjoint 5-fold CV × 3 seeds, pooled out-of-fold), so modality is held constant.

## Fork A — directional stress test (modality-confounded)

Pooled AUC collapses from ~0.93 on HAM dermoscopy to **0.59–0.69** on DDI clinical photos, and the
HAM-frozen 80%-specificity point does not transfer (observed DDI specificity 0.58–0.79). The
light-vs-dark (I–II minus V–VI) sensitivity gap, at each model's frozen point:

| model | I–II sens | V–VI sens | gap | gap 95% CI | V–VI AUC |
|-------|:---------:|:---------:|:---:|:----------:|:--------:|
| EfficientNetB0 | 0.531 | 0.375 | +0.156 | [−0.05, 0.34] | 0.551 |
| EfficientNetV2S | 0.694 | 0.500 | +0.194 | [0.01, 0.38] | 0.603 |
| MobileNetV2 | 0.735 | 0.312 | +0.422 | [0.24, 0.59] | **0.469** |

All three lean the literature-established direction (lower dark-skin sensitivity); MobileNetV2 is
starkest, with V–VI AUC **below chance (0.47)**. But this is a **domain-shift failure** (dermoscopy
model on clinical photos), not necessarily a skin-tone/biology effect — modality shift, camera,
anatomy and diagnosis mix are all confounded with tone here. Fork A's job is only to motivate fork B.

## Fork B — within-clinical (modality held constant), EfficientNetV2S × 3 seeds

Pooled OOF AUC 0.699 ± 0.007. Per-FST (mean ± seed-std; per-seed bootstrap CIs in the JSON):

| FST | n_pos | n_neg | sens @80% spec | specificity | AUC | pAUC@spec80 |
|-----|:-----:|:-----:|:--------------:|:-----------:|:---:|:-----------:|
| I–II | 49 | 159 | 0.599 ± 0.025 | 0.782 ± 0.025 | 0.717 ± 0.013 | 0.646 ± 0.011 |
| III–IV | 74 | 167 | 0.451 ± 0.013 | 0.828 ± 0.017 | 0.691 ± 0.012 | 0.618 ± 0.011 |
| V–VI | 48 | 159 | 0.507 ± 0.010 | 0.788 ± 0.013 | 0.721 ± 0.015 | 0.624 ± 0.011 |

- **Per-FST AUC is flat:** V–VI (0.721) is on par with — slightly above — I–II (0.717). The global
  threshold yields near-equal specificity across groups (0.78–0.83), so the sensitivity comparison is
  at matched specificity.
- **Light-vs-dark sensitivity gap +0.092** (seed-std ±0.017), but the **per-seed bootstrap gap CIs
  all cross zero** ([−0.094, 0.30], [−0.095, 0.28], [−0.134, 0.28]). No statistically resolved gap in
  this setting.
- **Non-monotonic:** the *lowest* sensitivity is III–IV (0.451), not V–VI. With small subgroup
  positive counts and overlapping CIs we treat this as **hypothesis-generating**, not a stable
  ranking — and it argues against a simple "darker = worse" story.

## Sensitivity checks — the pattern holds across architectures

Re-running fork B with the other two backbones (each image-disjoint 5-fold × 3 seeds) confirms the
finding is not an EfficientNetV2S artifact. Per-FST AUC stays flat (V–VI on par with I–II) and the
light-vs-dark sensitivity gap stays small with CIs crossing zero in every case:

| backbone | light−dark sens gap (mean ± seed-std) | V–VI AUC | I–II AUC | pooled AUC |
|----------|:-------------------------------------:|:--------:|:--------:|:----------:|
| EfficientNetV2S (primary) | +0.092 ± 0.017 | 0.721 | 0.717 | 0.699 |
| EfficientNetB0 | +0.013 ± 0.051 | 0.614 | 0.629 | 0.644 |
| MobileNetV2 | −0.036 ± 0.059 | 0.666 | 0.654 | 0.681 |

The gap **changes sign across architectures** — the signature of noise around zero, not a systematic
Fitzpatrick effect. Most tellingly, **MobileNetV2 was the worst fork-A offender** (cross-modality
V–VI AUC 0.47, gap +0.42) yet within-clinical its gap is *negative* (dark skin slightly favored).
The collapse really does live in the domain shift, not the model. (EfficientNetB0/MobileNetV2 are
weaker fine-tunes overall on this small clinical set — lower pooled AUC — but the *fairness pattern*
is consistent.) Raw numbers: `runs/rq4_fairness_forkB_{effb0,mobilenetv2}.json`.

## Headline (carefully bounded)

The large dark-skin sensitivity gap in the cross-modality fork A **should not be read as a clean
Fitzpatrick effect.** It is tied to the HAM-dermoscopy → DDI-clinical shift: after within-clinical
fine-tuning and evaluation, per-FST AUCs are similar and the light-vs-dark sensitivity gap shrinks
and is **not statistically distinguishable from zero.** Fork A vs fork B differ in modality *and*
training domain *and* thresholding basis, so the honest claim is **"domain/modality shift likely
explains much of fork A,"** not "we proved the gap is an artifact."

## What this is NOT (the caveats that keep it honest)

- **Not "no fairness problem."** Failure to reject a gap ≠ evidence of equal performance. The point
  estimate still favors light skin (+0.092), and the CIs remain **compatible with clinically
  meaningful gaps (up to ~+0.30).** This study is **underpowered for an equivalence claim** —
  V–VI has only 48 malignant cases.
- **Exploratory, not patient-disjoint.** DDI has no patient IDs; folds are image-disjoint (small
  residual leakage; ~86 of 656 images share a patient). An email to the Daneshjou Lab for patient
  grouping would upgrade this.
- **One dataset, one thresholding policy** (though the pattern now holds across all three
  backbones — see the sensitivity-check section). **Equalized specificity does not guarantee
  equalized sensitivity, and AUC parity does not imply thresholded-performance parity** — we
  report both.

## Takeaway for the benchmark

RQ4 contributes the **honest, leakage-aware version** of the skin-tone-fairness axis: it shows the
field's headline "dark-skin collapse" is partly a domain-shift confound that a within-modality
evaluation substantially dissolves, while being explicit that the within-clinical study is
underpowered to declare parity. Combined with the dataset-landscape finding that **no diverse-skin-tone
*dermoscopy* dataset with biopsy-confirmed cancer exists**, the defensible conclusion is methodological:
cross-modality fairness numbers must be read as domain-shift-confounded, and a real dermoscopy fairness
estimate awaits data that does not yet exist.
