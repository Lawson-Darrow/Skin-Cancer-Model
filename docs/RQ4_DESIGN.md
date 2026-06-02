# RQ4 — Skin-tone fairness under leakage control (design v3, DDI in hand)

*Design spec (2026-06-02). Builds on the leakage-controlled clean models from RQ1/RQ2 (saved at
`runs/shortcut_<backbone>_s0/model.keras`). Proposal context:
[`RESEARCH_PROPOSAL.md`](RESEARCH_PROPOSAL.md) §5 (RQ4) + §6. Supersedes the PAD-centric v2 —
**DDI is downloaded** (`data/ddi/`, 656 images + `ddi_metadata.csv`), so PAD-UFES-20 is dropped:
its FST V–VI cell was n=11 (not estimable) and it only ever existed as a stopgap for a gated DDI.
DDI turned out to be instant-on-registration, not a long DUA wait.*

## Objective and the open slice

The skin-tone gap is **established** (Daneshjou 2022, DDI). "Show the gap exists" is **not** the
contribution. Ours: report it (a) **under leakage control with standardized metrics**
(sensitivity-at-fixed-specificity + CIs, not raw accuracy-by-tone), and (b) honestly within the
known limits of fairness-metric methodology (Fitzpatrick is coarse/race-conflated; subgroup
reporting isn't standardized).

## The data (verified on download)

`data/ddi/ddi_metadata.csv` columns: `DDI_ID, DDI_file, skin_tone, malignant, disease`. Counts
match the portal exactly (integrity confirmed):

| FST group (`skin_tone`) | n   | malignant | benign |
|-------------------------|----:|----------:|-------:|
| I–II  (`12`)            | 208 | 49        | 159    |
| III–IV (`34`)           | 241 | 74        | 167    |
| **V–VI (`56`)**         | 207 | **48**    | 159    |

656 images / 570 patients. **`malignant` is a ready-made binary label and `skin_tone` is already
the FST tertile** — so DDI needs none of PAD's dx→binary mapping. Every cell is estimable.
**DDI is clinical photographs, not dermoscopy** — the modality confound below is the whole game.

## The modality confound (the design's central problem)

Our clean models are trained on **HAM10000 dermoscopy**; DDI is **clinical photos**. A frozen
HAM→DDI evaluation measures **modality shift × skin tone jointly** — a low score on FST V–VI could
be the camera, not the tone. The chosen approach (user decision 2026-06-02: **both, staged**)
addresses this with two analyses, the second of which removes the confound:

### Fork A — source-locked cross-modality stress test (directional baseline, cheap)

Reuse the 3 frozen HAM-dermoscopy clean models. Fit temperature + threshold **on HAM validation
only**, freeze that operating point, push all 656 DDI images through, report **per-FST sensitivity
and observed specificity** with clustered bootstrap CIs. This is the off-the-shelf-model stress
test (the shape of Daneshjou's own audit). **Framed strictly as directional/confounded** — the
per-tone gap rides on top of a large modality shift. Not the headline; the honest baseline. No
training; reuses the RQ5 model-loading harness.

### Fork B — within-clinical fairness (the clean headline, fine-tune on DDI)

Hold modality constant by fine-tuning **on DDI itself**, then measuring the per-FST gap *within*
clinical modality so it is attributable to tone (+ DDI's disease mix), not the camera.

**Patient-ID reality (Codex pass, confirmed against the DDI-Code loader + an external audit):** the
public DDI release ships **no patient or lesion identifier** — only `DDI_file`, `skin_tone`,
`malignant`, `disease`; filenames are sequential (`000001.png`). With 656 images / 570 patients we
**cannot** construct genuinely patient-disjoint folds, and DDI's terms **prohibit re-identifying**
patients (so no visual clustering). Therefore:
- **Action item (Lawson):** email AIMI / R. Daneshjou (roxanad@stanford.edu) requesting **anonymized
  patient-group IDs or official folds.** If they arrive, fork B becomes truly patient-disjoint.
- **Until then, fork B is "image-disjoint exploratory,"** explicitly labelled as such — NOT
  "patient-disjoint" or "fully leakage-controlled." The residual leakage is small (~86 images share
  a patient) but must be stated, not hidden.

Design:
- **Image-disjoint, FST-stratified K-fold CV (K=5)**, stratified by FST group **and** malignant
  label so every test fold carries all three tone groups near table prevalence. (Upgrades to
  patient-disjoint iff IDs arrive.)
- **Pooled out-of-fold (OOF) prediction table** — each image predicted once by the model whose fold
  excluded it; **metrics computed only over the pooled table.** **Do not report fold-level V–VI**
  (~10 malignant/fold is too small).
- **One locked primary model, not three co-primary** (Codex: DDI is too small to fine-tune 3
  backbones credibly). Pick **one** backbone (or the RQ2 ensemble) as primary and run it over **3
  seeds**; the other backbones are **sensitivity checks**, not headline. Report seed/split
  variability.
- **Overfitting controls:** freeze most layers (fine-tune head + last block only), strong
  augmentation, weight decay + dropout, low LR, early stopping — DDI's own paper used 60/20/20 +
  strong aug + 20 seeds precisely because the set is small.
- **Calibration/threshold:** within each fold, carve a calibration slice from the **training** side
  (disjoint from that fold's test) to fit temperature + one **global** threshold (never per-FST,
  never on test), **unweighted** (see prevalence note below). Apply the frozen per-fold point.

## Metric + threshold protocol (carried from the Codex review, still binding)

- **Primary metric: sensitivity at 80% specificity**, per FST group (sensitivity is the clinically
  load-bearing quantity for triage; fixing specificity stops one group's false-positive burden
  hiding in an accuracy number). **AUC and partial-AUC are KEY secondary metrics, not afterthoughts**
  — at V–VI's 48 positives, sens@spec is coarse (one TP ≈ 2.1 pp). **Do not lower the specificity
  target to prettify the result.**
- **Power caveat (state up front):** pooled V–VI has 48 positives, so the light-vs-dark sensitivity
  gap CI will likely be ≈ ±18–20 pp even before training variance. The gap is **descriptive, not
  powered** for modest differences — report it as such; no "no disparity" language.
- **Between-group gap** = sensitivity(I–II) − sensitivity(V–VI), with a **bootstrap CI on the
  difference** (resample by patient if IDs arrive, **else by image** — stated as a limitation).
  Wilson intervals for the raw proportions.
- **Thresholds/temperature never fit on the evaluated cells, never per-FST-group.** Fork A: frozen
  HAM-val point (don't call it "sens@80% spec" unless 80% was hit on HAM — it's a frozen-point
  report). Fork B: per-fold calibration slice from the training side.
- **Report denominators everywhere:** per group `n_pos`, `n_neg`, TP/FN/TN/FP. (All DDI cells clear
  the ~30-pos/30-neg "estimable" bar, but report them anyway.)
- **Naming:** "malignant vs non-malignant," documented; DDI ships the `malignant` flag so no
  mapping judgment is needed.

## Build needed

1. `bench/ddi_manifest.py` — read `ddi_metadata.csv`, emit a frozen manifest (image path, patient
   proxy [DDI has no explicit patient_id column — confirm whether one can be derived; if not, treat
   each image as its own unit and **state that lesion/patient clustering is approximate**], FST,
   malignant), + the patient-disjoint FST-stratified 5-fold assignment for fork B.
2. `bench/fairness_eval.py` — **fork A**: load frozen clean models, push DDI, apply HAM-val frozen
   operating point, emit the validated prediction table (+`fst` col) and the per-FST
   sensitivity/specificity table with clustered bootstrap CIs.
3. `bench/ddi_finetune.py` (or extend `train_eval.py`) — **fork B**: the 5-fold patient-disjoint
   fine-tune → pooled OOF prediction table → reuse `metrics.py` for sens@spec + gap CIs.
4. Cross-dataset **pHash dedup** DDI vs HAM (cheap hygiene; modalities differ so overlap unlikely).

**Prevalence/threshold (resolved):** do **not** reweight the threshold to natural clinical
prevalence — sensitivity at fixed specificity is prevalence-independent. Train-time class balancing
(focal loss) is fine; the calibration/threshold slice is used **unweighted**. **Avoid PPV/NPV
claims** (DDI is biopsy-enriched, so predictive values wouldn't transfer).

## Open questions — resolved (Codex review v3, 2026-06-02)

1. **Patient ID?** Genuinely absent from the public release (confirmed via the DDI-Code loader +
   external audit). → fork B is **image-disjoint exploratory** until AIMI supplies patient-group
   IDs (Lawson to request). Image-level leakage is small but stated.
2. **K=5 / small V–VI?** 5-fold OK **only with pooled-OOF metrics**; no fold-level V–VI. Sens@80%-spec
   stays primary but **AUC/partial-AUC become key secondary**; the gap is descriptive (±~18–20 pp),
   not powered.
3. **Prevalence?** No reweight (see note above).
4. **Fork A worth it?** Yes — secondary. A answers "what if a HAM-dermoscopy model is pushed onto
   DDI clinical photos?"; B answers the within-clinical question. Different questions, both honest.
5. **Dedup?** Keep (cheap pHash DDI-vs-HAM + within-DDI). Doesn't fix the missing patient IDs.

**Codex verdict:** *CONDITIONAL GO — start with fork A now (no patient IDs needed); request
anonymized DDI patient-group IDs; run fork B as patient-disjoint only if IDs arrive, otherwise label
it image-disjoint exploratory.* All fixes folded into this doc.

## Build order

1. **Fork A now** (unblocked): `bench/fairness_eval.py` — load the 3 saved clean models, push DDI,
   apply the **HAM-val frozen operating point**, emit the validated prediction table (+`fst`) and
   the per-FST sensitivity / observed-specificity table with **image-level** bootstrap CIs (no
   patient IDs available; stated). Reuses the RQ5 model-loading harness.
2. **pHash dedup** DDI-vs-HAM (hygiene).
3. **Fork B** once the design is greenlit: `bench/ddi_manifest.py` (FST-stratified 5-fold) +
   `bench/ddi_finetune.py` (one locked primary backbone × 3 seeds, freeze-most + strong aug) →
   pooled OOF table → `metrics.py` for sens@spec + AUC/pAUC + gap CIs. Patient-disjoint iff IDs land.
