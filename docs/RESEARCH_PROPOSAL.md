# Skin-Lesion Classification — Research Scoping Document

**Status:** v0.4 (2026-06-01). Two literature/SOTA passes + two Codex reviews (design + closing).
Closing verdict: **GO for Phase 0** with the tightening below incorporated.
**Author:** Lawson Darrow · **Reviewers in the loop:** Claude (lead), Codex (design/skeptic)
**One-line:** A unified, **leakage-controlled benchmark** for skin-lesion classification that
reports the axes the field under-measures — **calibration** and **skin-tone fairness** — across
backbones and ensemble strategies. Compete on rigor and a defensible artifact, not on a SOTA
accuracy number a funded incumbent or a big-GPU lab will win.

---

## 1. What changed in v0.2 (and why)

The literature pass sharpened the novelty picture, and it killed two of our would-be
contributions as already-solved:

- **"Leakage exists" is closed.** HAM10000's 10,015 images derive from only **7,470 unique
  lesions** (~26% of lesion IDs have ≥2 images); the standard DermaMNIST/HAM splits leak 886
  images / 641 lesions train→test [Abhishek et al., *Nature Sci Data* 2025]. Cassidy et al.
  removed 14,310 ISIC duplicates including binary-identical copies that sit in **both** train
  and test [*Medical Image Analysis* 2022]. So we cannot claim to discover leakage.
- **"Diverse ensemble > k-fold averaging" (on accuracy) is closed.** The ISIC 2019 winner
  (Gessert et al.) showed an optimal diverse ensemble (72.5/74.2 CV mean-sensitivity) beats
  naive averaging (71.7/73.4); the SIIM-ISIC 2020 winner (Ha et al.) credits "very diverse
  models." That accuracy result is settled.

**What remains genuinely open** (the contribution):
1. The **cross-backbone inflation *magnitude*** on HAM10000 under random vs lesion-grouped
   splits is *not* established (a circulating DermaMNIST-C inflation figure was **refuted** in
   our verification — do not cite it).
2. **Calibration is rarely reported** for skin-lesion models, and **calibration + fairness
   *under leakage control*, across backbones and ensembles, is delivered by no single paper.**

**Both reviewers independently reached the same recommendation:** build one rigorous,
multi-axis benchmark. Codex: "build the evaluation spine before training more models." Lit
pass: "compose the individually-narrowing threads into one artifact." This v0.2 adopts that.

## 2. Thesis (revised)

> *Reported skin-lesion accuracy is inflated by data leakage and is reported almost entirely
> on accuracy/AUC; once you control leakage and also measure **calibration** and **skin-tone
> fairness** across a fixed set of backbones and ensemble strategies, the real standing of
> these models — and the trade-offs between them — looks materially different. We provide that
> unified benchmark.*

Novelty lives in the **combination + the under-measured axes**, not in a new SOTA number. This
is the right framing for a solo researcher on one RTX 4090: defensibility comes from not having
to win an accuracy race.

## 3. Current assets (verified) and what they buy us

| Asset | State | Reuse |
|---|---|---|
| `Skin-Cancer-Model` | Binary (benign/malignant) HAM10000 pipeline; EfficientNetB0/V2S, MobileNetV2; **lesion-grouped split already implemented** (`data_loader.py:141`) | Backbones + the leakage-control mechanism the field already endorses |
| `Skin-Lesion-Classifier-Explainability` | ResNet50; Grad-CAM/Saliency/LIME/SHAP; faithfulness/stability; multiclass recalls (mel 0.827 / nv 0.534) | RQ5 diagnostic scaffold (background, not yet rigorous) |

The lesion-grouped split is the key enabler: the leakage-control method is **known** (Gessert
et al. group by lesion in CV; Cassidy et al. dedup), so we *apply* it rather than invent it,
freeing the contribution to be the multi-axis comparison.

## 4. Evaluation spine — Phase 0 (do this BEFORE training more models)

Codex's highest-leverage point: every downstream number is untrustworthy until the eval
protocol is fixed. Phase 0 deliverables:

1. **Frozen split manifests + a saved prediction-table contract** — commit a lesion-grouped
   *and* a deliberately-naive image-level split as manifest files (one fixed seed plan; the naive
   split exists only to measure the inflation delta). Every run writes a prediction table with the
   enforced schema `image_id, lesion_id, dx, label, split, prob` + provenance
   `model, seed, fold, manifest, calibration_method, calibration_fit_split` (one table = one
   model/seed/fold unit; `bench/metrics.py::validate_table` fails fast on missing columns,
   out-of-range probs, mixed units, or duplicate image_ids). **All** metrics (accuracy, calibration,
   fairness, diversity) are computed *from these tables* so the eval is reproducible and every
   later RQ reuses one artifact. Brier uses raw probs; only NLL clips. Thresholds and any
   calibration are fit on **validation only**. This is the single most important thing to get
   right first — no further training until it exists.
2. **Fix the threshold-contamination bug** — `evaluate.py:155` currently picks the Youden-J
   operating threshold *on the test set*. Move threshold selection to **validation only**,
   freeze it for test/external.
3. **Real endpoints** — add a **melanoma-vs-rest** (and/or multiclass) endpoint; binary
   benign/malignant collapse hides melanoma sensitivity, the clinically load-bearing metric.
4. **Calibration metrics** — ECE (fixed *and* adaptive bins), Brier, NLL, reliability diagrams;
   temperature fit on validation only, on natural prevalence (not oversampled outputs).
5. **Aggregation + stats** — report image-level *and* lesion-level metrics; bootstrap 95% CIs;
   plan paired tests (paired bootstrap, McNemar for thresholded errors, DeLong/bootstrap AUC).
6. **First controlled result** — one backbone, naive vs lesion-grouped, to confirm the premise
   holds in *this* codebase before scaling.

## 5. Research questions (re-ranked + re-framed)

**RQ1 — Quantify cross-backbone leakage inflation on HAM10000.** *(open slice)*
Train ≥3 backbones under naive vs lesion-grouped splits, multi-seed, with CIs; report the
accuracy/AUC/sensitivity inflation delta. Frame as "we quantify what others assert," citing
that leakage *existence* is known. *Effort: low–medium (the grouped split exists).*

**RQ2 — Ensemble types compared under identical leakage-controlled manifests.** *(narrowed novelty)*
Compare single models, k-fold averaging of one architecture (the current deployed "ensemble"),
and a heterogeneous ensemble of the **existing three backbones** (no ConvNeXt/ViT yet — scope
creep). Report ensemble **diversity** (disagreement, Q-statistic, double-fault, error
correlation, per-class) and **calibration**, on frozen held-out predictions, no test-tuned
weights. **Novelty framing (corrected):** accuracy-superiority of diverse ensembles is closed,
and at least one 2026 paper reports a calibrated dermoscopy ensemble (ECE/reliability) — so we do
**not** claim "ensemble calibration is absent in derm." The open slice is **the controlled
comparison itself**: no prior work compares ensemble *types* (single vs fold-avg vs heterogeneous)
under *identical frozen leakage-controlled manifests* with calibration + diversity reported
together. *Effort: medium.*

**RQ3 — Calibration reporting, folded into Phase 0.** *(methods known; reporting gap open)*
Methods are established (temperature scaling, focal loss, deep ensembles, MC-dropout —
Carse et al. MICCAI 2022; Mukhoti et al. NeurIPS 2020). Contribution is *reporting it under
leakage control across the benchmark*, plus principled abstention (replace the hardcoded 0.08
uncertain-margin in `model_config.json`). Not a standalone RQ — an axis of the benchmark.

**RQ5 — Shortcut-reliance diagnostics under leakage control.** *(promoted: most defensible solo add-on)*
The second lit pass flips the priority: shortcut diagnostics is the **more tractable** add-on
than fairness for a solo researcher on one GPU — it needs **no demographic labels and no gated
data**, runs on the dermoscopy data already in the benchmark, and rests on established methods.
The phenomenon is documented: surgical ink raised mean melanoma probability 0.16→0.54 and nearly
halved specificity (84.1%→45.8%) [Winkler et al. 2019, *JAMA Dermatol*]; models score ~80% AUC
with the **lesion removed** ("only skin") vs 50% on a zero-filled control [Bissoto et al. 2019,
CVPRW]. So "shortcuts exist" is established — our contribution is **quantifying artifact reliance
*under leakage control*** (lesion-removal / artifact-ablation deltas across our backbones) and
tying it to minority-class errors. Explanation-guided *debiasing* (the corrective side) is
**genuinely open** — keep it as a stretch extension, not a promise (Codex's caution holds).
*Effort: low–medium, fully obtainable.*

**RQ4 — Skin-tone fairness.** *(highest impact, but gated — front-load data access now)*
The gap is **established**, including as sensitivity: per-Fitzpatrick AUC falls I-II→V-VI
(HAM10000-trained 0.72→0.57; DeepDerm 0.61→0.50; ModelDerm 0.64→0.55) and malignancy sensitivity
collapses on dark skin (DeepDerm 0.69→0.23, P=5.7e-6; ModelDerm 0.41→0.12) [Daneshjou et al. 2022,
*Sci Adv*, DDI]. So "show the gap exists" is **not** the contribution. Two things are still open
and are ours to take: (a) reporting it **under leakage control with standardized metrics**
(sensitivity-at-fixed-specificity + CIs, not raw accuracy by skin type — confounded with
dataset/camera/dx/label); and (b) the fairness-evaluation **methodology itself is unresolved** —
the Fitzpatrick scale is contested (coarse for dark skin, conflated with race), ITA estimators
disagree, and subgroup metric reporting isn't standardized. Operationally **gated**: see §6.
**Front-load the DDI data-use-agreement request now** (long lead); run the directional check on an
open set first. *Effort: medium–high (data + methodology).*

*Reconciliation (the two reviewers differed here, resolved by the data):* Codex front-loaded RQ4
data access and demoted RQ5; the verification pass shows RQ5 *diagnostics* is the more tractable
near-term add-on while RQ4 is gated. Resolution: **do RQ5 shortcut diagnostics near-term; submit
the DDI request now so RQ4 fairness is unblocked later; treat debiasing-retraining as the open
stretch both reviewers flagged.**

**The reframe that ties it together:** RQ1–RQ4 are **not separate papers** — they are the
**axes of one benchmark artifact**: leakage-controlled × {backbones, ensembles} × {accuracy,
calibration, fairness}. That artifact is the contribution.

## 6. Datasets (with verified access reality)

- **HAM10000** (Tschandl 2018) — open; primary; has `lesion_id` for grouping. **`lesion_id` ≠
  patient ID** — report it as duplicate/lesion control, do not overclaim patient independence.
- **ISIC 2019/2020** — open, but requires the documented duplicate cleanup (Cassidy) before use.
- **PAD-UFES-20** — **open (CC BY), 2,298 smartphone (non-dermoscopic) clinical images** → the
  domain-shift set and the directional fairness check to run *before* DDI access clears.
- **DDI** (Daneshjou 2022, *Sci Adv*) — **GATED**: 656 images (208 FST I-II / 241 III-IV / 207
  V-VI), biopsy-confirmed diverse skin tones, behind a Stanford AIMI data-use agreement. Gold for
  fairness; **submit the DUA request now** (long lead) so RQ4 is unblocked later.
- **Fitzpatrick17k** (Groh 2021) — **DEGRADED**: 16,577 images but URL link-rot, ~21% near-
  duplicates, and only ~69% clearly diagnostic / ~3.4% mislabeled with FST-discordant duplicate
  pairs (Abhishek 2025). **Do not** use as the primary fairness set; the label noise undermines
  FST stratification.

Cross-dataset **deduplication** (image IDs + perceptual hashes) is mandatory before any
multi-dataset claim (overlap risk across HAM/ISIC/DDI/PAD).

## 7. SOTA bars (for context, not targets)

- ISIC 2019 winner: **63.6% balanced accuracy on the held-out test** (with the OOD UNK class) /
  ~72.5% internal CV — and it **already used lesion-level CV grouping**, so leakage control is
  practiced at the top of the field.
- ISIC 2020 (cleaned, un-tuned): melanoma **AUC 0.80** (Cassidy).
- HAM10000 ~94% headline numbers circulate but are typically **leakage-uncontrolled** — exactly
  the inflation RQ1 measures. **Do not cite** the refuted multimodal-94% framing or the refuted
  DermaMNIST-C 0.731→0.847 figure.

## 8. Open items before this is advisor-ready

The two verification passes + the closing Codex pass resolved most residuals:
- ✅ **PAD-UFES-20** confirmed open (CC BY, 2,298 images) — it's the directional fairness/domain set.
- ✅ **"Ensemble calibration absent" — withdrawn.** A 2026 paper reports a calibrated dermoscopy
  ensemble, so RQ2's novelty is reframed to the *controlled multi-axis comparison under identical
  manifests* (§5), not an absence claim.

One residual, non-blocking:
1. **Spot-check explanation-guided debiasing reproducibility** (Bevan 2022 + attention-masking) —
   needed only if we pursue the RQ5 *corrective* stretch; the diagnostic side is solid as-is.

## 9. Phased roadmap (one RTX 4090)

- **Phase 0 — Evaluation spine (days):** §4. Fix `export.py` (broken import) + the threshold
  bug; add calibration + melanoma endpoint + CIs + manifests. One backbone naive-vs-grouped.
- **Phase 1 — RQ1 leakage-inflation benchmark (~1 wk):** 3 backbones × naive/grouped × 3 seeds
  (~18 runs). First standalone result + blog post.
- **Phase 2 — RQ2 ensembling + calibration (1–2 wk):** existing 3 backbones; diversity +
  calibration metrics; honest single vs fold-avg vs heterogeneous comparison.
- **Phase 3 — RQ5 shortcut diagnostics (~1 wk):** artifact-ablation + lesion-removal deltas
  across backbones under leakage control; tie to minority-class errors. Tractable, label-free.
  *(Submit the DDI data-use-agreement request at the START of this phase so RQ4 is unblocked.)*
- **Phase 4 — RQ4 fairness (1–2 wk, gated):** directional check on the confirmed open set, then
  DDI once the DUA clears; stratified sensitivity-at-specificity with CIs.
- **Stretch — explanation-guided debiasing:** only if Phase 3 shows strong shortcut reliance.

## 10. Committee-expected rigor (now explicit)

Primary endpoint per RQ · frozen split manifests + seed plan · validation-only
threshold/calibration · melanoma endpoint · cross-dataset dedup/contamination audit ·
fairness as sensitivity@specificity with CIs + power/sample-size note · statistical tests
(paired bootstrap, McNemar, DeLong) · ablations (metadata, oversampling, focal loss,
mixup/cutmix) · model cards + data cards + reproducibility checklist · a defined clinical
operating point (screening aid, fixed sensitivity target, abstention definition,
**non-diagnostic**).

## 11. References (verified in the lit pass unless marked)

*Leakage / SOTA:* Tschandl et al. 2018 (HAM10000, *Sci Data*) · Cassidy et al. 2022 (ISIC
duplicates, *Med Image Anal*) · Abhishek et al. 2025 (DermaMNIST/Fitzpatrick17k audit, *Nature
Sci Data*) · Gessert et al. 2019/2020 (ISIC 2019 winner) · Ha et al. 2020 (SIIM-ISIC 2020 winner).
*Calibration:* Carse et al. 2022 (UNSURE@MICCAI) · Mukhoti et al. 2020 (focal-loss, NeurIPS).
*Fairness (verified pass 2):* Daneshjou et al. 2022 (DDI, *Sci Adv*) · Groh et al. 2021
(Fitzpatrick17k, CVPRW) · Tjiu & Lu 2025 (skin-tone meta-analysis) · Shah et al. 2025 (move-away-
from-FST) · Kalb et al. 2023 (ITA-estimator disagreement, MICCAI FAIMI).
*Shortcut (verified pass 2):* Winkler et al. 2019 (surgical-marker bias, *JAMA Dermatol*) ·
Bissoto et al. 2019 (lesion-removed classification, CVPRW).
*Still to spot-check:* Bevan & Atapour-Abarghouei 2022 (skin-tone debiasing) — for the RQ5
corrective stretch only.
