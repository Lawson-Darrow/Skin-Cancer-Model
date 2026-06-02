# RQ2 — Ensemble types compared under identical leakage-controlled manifests

*Design spec for review (2026-06-01). Builds on the Phase-0 spine + RQ1 clean runs.*

## Objective and the open slice

Diverse-architecture ensembles beating single models on **accuracy** is already established
(ISIC 2019/2020 winners), and at least one 2026 paper reports a calibrated dermoscopy ensemble.
So RQ2 does **not** claim novelty on accuracy or "calibration exists." The open slice is the
**controlled, multi-axis comparison of ensemble *types* under identical frozen leakage-controlled
manifolds**, reporting **diversity and calibration**, not just accuracy:

> Holding the data and test set fixed, how do a single model, a k-fold average of one
> architecture (the "pseudo-ensemble" the deployed app uses: fold7+fold9), and a heterogeneous
> ensemble of different architectures compare on accuracy, **calibration**, and member
> **diversity** — and does diversity explain any calibration/accuracy gain?

## What is compared (all on the common clean test T, 897 images)

1. **Single** — each backbone alone (EfficientNetB0 / V2S / MobileNetV2).
2. **k-fold average (homogeneous)** — K lesion-grouped CV folds of *one* architecture
   (EfficientNetB0), test probabilities averaged. This is the deployed pseudo-ensemble.
3. **Heterogeneous** — average the three single backbones' probabilities. Diverse architectures.

## What we already have vs what's new

- **Reused (free):** RQ1's `*_clean_s{0,1,2}` runs already trained the three backbones on the
  clean lesion-grouped manifold with test = T. Those predictions ARE the **single** baselines and
  the **heterogeneous** ensemble members. No retraining.
- **New training:** only the **k-fold homogeneous** ensemble — K (=5) lesion-grouped CV folds of
  EfficientNetB0 over the dev pool, each evaluated on the same T. ~5 runs × seeds.

## Metrics (from prediction tables; reuse bench/metrics.py)

- **Performance:** AUC, balanced accuracy, sensitivity/specificity at the val-selected threshold.
- **Calibration:** ECE (fixed + adaptive), Brier, NLL — per ensemble type. *The headline RQ2 axis.*
- **Diversity** (between ensemble members, on T): pairwise **disagreement**, **Q-statistic**,
  **double-fault rate**, **error correlation**, per-class disagreement. Computed on frozen
  held-out predictions only.
- Paired bootstrap CIs (shared test rows) on the key deltas; aggregate over seeds (CIs conditional
  on the fixed test/manifest/seed set, as in RQ1).

## Protocol

- Common clean test **T** = the RQ1 `inject_clean` test (897 images); thresholds/calibration fit on
  validation only; no test-tuned ensemble weights (simple mean of probabilities).
- For the heterogeneous ensemble, members are the three backbones at the **same seed**; aggregate
  across 3 seeds.
- For the k-fold ensemble, the K fold-models are same-arch, different-data; the ensemble is their
  mean probability on T.

## Build needed

1. `bench/make_cv_folds.py` — K lesion-grouped CV-fold manifests over the dev pool (test = T fixed).
2. Train the K folds (reuse `train_eval.py`; new manifests) — the only new GPU.
3. `bench/ensemble_eval.py` — assemble single / k-fold-avg / heterogeneous prediction tables,
   compute performance + calibration + diversity, paired CIs, and the comparison table.

## Revisions (post-Codex review) — required before any GPU

- **Common calibration/threshold set `C` (must-fix).** Reserve the RQ1 clean **val** (1,040 images)
  as a fixed `C` used by *every* unit. k-fold members partition only the clean-**train** pool
  (7,794) into K lesion-grouped folds and each member predicts **`C` + `T`** (so the manifest's
  val=`C`, test=`T`, train=the fold). Ensemble threshold *and* temperature are then fit on the
  ensemble's mean prob over `C`, evaluated on `T`. `C` is never in any member's train.
- **Member-count fairness.** Primary comparison is matched-member: **single**, **3-fold homogeneous
  (EfficientNetB0)**, **3-arch heterogeneous**. Secondary: K=5 and the deployed 2-fold. State the
  capacity/compute confound explicitly ("off-the-shelf recipe," not equal-compute).
- **Calibration variants.** Report (a) raw mean-probability and (b) **post-ensemble temperature
  scaling fit on `C`** for every unit; "members calibrated then averaged" is an optional secondary.
- **Diversity.** Primary = probability-space: per-image variance across members, mean pairwise
  |Δprob|, pairwise prob/logit correlation. Secondary = hard-pred disagreement / Q-statistic /
  double-fault / error-correlation, each member thresholded at its own `C`-selected threshold;
  NaN-guard zero denominators; align by `image_id`; diversity computed **within seed**.
- **Integrity checks** in the fold builder: no `T` lesion in any train; no `C` image in any fold
  train; folds partition clean-train exactly; report per-fold sizes/balance.
- **Aggregation hygiene.** Build one pseudo-run prediction table per ensemble (mean prob, same
  schema) before passing to `bench/metrics.py::validate_table`; never mix members in one table.

Note (correlated members): k-fold members share architecture and overlapping folds, so their
diversity is lower by construction than the heterogeneous ensemble. This is a design property to
report, not a flaw; do not claim diversity *causes* any gain.

## Honest caveats / questions for review

- Is averaging probabilities the right aggregation, or should we also report a logit-mean /
  calibrated-then-averaged variant?
- For a fair single-vs-ensemble comparison, ensembles see effectively more model capacity / data;
  is the right control "same total training compute," or is "off-the-shelf recipe" fine to state?
- Diversity metrics are defined on hard predictions (disagreement/Q/double-fault) — should we also
  report a probability-space diversity (e.g., prediction variance) given calibration is the focus?
- k-fold ensemble members are correlated (overlapping training folds); does that bias the diversity
  comparison vs the heterogeneous ensemble, and how to state it?
