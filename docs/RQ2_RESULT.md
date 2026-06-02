# RQ2 — Ensemble types under identical leakage-controlled manifests

*Result draft (2026-06-02). Second axis of the benchmark. Design + result reviewed by Codex
(conditional-GO; the eval fixes it required — widened temperature grid, alignment assertions,
Brier/NLL reporting — are applied here).*

## Summary

The deployed SkinCheck model "ensembles" two cross-validation folds of one architecture. Is that
worth anything, and does a genuinely diverse ensemble do better — on **calibration and diversity**,
not just accuracy (where diverse ensembles are already known to win)? On the same clean
leakage-controlled test, comparing a single EfficientNetB0, a 3-fold homogeneous average of
EfficientNetB0, and a 3-architecture heterogeneous ensemble, all with thresholds and temperature
fit on a shared validation set: **the heterogeneous ensemble has ~3× the member diversity of the
fold-average and is the best-calibrated unit after temperature scaling (best Brier and NLL), with
the highest AUC — but the AUC edge is inconclusive at three seeds.** The homogeneous fold-average
barely diversifies and gives essentially no AUC gain. A clean methodological point falls out:
**raw ensemble calibration is misleading; you must temperature-scale before comparing.**

## Background / the open slice

Diverse-architecture ensembles beating single models on accuracy is established (ISIC 2019/2020
winners), and calibrated dermoscopy ensembles exist. So the contribution is not accuracy or
"calibration is possible." It is the **controlled, multi-axis comparison of ensemble *types* under
identical frozen leakage-controlled manifests**, reporting diversity and calibration on the same
fixed test set with the same calibration protocol.

## Methods

- **Units (per seed), all on the same clean test `T` (897 images):** (1) single EfficientNetB0,
  (2) 3-fold homogeneous average of EfficientNetB0 (leave-one-fold-out CV over the clean-train
  pool — the deployed "pseudo-ensemble"), (3) heterogeneous average of EfficientNetB0 +
  EfficientNetV2S + MobileNetV2. Member count matched at 3.
- **Shared calibration set `C`:** every unit selects its operating threshold *and* fits a scalar
  temperature on the same held-out validation set `C` (1,040 images, log-spaced grid), then is
  evaluated on `T`. No test tuning.
- **Calibration:** ECE, Brier, NLL — reported **raw and temperature-scaled** (temp-scaled is the
  primary comparison).
- **Diversity** (between members, on `T`, within seed): probability-space *primary* — per-image
  variance across member probabilities, pairwise probability correlation; hard-prediction
  *secondary* — disagreement / Q-statistic / double-fault, each member thresholded on `C`.
- **Statistics:** mean ± std over 3 training seeds; paired bootstrap 95% CI (shared `T` rows) on
  the AUC delta vs single, conditional on the fixed test/manifest/seed set.

## Results

| Unit | AUC | balAcc | ECE (ts) | Brier (ts) | NLL (ts) | temp | prob-var / member-corr |
|---|---:|---:|---:|---:|---:|---:|---:|
| single | 0.931 ± 0.004 | 0.830 | 0.031 | 0.075 | 0.231 | 0.65 | — |
| 3-fold homogeneous | 0.932 ± 0.002 | 0.835 | 0.022 | 0.073 | 0.231 | 0.63 | 0.0024 / 0.93 |
| 3-arch heterogeneous | **0.937 ± 0.001** | **0.846** | 0.022 | **0.071** | **0.223** | 0.46 | **0.0076 / 0.84** |

Paired AUC delta vs single: 3-fold `[-0.003, 0.005]`, heterogeneous `[-0.001, 0.014]` — **both
include zero** (inconclusive at three seeds).

1. **Diversity.** The heterogeneous ensemble's members disagree far more — ~3× the per-image
   probability variance (0.0076 vs 0.0024) and lower pairwise correlation (0.84 vs 0.93). Averaging
   three CV folds of one architecture barely diversifies; descriptively, the fold-average is a weak
   pseudo-ensemble, which is what the deployed model relies on.
2. **Accuracy.** Heterogeneous trends highest (AUC 0.937, balanced accuracy 0.846), but the AUC
   delta over single is inconclusive at three seeds; the fold-average gives essentially no gain.
3. **Calibration — raw is misleading.** On raw probabilities the heterogeneous ensemble looks
   *worst* (ECE 0.090 vs 0.058 single). But all units are under-confident (learned temperatures
   0.46–0.65 < 1), the heterogeneous most so because averaging diverse probabilities shrinks
   confidence. After temperature scaling on `C`, the heterogeneous ensemble is **best on Brier
   (0.071) and NLL (0.223)** and tied-best on ECE; both ensembles beat the single. The ranking
   flips entirely between raw and calibrated — so calibration must be done before any comparison.

## Discussion and limitations

- **The AUC story is honest, not a win.** Three seeds; the AUC CI includes zero. We report a
  *trend*, not a significant improvement. Diversity is *higher* for the heterogeneous ensemble; we
  do not claim diversity *caused* the calibration/accuracy differences.
- **Compute is not matched.** Ensembles use more total training than a single model ("off-the-shelf
  recipe," not equal-compute). Member count is matched at 3 for fairness.
- **Correlated members.** The 3-fold members share an architecture and overlapping training data,
  so their lower diversity is partly by construction — a design property, reported as such.
- **Scope.** EfficientNetB0 family + MobileNetV2, K=3, HAM10000, binary endpoint, conditional CIs.
  The deployed 2-fold averaging is a strict subset of the (already weak) homogeneous case.

## Conclusion

Under an identical leakage-controlled protocol, a 3-architecture ensemble is meaningfully more
diverse and, once properly temperature-scaled, the best-calibrated unit (Brier/NLL) with the
highest accuracy — but the accuracy edge is not statistically conclusive at this scale, and a
homogeneous CV-fold average (what the deployed model uses) adds little. The transferable finding is
methodological: ensemble calibration cannot be read off raw probabilities; the raw-vs-calibrated
ranking inverts, so temperature scaling on a held-out set is a prerequisite for any honest ensemble
comparison.

## Reproduce

```bash
python bench/make_cv_folds.py --k 3
# WSL2 TF-GPU:
python bench/run_cv.py --k 3 --model efficientnetb0 --seeds 0 1 2
python bench/ensemble_eval.py --k 3 --seeds 0 1 2   # uses RQ1 clean runs for single/heterogeneous
```
