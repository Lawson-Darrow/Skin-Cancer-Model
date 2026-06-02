# RQ5 — Shortcut-reliance diagnostics under leakage control

*Design spec for review (2026-06-02). Diagnostic only — no debiasing/retraining promised
(Codex + lit). Builds on the leakage-controlled clean models from RQ1/RQ2.*

## Objective and the open slice

Shortcut learning in dermoscopy is established: surgical ink inflates melanoma probability
(Winkler 2019); models classify above chance with the lesion removed (Bissoto 2019). So
"shortcuts exist" is NOT the contribution. The open slice: **quantify shortcut/artifact reliance
of OUR leakage-controlled models, on the same fixed test `T`, and tie it to errors** — i.e., is
the (leakage-corrected) model right for the right reasons?

## Hard constraint

**HAM10000 ships no lesion segmentation masks.** The classic Bissoto "remove the lesion" test
needs masks we don't have. So RQ5 must be **mask-free**, and ideally use the **already-trained**
clean models (no retraining) — which means test-time perturbation, not retrained ablations.

## Proposed diagnostics (mask-free, on existing clean models)

1. **Occlusion sensitivity (center vs periphery).** Dermoscopy lesions are roughly centered, so a
   center disk is a coarse lesion proxy and the periphery is skin/artifact. Evaluate the clean
   models on `T` under: full, **center-only** (periphery blurred/zeroed), **periphery-only** (center
   removed). If periphery-only AUC is well above chance, the model leans on non-lesion context.
2. **Synthetic artifact injection (Winkler-style).** Add a synthetic **ruler tick / ink blob / hair**
   to *benign* test images and measure the shift in predicted malignancy probability and the
   specificity drop. Quantifies spurious-feature reliance without needing real artifact labels.
3. **Error tie-in.** Compare occlusion-sensitivity / artifact-shift between correctly classified and
   misclassified test cases (does shortcut reliance concentrate in the errors?). Qualitative
   Grad-CAM panels on the worst cases as illustration, not evidence.

## Build needed

- **Save model weights.** `train_eval.py` currently writes only predictions. Add an optional
  `model.save()` and re-train the 3 clean backbones (1 seed is enough for a diagnostic) so RQ5 can
  push perturbed inputs through them.
- `bench/shortcut_eval.py` — apply the perturbations to `T`, run the saved models, compute the
  occlusion-AUC table + artifact-shift table + error tie-in, with bootstrap CIs and the same
  prediction-table discipline.

## Open questions for review (the methodology risks)

1. **OOD confound (the big one).** Test-time occlusion/artifact injection creates inputs the model
   never trained on, so any AUC drop could be distribution shift, not "the lesion mattered." Is
   test-time perturbation defensible for a *reliance* claim, or do we need a trained control (e.g.,
   train on center-masked images — but that's retraining + arguably a different RQ)? How to bound /
   acknowledge the OOD confound?
2. **Center-disk as a lesion proxy** without masks — acceptable approximation, or too crude to
   support a "uses non-lesion pixels" claim? Is there a defensible mask-free alternative (e.g., a
   cheap off-the-shelf lesion segmenter to get approximate masks)?
3. **Synthetic vs real artifacts.** Injected ruler/ink/hair are synthetic; HAM's real artifacts
   (dark corners, native rulers) differ. Is synthetic injection a fair proxy for the Winkler effect,
   or should we detect/stratify by real artifacts already present in HAM?
4. **Is RQ5 worth it vs RQ4?** Given the constraints, is shortcut-diagnostics still the more
   tractable next axis, or should we instead start the gated RQ4 (fairness) data access now and do a
   lighter RQ5?
