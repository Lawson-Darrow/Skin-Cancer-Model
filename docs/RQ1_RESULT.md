# RQ1 — How much does lesion-level leakage actually inflate skin-lesion AUC?

*Result draft (2026-06-01). First axis of the leakage-controlled HAM10000 benchmark.
Methodology reviewed by a second model (Codex) across four passes; see RESEARCH_PROPOSAL.md.*

## Summary

HAM10000's 10,015 dermoscopy images come from only 7,470 unique lesions, so a naive
image-level train/test split scatters multiple images of the *same* lesion across train and
test. Everyone knows this is bad; few quantify it, and the one widely-circulated inflation
figure turned out to be unreproducible. Using a controlled **leakage-injection** design with a
**paired** comparison on an identical test set, I measure the effect directly across three
backbones. **Lesion-level leakage significantly inflates test AUC — by ~1.3–1.7 points
population-wide and ~6–7 points on the test cases where leakage is actually possible (a ~5×
amplification), with every 95% CI excluding zero and the pattern consistent across
EfficientNetB0, EfficientNetV2S, and MobileNetV2.** The first comparison I tried — naive-split
vs grouped-split test metrics — showed *nothing* (within noise); it was both confounded (different
test populations) and diluted. The real effect only appears once the comparison is done correctly.

## Background

Two images of one lesion are near-duplicates. If one lands in train and the other in test, the
model is partly graded on data it has effectively seen, inflating reported performance. The
existence of this leakage in HAM10000/ISIC is documented (Tschandl et al. 2018; Cassidy et al.
2022; Abhishek et al. 2025), but its *magnitude* is not pinned down, and uncontrolled image-level
splits still appear in recent papers reporting ~94% accuracy. The goal here is to measure the
inflation cleanly rather than assert it.

## Methods

**Task.** Binary malignant (mel/bcc/akiec) vs benign on HAM10000, lesion metadata aside (images only).

**The design (paired leakage injection).** A single clean test set `T` is frozen: one image per
held-out test lesion (897 images), whose lesions appear nowhere in the dev pool. For each backbone
and seed, two models are trained that differ in exactly one controlled way:

- **clean** — train/val are lesion-grouped over the dev pool; no `T`-lesion image is in train.
- **leaky** — sibling images of `T`'s lesions (284 images, from 216 of the 897 test lesions) are
  injected into train, and an equal number of same-label dev images are *removed*, so train size
  and per-label class balance are **identical** to clean. The only change is the presence of
  test-lesion siblings.

Both models are evaluated on the **identical** `T`, with the operating threshold selected on each
model's own validation split (never on test). Because the comparison is paired on the same test
images, the delta isolates leakage. Test images whose lesion contributed a sibling are tagged
**leakable** (216 of 897) — leakage can only act there, so that subset carries the concentrated
signal.

**Backbones / seeds / statistics.** EfficientNetB0, EfficientNetV2S, MobileNetV2 (ImageNet-pretrained,
two-stage fine-tune, focal loss), 3 training seeds each (the split is frozen; only the training seed
varies). The headline is AUC (threshold-free). The paired AUC delta carries a bootstrap 95% CI that
resamples the *same* test rows across seeds — it is conditional on this fixed test set / manifest /
seed set, not a random-effects interval.

## Results

Paired ΔAUC (leaky − clean) on the identical test, 3 seeds per backbone:

| Backbone | Full `T` (897) ΔAUC [95% CI] | Leakable (216) ΔAUC [95% CI] |
|---|---:|---:|
| EfficientNetB0 | +0.013 [0.006, 0.020] | +0.066 [0.040, 0.094] |
| EfficientNetV2S | +0.017 [0.006, 0.028] | +0.070 [0.037, 0.105] |
| MobileNetV2 | +0.013 [0.004, 0.022] | +0.063 [0.033, 0.096] |

Absolute AUCs (mean over seeds) on the leakable subset show the inflation plainly, e.g.
EfficientNetB0 0.810 → 0.876, EfficientNetV2S 0.807 → 0.877, MobileNetV2 0.793 → 0.856.

**Every CI excludes zero**, across all three architectures. The leakable-subset effect is ~5× the
full-`T` effect, exactly as expected since only 24% of `T` is leakable. At the operating threshold
the leaky model gains sensitivity (≈+0.10 full, +0.14 leakable) while losing specificity (≈−0.03 /
−0.07), so accuracy is roughly flat and balanced accuracy rises ~+0.037 — the threshold-free AUC is
the clean read.

**The confound we caught.** The first comparison — metrics on the naive (leaky) test split vs the
grouped (clean) test split — was *within noise*. It is invalid: the two test sets share only 91
images, so it mixes leakage with test-population difficulty. Replacing it with the paired
common-test injection design is what surfaced the real, significant effect.

## Discussion and limitations

- **Precise claim.** The controlled contrast is "same train size and class balance, with same-label
  dev images *substituted* by test-lesion siblings" — not "siblings added to otherwise-identical
  training data." The leakable-subset amplification is what makes leakage, rather than the random
  dev substitution, the operative explanation.
- **Magnitude is modest population-wide.** ~1.3–1.7 AUC points overall — consistent with the fact
  that the dramatic single inflation figure in the literature did not reproduce. The effect is real
  but concentrated; honest framing matters.
- **Scope.** One dataset (HAM10000), binary endpoint, 3 seeds, conditional CIs. `lesion_id` ≠
  patient ID, so this is duplicate/lesion-level leakage, not a claim about patient independence.

## Conclusion

Lesion-level leakage inflates HAM10000 skin-lesion AUC by a small-but-significant amount
population-wide and a substantial amount on the cases where it can act, consistently across three
backbones. The headline is methodological: the naive way to "show leakage" shows nothing, and only
a paired, common-test, injection design measures it honestly. That design + the validated
evaluation spine are the foundation the rest of the benchmark (ensembling, calibration, fairness)
builds on.

## Reproduce

```bash
python bench/make_manifests.py                 # diagnostic grouped vs naive splits
python bench/make_injection_manifests.py       # paired clean/leaky on a common test T
# WSL2 TF-GPU:
python bench/run_matrix.py --models efficientnetb0 efficientnetv2s mobilenetv2 --seeds 0 1 2
python bench/compare_runs.py --model <backbone> --seeds 0 1 2
```
