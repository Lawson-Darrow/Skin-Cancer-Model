# Changelog

All notable changes to this project are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); this project uses
[SemVer](https://semver.org/) (pre-1.0: minor = breaking allowed).

## [Unreleased]

## [0.1.0] - 2026-06-05

Initial public release. A leakage-controlled benchmark for skin-lesion
classification on HAM10000 (dermoscopy) and DDI (diverse-skin-tone clinical
photos).

### Added
- Shared evaluation spine (`bench/metrics.py`): threshold-on-val, sensitivity and
  specificity, calibration (ECE / Brier / NLL), bootstrap 95% CIs, all derived
  from a frozen per-image prediction table.
- RQ1 (leakage): paired leakage-injection design on an identical test set; effect
  isolated where the naive grouped-vs-ungrouped comparison shows nothing.
- RQ2 (ensembling and calibration): single vs k-fold vs heterogeneous ensembles
  with temperature scaling and diversity analysis.
- RQ4 (skin-tone fairness): cross-modality stress test plus a within-DDI
  fine-tune, separating the apparent dark-skin gap from a domain-shift confound.
- RQ5 (shortcuts): occlusion and synthetic-artifact sensitivity.
- Per-RQ design and result writeups and a research proposal under `docs/`.

### Findings (with honest bounds)
- Lesion-level leakage inflates test AUC by about 1.3 to 1.7 points
  population-wide and about 6 to 7 points where leakage is possible.
- A heterogeneous ensemble is best-calibrated after temperature scaling; the AUC
  edge is inconclusive at 3 seeds.
- The cross-modality dark-skin collapse is substantially a domain-shift confound;
  within-modality fine-tuning flattens per-Fitzpatrick AUC, but the result is
  underpowered, not proof of parity.
- Synthetic artifacts did not reproduce the Winkler melanoma-inflation effect
  (an honest negative).

### Data
- DDI is gated and never redistributed; only aggregate metric summaries are
  tracked. HAM10000 frozen split manifests are included.
