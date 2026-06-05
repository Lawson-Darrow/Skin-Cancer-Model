# Contributing

This is a research benchmark. Issues, ideas, and PRs are welcome, especially
around new axes, additional backbones, and the shared evaluation spine.

## Dev setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

GPU training was run under a WSL2 TensorFlow-GPU environment (RTX 4090). Typical
flow per axis: build a frozen manifest, run `bench/train_eval.py` to emit a
prediction table, run the axis eval script, then a small `runs/rq*.json` summary.

## Bar for changes

- **Never commit DDI data.** DDI images, derived manifests, and per-image outputs
  are gitignored under the dataset's Research Use Agreement. Only aggregate
  `runs/rq*.json` summaries are tracked. See [SECURITY.md](SECURITY.md).
- **Leakage control by design.** Splits are lesion-grouped; effects are measured
  with paired comparisons on an identical frozen test set, not by comparing
  different test populations.
- **No test tuning.** Operating thresholds and temperature scaling are fit on a
  held-out validation set and frozen before touching test.
- **The prediction table is the contract.** Every model writes one row per image;
  all metrics derive from that table via `bench/metrics.py`. Keep new metrics on
  that spine.
- **Report uncertainty.** Bootstrap 95% CIs on every headline; call effects
  "inconclusive" or "underpowered" when the CIs say so.
- Keep the medical framing: this studies evaluation methodology, it is not a
  diagnostic device.

## Scope

See [`docs/`](docs/) for the per-RQ design and result writeups and the research
proposal. New backbones and axes are welcome; each new axis should pass a
second-model methodology review before and after, in keeping with the project's
adversarial-review practice.
