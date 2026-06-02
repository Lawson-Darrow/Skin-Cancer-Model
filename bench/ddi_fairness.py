"""RQ4 fork B — fairness metrics from the pooled out-of-fold DDI predictions.

Per docs/RQ4_DESIGN.md (v3). Reads bench/ddi_finetune.py's pooled OOF tables (one per seed) and
reports the WITHIN-CLINICAL skin-tone fairness picture: per-FST sensitivity at a fixed global
specificity, AUC + partial-AUC, and the light-vs-dark (I-II minus V-VI) sensitivity gap, aggregated
across seeds as mean +/- std.

Operating-point honesty:
  * The global threshold is set so that POOLED specificity = 80% on each seed's OOF table. Those OOF
    probabilities are out-of-sample (every image was scored by a fold-model that did not train on
    it), so this is selecting a global operating point on held-out predictions -- NOT fitting on the
    train images. The threshold is GLOBAL (not tuned per FST group), which is the standard
    equalized-specificity fairness analysis: fix specificity, then compare per-group sensitivity.
  * sens@spec is invariant to monotonic recalibration, so no temperature step is needed here.
  * AUC / partial-AUC (spec>=0.8) are threshold-free and are KEY secondary metrics because V-VI's
    48 positives make sens@thr coarse (one TP ~ 2 pp). The gap is DESCRIPTIVE, not powered.

    python bench/ddi_fairness.py --model efficientnetv2s --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.fairness_eval import (FST_NAMES, TARGET_SPEC, auc_pair, boot_gap,  # noqa: E402
                                 boot_sens, sens_spec, threshold_at_specificity)


def _ms(vals: list[float]) -> dict:
    a = np.array([v for v in vals if v is not None], dtype=float)
    if len(a) == 0:
        return {"mean": None, "std": None}
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="efficientnetv2s")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/rq4_fairness_forkB.json")
    args = ap.parse_args()

    per_seed = []
    for s in args.seeds:
        path = Path("runs") / f"ddi_ft_{args.model}_s{s}" / "oof_predictions.csv"
        if not path.exists():
            print(f"seed {s}: MISSING {path}; skipping")
            continue
        df = pd.read_csv(path)
        y = df["label"].to_numpy().astype(int)
        p = df["prob"].to_numpy().astype(float)
        fst = df["fst"].to_numpy().astype(int)
        thr = threshold_at_specificity(y, p, TARGET_SPEC)  # global 80%-spec point on this seed's OOF

        rec = {"seed": int(s), "threshold": round(thr, 4), "groups": {}}
        for g in (12, 34, 56):
            m = fst == g
            ss = sens_spec(y[m], p[m], thr)
            ss.update(auc_pair(y[m], p[m]))
            ss["sensitivity_ci95"] = boot_sens(y[m], p[m], thr)
            rec["groups"][FST_NAMES[g]] = ss
        pooled = sens_spec(y, p, thr); pooled.update(auc_pair(y, p))
        rec["pooled"] = pooled
        a, d = fst == 12, fst == 56
        rec["sens_gap_I-II_minus_V-VI"] = round(rec["groups"]["I-II"]["sensitivity"]
                                                - rec["groups"]["V-VI"]["sensitivity"], 4)
        rec["sens_gap_ci95"] = boot_gap(y[a], p[a], y[d], p[d], thr)
        per_seed.append(rec)

    if not per_seed:
        raise SystemExit("no OOF tables found; run bench/ddi_finetune.py first")

    # Aggregate across seeds (mean +/- std of the per-seed metrics).
    agg = {"groups": {}}
    for g in (12, 34, 56):
        name = FST_NAMES[g]
        agg["groups"][name] = {
            "sensitivity": _ms([r["groups"][name]["sensitivity"] for r in per_seed]),
            "specificity": _ms([r["groups"][name]["specificity"] for r in per_seed]),
            "auc": _ms([r["groups"][name]["auc"] for r in per_seed]),
            "pauc_spec80": _ms([r["groups"][name]["pauc_spec80"] for r in per_seed]),
            "n_pos": per_seed[0]["groups"][name]["n_pos"], "n_neg": per_seed[0]["groups"][name]["n_neg"],
        }
    agg["sens_gap_I-II_minus_V-VI"] = _ms([r["sens_gap_I-II_minus_V-VI"] for r in per_seed])
    agg["pooled_auc"] = _ms([r["pooled"]["auc"] for r in per_seed])

    report = {"framing": "WITHIN-CLINICAL fairness (modality held constant via DDI fine-tune); "
                         "image-disjoint exploratory (DDI has no patient IDs)",
              "model": args.model, "seeds": args.seeds, "target_spec": TARGET_SPEC,
              "n_total": int(len(pd.read_csv(Path('runs') / f'ddi_ft_{args.model}_s{args.seeds[0]}' / 'oof_predictions.csv'))),
              "per_seed": per_seed, "aggregate": agg}
    Path(args.out).write_text(json.dumps(report, indent=2))

    print(f"\n=== RQ4 fork B: within-clinical DDI fairness ({args.model}, seeds {args.seeds}) ===")
    print("image-disjoint exploratory; gap is DESCRIPTIVE (V-VI n_pos=48, ~+-18-20pp CI expected).")
    print(f"{'FST':8s} {'n_pos':>5s} {'n_neg':>5s} {'sens(mean+-std)':>18s} {'spec':>12s} {'AUC':>12s} {'pAUC@80':>12s}")
    for g in (12, 34, 56):
        gr = agg["groups"][FST_NAMES[g]]
        sn, sp, au, pa = gr["sensitivity"], gr["specificity"], gr["auc"], gr["pauc_spec80"]
        print(f"{FST_NAMES[g]:8s} {gr['n_pos']:5d} {gr['n_neg']:5d} "
              f"{sn['mean']:.3f}+-{sn['std']:.3f}     {sp['mean']:.3f}+-{sp['std']:.3f} "
              f"{au['mean']:.3f}+-{au['std']:.3f} {pa['mean']:.3f}+-{pa['std']:.3f}")
    gap = agg["sens_gap_I-II_minus_V-VI"]
    print(f"\nlight-vs-dark sensitivity gap (I-II - V-VI): {gap['mean']:+.3f} +- {gap['std']:.3f} (across seeds)")
    print(f"pooled AUC: {agg['pooled_auc']['mean']:.3f} +- {agg['pooled_auc']['std']:.3f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
