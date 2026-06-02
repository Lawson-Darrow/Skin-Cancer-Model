"""Phase 0 / RQ1: paired clean-vs-leaky comparison on the identical test T.

For each seed, both the clean and leaky models predict the SAME test images, so the
difference is the leakage effect (siblings of test lesions injected into leaky's train).
Reports, on the full test T and on the leakable subset (test images whose lesion had a
sibling injected), per-seed and seed-aggregated mean +/- std for clean, leaky, and the
paired delta. Also a PAIRED bootstrap 95% CI on the AUC delta: resample the same test
image_ids for both models, recompute (leaky_AUC - clean_AUC) averaged over seeds.

Threshold is selected on each model's own validation split (never test).

Usage:
    python bench/compare_runs.py --model efficientnetb0 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench.metrics as M  # noqa: E402


def _load(model: str, cond: str, seed: int, runs: Path) -> pd.DataFrame:
    return pd.read_csv(runs / f"{model}_{cond}_s{seed}" / "predictions.csv")


def _cond_metrics(preds: pd.DataFrame, test_ids: set) -> dict:
    thr = M.select_threshold_from_val(preds[preds["split"] == "val"])
    t = preds[(preds["split"] == "test") & preds["image_id"].isin(test_ids)]
    m = M.threshold_metrics(t, thr)
    m.update(M.calibration_metrics(t))
    return {"auc": m["roc_auc"], "acc": m["accuracy"], "sens": m["sensitivity"],
            "spec": m["specificity"], "balacc": m["balanced_accuracy"], "ece": m["ece_fixed"]}


def _agg(vals: list[float]) -> dict:
    a = np.array([v for v in vals if v is not None], dtype=float)
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="efficientnetb0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--leaky-manifest", default="manifests/inject_leaky_seed42.csv")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/rq1_efficientnetb0.json")
    args = ap.parse_args()
    runs = Path(args.runs)

    man = pd.read_csv(args.leaky_manifest)
    test_man = man[man["split"] == "test"]
    full_ids = set(test_man["image_id"])
    leakable_ids = set(test_man[test_man["leakable"] == 1]["image_id"])

    subsets = {"full": full_ids, "leakable": leakable_ids}
    per_seed = {sub: {"clean": [], "leaky": []} for sub in subsets}
    paired = {sub: [] for sub in subsets}  # (label, prob_clean, prob_leaky) per seed

    for seed in args.seeds:
        clean, leaky = _load(args.model, "clean", seed, runs), _load(args.model, "leaky", seed, runs)
        for sub, ids in subsets.items():
            per_seed[sub]["clean"].append(_cond_metrics(clean, ids))
            per_seed[sub]["leaky"].append(_cond_metrics(leaky, ids))
            ct = clean[(clean["split"] == "test") & clean["image_id"].isin(ids)][["image_id", "label", "prob"]]
            lt = leaky[(leaky["split"] == "test") & leaky["image_id"].isin(ids)][["image_id", "prob"]]
            merged = ct.merge(lt, on="image_id", suffixes=("_clean", "_leaky"))
            assert len(merged) == len(ct) > 0, f"{sub} seed{seed}: merge dropped rows ({len(merged)} vs {len(ct)})"
            paired[sub].append(merged)

    def paired_auc_delta_ci(frames: list[pd.DataFrame], n: int = 5000, seed: int = 0):
        # The test set T is shared across seeds, so resample the SAME test-row indices for
        # every seed (and paired clean/leaky within each row). CI is conditional on this
        # fixed test set / manifest / seed set, not a random-effects estimate over seeds.
        rng = np.random.default_rng(seed)
        frames = [f.sort_values("image_id").reset_index(drop=True) for f in frames]
        nrow = len(frames[0])
        if any(len(f) != nrow for f in frames):
            return None
        deltas = []
        for _ in range(n):
            idx = rng.integers(0, nrow, nrow)
            per = []
            for df in frames:
                s = df.iloc[idx]
                if s["label"].nunique() < 2:
                    break
                per.append(roc_auc_score(s["label"], s["prob_leaky"]) - roc_auc_score(s["label"], s["prob_clean"]))
            if len(per) == len(frames):
                deltas.append(float(np.mean(per)))
        if not deltas:
            return None
        return [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)]

    report = {"model": args.model, "seeds": args.seeds,
              "n_test_full": len(full_ids), "n_test_leakable": len(leakable_ids),
              "ci_note": "paired AUC-delta CI is conditional on the fixed test set / manifest / 3 seeds "
                         "(shared test-row bootstrap); not a random-effects CI over seeds.",
              "subsets": {}}
    print(f"\n=== RQ1 leakage-injection: {args.model} (seeds {args.seeds}) ===")
    print(f"test T = {len(full_ids)} images; leakable subset = {len(leakable_ids)}\n")
    for sub in subsets:
        out = {}
        for metric in ("auc", "acc", "sens", "spec", "balacc", "ece"):
            c = _agg([d[metric] for d in per_seed[sub]["clean"]])
            l = _agg([d[metric] for d in per_seed[sub]["leaky"]])
            delta = _agg([dl[metric] - dc[metric] for dc, dl in zip(per_seed[sub]["clean"], per_seed[sub]["leaky"])])
            out[metric] = {"clean": c, "leaky": l, "delta": delta}
        out["auc_delta_paired_ci95"] = paired_auc_delta_ci(paired[sub])
        report["subsets"][sub] = out
        a = out["auc"]; ci = out["auc_delta_paired_ci95"]
        sig = "" if ci is None else ("  *excludes 0*" if (ci[0] > 0 or ci[1] < 0) else "  (CI includes 0)")
        print(f"[{sub:8s}] AUC clean {a['clean']['mean']:.4f}±{a['clean']['std']:.4f}  "
              f"leaky {a['leaky']['mean']:.4f}±{a['leaky']['std']:.4f}  "
              f"Δ {a['delta']['mean']:+.4f}  paired-CI {ci}{sig}")
        print(f"           acc Δ {out['acc']['delta']['mean']:+.4f}  sens Δ {out['sens']['delta']['mean']:+.4f}  "
              f"spec Δ {out['spec']['delta']['mean']:+.4f}  balAcc Δ {out['balacc']['delta']['mean']:+.4f}  "
              f"| ECE clean {out['ece']['clean']['mean']:.4f} leaky {out['ece']['leaky']['mean']:.4f}")

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
