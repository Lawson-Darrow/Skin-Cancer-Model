"""RQ2: assemble + compare ensemble types on the common clean test T.

Units (per seed), all predicting the shared C (val) + T (test):
  * single        -- EfficientNetB0 alone (RQ1 clean run)
  * kfold (K=3)   -- mean prob of the K homogeneous EfficientNetB0 fold members
  * heterogeneous -- mean prob of the 3 different backbones (RQ1 clean runs)

For each unit: threshold selected on C; performance (AUC/balAcc/sens/spec) on T; calibration RAW
and after validation-only temperature scaling (ECE/Brier/NLL); diversity between members
(probability-space PRIMARY: per-image prob variance, mean pairwise |dprob|, pairwise prob corr;
hard-pred SECONDARY: disagreement, Q-statistic, double-fault, each member thresholded on its own C).
Aggregated over seeds (mean+/-std); paired bootstrap CIs (shared T rows) on key deltas vs single.

Usage:
    python bench/ensemble_eval.py --k 3 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench.metrics as M  # noqa: E402

EPS = 1e-7


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _nll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(val_prob, val_y):
    """Grid-search a scalar temperature on C (val) minimizing NLL of sigmoid(logit/T)."""
    z = _logit(val_prob)
    best_t, best = 1.0, 1e9
    for t in np.geomspace(0.05, 20.0, 300):  # wide log-spaced grid (sharpening<1 .. softening>1)
        nll = _nll(val_y, 1 / (1 + np.exp(-z / t)))
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def member_paths(unit: str, k: int, seed: int) -> list[Path]:
    runs = Path("runs")
    if unit == "single":
        return [runs / f"efficientnetb0_clean_s{seed}" / "predictions.csv"]
    if unit == "kfold":
        return [runs / f"cv{k}_efficientnetb0_fold{f}_s{seed}" / "predictions.csv" for f in range(k)]
    if unit == "heterogeneous":
        return [runs / f"{b}_clean_s{seed}" / "predictions.csv"
                for b in ("efficientnetb0", "efficientnetv2s", "mobilenetv2")]
    raise ValueError(unit)


def assemble(unit, k, seed):
    """Return (ensemble_table with mean prob, per-member prob matrix indexed by image_id)."""
    members = [pd.read_csv(p) for p in member_paths(unit, k, seed)]
    base = members[0][["image_id", "lesion_id", "dx", "label", "split"]].set_index("image_id")
    probs = pd.DataFrame({i: m.set_index("image_id")["prob"] for i, m in enumerate(members)})
    probs = probs.reindex(base.index)  # align strictly by image_id
    assert not probs.isna().any().any(), f"{unit} seed{seed}: member misalignment (NaN probs after reindex)"
    table = base.copy()
    table["prob"] = probs.mean(axis=1)
    table = table.reset_index()
    for col, val in (("model", f"{unit}_k{k}"), ("seed", seed), ("fold", 0),
                     ("manifest", "inject"), ("calibration_method", "none"), ("calibration_fit_split", "val")):
        table[col] = val
    return table, probs


def diversity(probs: pd.DataFrame, val_thr: list[float], y: np.ndarray) -> dict:
    """probs: (n_test x n_members) on T (image_id index); val_thr: per-member C-threshold."""
    n_members = probs.shape[1]
    if n_members < 2:
        return {}
    P = probs.to_numpy()
    # probability space (primary)
    var = float(P.var(axis=1).mean())
    pairs = list(itertools.combinations(range(n_members), 2))
    absdiff = float(np.mean([np.abs(P[:, i] - P[:, j]).mean() for i, j in pairs]))
    corr = float(np.mean([np.corrcoef(P[:, i], P[:, j])[0, 1] for i, j in pairs]))
    # hard predictions (secondary): each member thresholded at its own C-threshold
    H = np.stack([(P[:, m] >= val_thr[m]).astype(int) for m in range(n_members)], axis=1)
    correct = (H == y[:, None])
    disagree, qstats, dfaults = [], [], []
    for i, j in pairs:
        disagree.append(float((H[:, i] != H[:, j]).mean()))
        a = correct[:, i]; b = correct[:, j]
        n11 = float((a & b).sum()); n00 = float((~a & ~b).sum())
        n10 = float((a & ~b).sum()); n01 = float((~a & b).sum())
        denom = n11 * n00 + n01 * n10
        qstats.append((n11 * n00 - n01 * n10) / denom if denom else float("nan"))
        dfaults.append(n00 / len(y))
    return {
        "prob_variance": round(var, 5),
        "pairwise_absdiff": round(absdiff, 4),
        "pairwise_corr": round(corr, 4),
        "disagreement": round(float(np.mean(disagree)), 4),
        "q_statistic": round(float(np.nanmean(qstats)), 4),
        "double_fault": round(float(np.mean(dfaults)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/rq2_ensembles.json")
    args = ap.parse_args()

    units = ["single", "kfold", "heterogeneous"]
    acc = {u: {"metrics": [], "div": [], "test_pair": []} for u in units}

    for seed in args.seeds:
        for u in units:
            table, probs = assemble(u, args.k, seed)
            M.validate_table(table)
            val = table[table["split"] == "val"]
            test = table[table["split"] == "test"]
            thr = M.select_threshold_from_val(val)
            perf = M.threshold_metrics(test, thr)
            cal_raw = M.calibration_metrics(test)
            # validation-only temperature scaling of the ensemble mean prob
            T = fit_temperature(val["prob"].to_numpy(), val["label"].to_numpy())
            test_cal = test.copy()
            test_cal["prob"] = 1 / (1 + np.exp(-_logit(test["prob"].to_numpy()) / T))
            cal_ts = M.calibration_metrics(test_cal)
            rec = {"auc": perf["roc_auc"], "balacc": perf["balanced_accuracy"],
                   "sens": perf["sensitivity"], "spec": perf["specificity"],
                   "ece_raw": cal_raw["ece_fixed"], "brier_raw": cal_raw["brier"], "nll_raw": cal_raw["nll"],
                   "temp": round(T, 3), "ece_ts": cal_ts["ece_fixed"], "brier_ts": cal_ts["brier"],
                   "nll_ts": cal_ts["nll"]}
            acc[u]["metrics"].append(rec)
            # diversity on T (members thresholded at own C-threshold)
            test_idx = test.set_index("image_id").index
            probs_test = probs.loc[test_idx]
            ythr = []
            for c in probs.columns:
                vp = probs[c].loc[val.set_index("image_id").index]
                vy = val.set_index("image_id")["label"]
                from sklearn.metrics import roc_curve
                if vy.nunique() > 1:
                    f, t, th = roc_curve(vy, vp); ythr.append(float(th[int(np.argmax(t - f))]))
                else:
                    ythr.append(0.5)
            acc[u]["div"].append(diversity(probs_test, ythr, test["label"].to_numpy()))
            acc[u]["test_pair"].append(test.set_index("image_id")[["label", "prob"]])

    def ms(u, key, src="metrics"):
        vals = [r[key] for r in acc[u][src] if r.get(key) is not None]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)} if vals else None

    # paired bootstrap CI of (unit - single) AUC and ECE_raw on shared T rows
    def paired_ci(unit, metric_fn, n=3000, seed=0):
        rng = np.random.default_rng(seed)
        s_frames = [f.sort_index() for f in acc["single"]["test_pair"]]
        u_frames = [f.sort_index() for f in acc[unit]["test_pair"]]
        assert all(f.index.equals(s_frames[0].index) for f in s_frames + u_frames), "paired CI: T rows misaligned"
        nrow = len(s_frames[0]); out = []
        for _ in range(n):
            idx = rng.integers(0, nrow, nrow); per = []
            for sf, uf in zip(s_frames, u_frames):
                ss, uu = sf.iloc[idx], uf.iloc[idx]
                if ss["label"].nunique() < 2:
                    break
                per.append(metric_fn(uu) - metric_fn(ss))
            if len(per) == len(s_frames):
                out.append(float(np.mean(per)))
        return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)] if out else None

    auc_fn = lambda df: roc_auc_score(df["label"], df["prob"])

    report = {"k": args.k, "seeds": args.seeds, "units": {}}
    print(f"\n=== RQ2 ensembles (effb0; K={args.k}; seeds {args.seeds}) ===")
    print(f"{'unit':14s} {'AUC':>14s} {'balAcc':>8s} {'ECE_raw':>8s} {'ECE_ts':>8s} {'div(var/corr)':>16s}")
    for u in units:
        d_keys = acc[u]["div"][0].keys() if acc[u]["div"] and acc[u]["div"][0] else []
        div_agg = {k: round(float(np.nanmean([d[k] for d in acc[u]["div"] if k in d])), 4) for k in d_keys}
        report["units"][u] = {
            "auc": ms(u, "auc"), "balacc": ms(u, "balacc"), "sens": ms(u, "sens"), "spec": ms(u, "spec"),
            "ece_raw": ms(u, "ece_raw"), "ece_ts": ms(u, "ece_ts"),
            "brier_raw": ms(u, "brier_raw"), "brier_ts": ms(u, "brier_ts"),
            "nll_raw": ms(u, "nll_raw"), "nll_ts": ms(u, "nll_ts"),
            "temp": ms(u, "temp"), "diversity": div_agg,
        }
        a, e, et = report["units"][u]["auc"], report["units"][u]["ece_raw"], report["units"][u]["ece_ts"]
        dv = f"{div_agg.get('prob_variance','-')}/{div_agg.get('pairwise_corr','-')}" if div_agg else "-"
        print(f"{u:14s} {a['mean']:.4f}±{a['std']:.4f} {report['units'][u]['balacc']['mean']:>8.3f} "
              f"{e['mean']:>8.4f} {et['mean']:>8.4f} {dv:>16s}")
    for u in ("kfold", "heterogeneous"):
        report["units"][u]["auc_delta_vs_single_ci95"] = paired_ci(u, auc_fn)
        print(f"  {u} vs single: paired AUC-delta CI {report['units'][u]['auc_delta_vs_single_ci95']}")

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
