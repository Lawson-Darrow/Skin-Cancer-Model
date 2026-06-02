"""Phase 0: the evaluation spine — all metrics computed FROM a saved prediction table.

The prediction table is the contract (one row per image):
    image_id, lesion_id, dx, label, prob, split, model, seed, fold, threshold_source,
    calibration_source
where `prob` = P(malignant) and `label` in {0,1}.

Everything downstream reads this table, so the eval is reproducible and identical across
RQs. Key correctness rule (fixes the prior test-set-thresholding bug): the operating
threshold is selected on the VALIDATION rows only, then frozen and applied to test.

Reports, on the test split: accuracy, sensitivity (malignant recall), specificity,
balanced accuracy, macro-F1, ROC-AUC, PR-AUC, melanoma-vs-rest sensitivity, calibration
(ECE fixed + adaptive bins, Brier, NLL), all with bootstrap 95% CIs, plus a lesion-level
aggregation (mean prob per lesion) so multi-image lesions don't overweight the test set.

Usage:
    python bench/metrics.py --pred runs/<name>/predictions.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

EPS = 1e-7

# The prediction-table contract (one evaluation unit = one model/seed/fold).
REQUIRED_COLS = ["image_id", "lesion_id", "dx", "label", "split", "prob"]
PROVENANCE_COLS = ["model", "seed", "fold", "manifest", "calibration_method", "calibration_fit_split"]


def validate_table(df: pd.DataFrame) -> None:
    """Fail fast on a malformed prediction table rather than silently mis-computing."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"prediction table missing required columns: {missing}")
    p = df["prob"].to_numpy(dtype=float)
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("prob must be finite and in [0,1]")
    if set(df["label"].unique()) - {0, 1}:
        raise ValueError("label must be binary {0,1}")
    # One evaluation unit only — mixing models/seeds/folds would silently average them.
    for col in ("model", "seed", "fold"):
        if col in df.columns and df[col].nunique() > 1:
            raise ValueError(f"table mixes multiple '{col}' values; filter to one unit before eval")
    for split in ("val", "test"):
        sub = df[df["split"] == split]
        if sub["image_id"].duplicated().any():
            raise ValueError(f"duplicate image_id within split='{split}'")


def select_threshold_from_val(val: pd.DataFrame) -> float:
    """Youden-J optimal threshold on VALIDATION probabilities (never test)."""
    from sklearn.metrics import roc_curve

    if val["label"].nunique() < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(val["label"], val["prob"])
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def _safe_auc(y, p) -> float | None:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None


def threshold_metrics(df: pd.DataFrame, threshold: float) -> dict:
    y = df["label"].to_numpy().astype(int)
    p = df["prob"].to_numpy().astype(float)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)  # malignant recall (clinically load-bearing)
    spec = tn / max(tn + fp, 1)
    out = {
        "accuracy": (tp + tn) / max(len(y), 1),
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": 0.5 * (sens + spec),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": _safe_auc(y, p),
        "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else None,
    }
    # melanoma-vs-rest: of true melanomas, fraction flagged malignant at this threshold
    if "dx" in df.columns:
        mel = df[df["dx"] == "mel"]
        out["melanoma_sensitivity"] = float((mel["prob"] >= threshold).mean()) if len(mel) else None
    return out


def calibration_metrics(df: pd.DataFrame, n_bins: int = 15) -> dict:
    y = df["label"].to_numpy().astype(float)
    raw = df["prob"].to_numpy().astype(float)
    p = np.clip(raw, EPS, 1 - EPS)  # clipped only for log-based NLL

    def ece(bin_edges):
        e, n = 0.0, len(p)
        for i in range(len(bin_edges) - 1):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            m = (p > lo) & (p <= hi) if i > 0 else (p >= lo) & (p <= hi)
            if m.sum():
                e += abs(y[m].mean() - p[m].mean()) * m.sum() / n
        return float(e)

    fixed = np.linspace(0, 1, n_bins + 1)
    adaptive = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    return {
        "ece_fixed": ece(fixed),
        "ece_adaptive": ece(adaptive) if len(adaptive) > 2 else None,
        "brier": float(np.mean((raw - y) ** 2)),  # raw probs, not clipped
        "nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def lesion_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean prob per lesion, label = max (any malignant image -> malignant lesion)."""
    agg = df.groupby("lesion_id").agg(prob=("prob", "mean"), label=("label", "max"),
                                      dx=("dx", lambda s: "mel" if (s == "mel").any() else s.iloc[0]))
    return agg.reset_index()


def bootstrap_ci(df: pd.DataFrame, fn, threshold: float, key: str, n: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    vals = []
    for _ in range(n):
        s = df.iloc[rng.choice(idx, len(idx), replace=True)]
        v = fn(s, threshold).get(key) if fn is threshold_metrics else fn(s).get(key)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def evaluate(pred_csv: str) -> dict:
    df = pd.read_csv(pred_csv)
    validate_table(df)
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]
    if val.empty or test.empty:
        raise ValueError(f"need non-empty val and test splits (val={len(val)}, test={len(test)})")
    threshold = select_threshold_from_val(val)

    def block(frame: pd.DataFrame) -> dict:
        m = threshold_metrics(frame, threshold)
        m.update(calibration_metrics(frame))
        # Bootstrap CIs resample images (note: for the grouped split, lesion-cluster
        # bootstrap would be stricter; image-level CIs here are reported as conditional).
        for key in ("sensitivity", "specificity", "balanced_accuracy", "roc_auc", "melanoma_sensitivity"):
            m[f"{key}_ci95"] = bootstrap_ci(frame, threshold_metrics, threshold, key)
        return m

    report = {
        "pred_csv": pred_csv,
        "threshold": round(threshold, 4),
        "threshold_source": "validation (Youden-J)",
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "image_level": block(test),
        "lesion_level": block(lesion_aggregate(test)),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True, help="prediction-table CSV")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = evaluate(args.pred)
    out = Path(args.out) if args.out else Path(args.pred).with_name("metrics.json")
    out.write_text(json.dumps(report, indent=2))
    il = report["image_level"]
    print(f"threshold={report['threshold']} (from validation)  n_test={report['n_test']}")
    print(f"image-level : acc={il['accuracy']:.3f} sens={il['sensitivity']:.3f} "
          f"spec={il['specificity']:.3f} balAcc={il['balanced_accuracy']:.3f} "
          f"AUC={il['roc_auc']} melSens={il.get('melanoma_sensitivity')}")
    print(f"calibration : ECE={il['ece_fixed']:.4f} Brier={il['brier']:.4f} NLL={il['nll']:.4f}")
    print(f"lesion-level: acc={report['lesion_level']['accuracy']:.3f} "
          f"AUC={report['lesion_level']['roc_auc']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
