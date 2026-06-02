"""RQ4 fork A — source-locked cross-modality fairness STRESS TEST on DDI.

Per docs/RQ4_DESIGN.md (Codex-reviewed v3). The 3 leakage-controlled clean models were trained on
HAM10000 DERMOSCOPY; DDI is diverse-skin-tone CLINICAL photos. So this measures modality-shift x
skin-tone JOINTLY -- it is a DIRECTIONAL stress test, NOT a clean fairness estimate. The within-
clinical fork B (fine-tune on DDI) is the headline; this is the honest confounded baseline.

Protocol (Codex):
  * Fit temperature + an operating threshold on HAM VALIDATION ONLY (target 80% specificity on HAM
    val), then FREEZE. We do NOT re-fit anything on DDI.
  * Push all 656 DDI images through each frozen model, apply the frozen temperature, threshold at the
    frozen operating point, and report per-FST-group sensitivity + OBSERVED specificity (the observed
    DDI specificity will drift from 80% because of the modality shift -- that drift is the point).
  * Image-level bootstrap CIs (DDI ships NO patient/lesion IDs, so patient clustering is impossible;
    stated as a limitation). AUC + partial-AUC (high-specificity region) are KEY secondary metrics
    because the V-VI positive cell (n=48) makes sens@thr coarse.

Run in WSL2 TF-GPU:
    python bench/fairness_eval.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.ensemble_eval import _logit, fit_temperature  # noqa: E402
from bench.train_eval import BACKBONES  # noqa: E402

SIZE = 224
BACKBONE_LIST = ["efficientnetb0", "efficientnetv2s", "mobilenetv2"]
FST_NAMES = {12: "I-II", 34: "III-IV", 56: "V-VI"}
TARGET_SPEC = 0.80  # specificity we pin the threshold to ON HAM VAL (then freeze)


def load_img(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE)), dtype=np.float32)


def predict_raw(model, paths, preprocess, batch=64) -> np.ndarray:
    probs = []
    for i in range(0, len(paths), batch):
        imgs = np.stack([load_img(p) for p in paths[i:i + batch]])
        probs.append(model.predict(preprocess(tf.convert_to_tensor(imgs)), verbose=0).ravel())
    return np.concatenate(probs)


def apply_temp(prob: np.ndarray, T: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-_logit(prob) / T))


def threshold_at_specificity(val_y: np.ndarray, val_p: np.ndarray, target: float) -> float:
    """Smallest threshold whose specificity on val is >= target (op in calibrated prob space)."""
    neg = val_p[val_y == 0]
    if len(neg) == 0:
        return 0.5
    return float(np.quantile(neg, target))  # ~target fraction of negatives fall below this


def sens_spec(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {"n": int(len(y)), "n_pos": tp + fn, "n_neg": tn + fp, "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": round(tp / max(tp + fn, 1), 4), "specificity": round(tn / max(tn + fp, 1), 4)}


def auc_pair(y: np.ndarray, p: np.ndarray) -> dict:
    if len(np.unique(y)) < 2:
        return {"auc": None, "pauc_spec80": None}
    return {"auc": round(float(roc_auc_score(y, p)), 4),
            # max_fpr=0.2 -> McClish standardized partial AUC over specificity in [0.8, 1.0]
            "pauc_spec80": round(float(roc_auc_score(y, p, max_fpr=0.2)), 4)}


def boot_sens(y: np.ndarray, p: np.ndarray, thr: float, n=2000, seed=0):
    """Image-level bootstrap CI for sensitivity at the frozen threshold."""
    pos = np.where(y == 1)[0]
    if len(pos) == 0:
        return None
    rng = np.random.default_rng(seed)
    vals = [float((p[pos[rng.integers(0, len(pos), len(pos))]] >= thr).mean()) for _ in range(n)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def boot_gap(y_a, p_a, y_b, p_b, thr, n=2000, seed=0):
    """CI on sensitivity(group A) - sensitivity(group B), groups resampled independently."""
    pa, pb = np.where(y_a == 1)[0], np.where(y_b == 1)[0]
    if len(pa) == 0 or len(pb) == 0:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        sa = (p_a[pa[rng.integers(0, len(pa), len(pa))]] >= thr).mean()
        sb = (p_b[pb[rng.integers(0, len(pb), len(pb))]] >= thr).mean()
        vals.append(float(sa - sb))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ddi-dir", default="data/ddi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/rq4_fairness_forkA.json")
    args = ap.parse_args()

    meta = pd.read_csv(Path(args.ddi_dir) / "ddi_metadata.csv")
    meta["path"] = meta["DDI_file"].map(lambda f: str(Path(args.ddi_dir) / f))
    assert meta["path"].map(lambda p: Path(p).exists()).all(), "missing DDI image files"
    paths = meta["path"].tolist()
    y = meta["malignant"].astype(bool).to_numpy().astype(int)
    fst = meta["skin_tone"].to_numpy().astype(int)
    print(f"\n=== RQ4 fork A: source-locked HAM->DDI stress test (n={len(y)}, {int(y.sum())} malignant) ===")
    print("DIRECTIONAL / modality-confounded; image-level CIs (DDI has no patient IDs).")

    report = {"framing": "source-locked cross-modality stress test (DIRECTIONAL, modality x tone confounded)",
              "target_spec_on_ham_val": TARGET_SPEC, "n": int(len(y)), "n_malignant": int(y.sum()),
              "fst_counts": {FST_NAMES[g]: int((fst == g).sum()) for g in (12, 34, 56)}, "models": {}}

    print(f"\n{'model':16s} {'T':>5s} {'thr':>6s} | per-FST  sens [CI]  spec  AUC  pAUC@80")
    for b in BACKBONE_LIST:
        mpath = Path(f"runs/shortcut_{b}_s{args.seed}/model.keras")
        pred_csv = Path(f"runs/shortcut_{b}_s{args.seed}/predictions.csv")
        if not mpath.exists() or not pred_csv.exists():
            print(f"{b}: MISSING model or predictions"); continue
        # --- freeze operating point on HAM validation ---
        vdf = pd.read_csv(pred_csv)
        vdf = vdf[vdf["split"] == "val"]
        vy = vdf["label"].to_numpy().astype(int)
        T = fit_temperature(vdf["prob"].to_numpy(), vy)
        v_cal = apply_temp(vdf["prob"].to_numpy(), T)
        thr = threshold_at_specificity(vy, v_cal, TARGET_SPEC)

        # --- apply frozen point to DDI ---
        model = tf.keras.models.load_model(mpath, compile=False)
        p_ddi = apply_temp(predict_raw(model, paths, BACKBONES[b][1]), T)

        rec = {"temperature": round(T, 3), "threshold": round(thr, 4),
               "ham_val_specificity_at_thr": round(float((v_cal[vy == 0] < thr).mean()), 4), "groups": {}}
        for g in (12, 34, 56):
            m = fst == g
            ss = sens_spec(y[m], p_ddi[m], thr)
            ss.update(auc_pair(y[m], p_ddi[m]))
            ss["sensitivity_ci95"] = boot_sens(y[m], p_ddi[m], thr)
            rec["groups"][FST_NAMES[g]] = ss
        # pooled + the light-vs-dark gap (I-II minus V-VI), the headline contrast
        pooled = sens_spec(y, p_ddi, thr); pooled.update(auc_pair(y, p_ddi))
        rec["pooled"] = pooled
        a, d = fst == 12, fst == 56
        rec["sens_gap_I-II_minus_V-VI"] = round(rec["groups"]["I-II"]["sensitivity"]
                                                - rec["groups"]["V-VI"]["sensitivity"], 4)
        rec["sens_gap_ci95"] = boot_gap(y[a], p_ddi[a], y[d], p_ddi[d], thr)
        report["models"][b] = rec

        print(f"{b:16s} {T:5.2f} {thr:6.3f} | pooled AUC={pooled['auc']} spec={pooled['specificity']}")
        for g in (12, 34, 56):
            gr = rec["groups"][FST_NAMES[g]]
            print(f"  {FST_NAMES[g]:7s} n={gr['n']:3d} pos={gr['n_pos']:3d}  sens={gr['sensitivity']:.3f}"
                  f" {gr['sensitivity_ci95']}  spec={gr['specificity']:.3f}  AUC={gr['auc']} pAUC={gr['pauc_spec80']}")
        print(f"  gap(I-II - V-VI) sens = {rec['sens_gap_I-II_minus_V-VI']:+.3f}  CI {rec['sens_gap_ci95']}")

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nNote: directional only. Observed DDI specificity drifts from the 0.80 HAM-val target due to"
          f" modality shift. Clean fairness number awaits fork B.\n-> {args.out}")


if __name__ == "__main__":
    main()
