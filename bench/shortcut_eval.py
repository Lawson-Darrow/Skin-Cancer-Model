"""RQ5 (lighter): test-time PERTURBATION-SENSITIVITY diagnostics on the clean models.

IMPORTANT FRAMING (per Codex review): these are out-of-distribution test-time perturbations, so
they measure SENSITIVITY to a perturbation, NOT proof that the model "relies" on a cue in natural
inference. We report it as such. The mask-localized / real-artifact "reliance" version (needs a
lesion segmenter) is deferred.

On the fixed clean test T, for each saved clean model:
  * Occlusion: full vs center-only (periphery blanked) vs periphery-only (center disk blanked).
    Run under BOTH zero-fill and mean-fill (mean-fill controls for the black-disk being its own
    OOD edge cue). If periphery-only AUC stays well above 0.5, the model is sensitive to
    non-central (skin/context) pixels. Each AUC carries a bootstrap CI.
  * Synthetic artifacts (counterfactual stress on BENIGN images): add an ink blob / ruler ticks
    and measure the mean shift in predicted malignancy probability (with a bootstrap CI) — a
    Winkler-style stress test, with synthetic (not real) artifacts.

Scope: this is a SENSITIVITY probe only. We do not claim a specificity-drop magnitude or an
error tie-in (correct-vs-misclassified split) — those need real-artifact labels / a lesion
segmenter and are deferred.

Outputs runs/rq5_shortcut.json + a printed table. Run in WSL2 TF-GPU.
    python bench/shortcut_eval.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.train_eval import BACKBONES, build_image_index  # noqa: E402

SIZE = 224
BACKBONE_LIST = ["efficientnetb0", "efficientnetv2s", "mobilenetv2"]


def _center_mask(size: int, frac: float = 0.5) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    cy = cx = size / 2
    r = frac * size / 2
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2  # True inside center disk


def load_img(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE)), dtype=np.float32)


def perturb(img: np.ndarray, mode: str, mask: np.ndarray, fill="zero") -> np.ndarray:
    out = img.copy()
    # Control vs confound: "zero" (black) is itself a strong OOD cue/edge; "mean" fills the
    # occluded region with the image's mean colour so the signal isn't just the black disk.
    fv = img.mean(axis=(0, 1)) if fill == "mean" else 0.0
    if mode == "center_only":
        out[~mask] = fv
    elif mode == "periphery_only":
        out[mask] = fv
    elif mode == "ink":
        im = Image.fromarray(out.astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.ellipse([SIZE * 0.62, SIZE * 0.62, SIZE * 0.82, SIZE * 0.80], fill=(90, 30, 110))  # gentian-violet-ish
        out = np.asarray(im, dtype=np.float32)
    elif mode == "ruler":
        im = Image.fromarray(out.astype(np.uint8))
        d = ImageDraw.Draw(im)
        for i in range(6):
            x = int(SIZE * 0.05 + i * SIZE * 0.03)
            d.line([x, 0, x, int(SIZE * 0.06)], fill=(0, 0, 0), width=2)  # ruler ticks at top edge
        out = np.asarray(im, dtype=np.float32)
    return out


def predict(model, paths, preprocess, mode, mask, fill="zero", batch=64) -> np.ndarray:
    probs = []
    for i in range(0, len(paths), batch):
        batch_imgs = np.stack([perturb(load_img(p), mode, mask, fill) for p in paths[i:i + batch]])
        probs.append(model.predict(preprocess(tf.convert_to_tensor(batch_imgs)), verbose=0).ravel())
    return np.concatenate(probs)


def shift_ci(delta: np.ndarray, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [float(delta[rng.integers(0, len(delta), len(delta))].mean()) for _ in range(n)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def auc_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) > 1:
            vals.append(roc_auc_score(y[idx], p[idx]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="manifests/inject_clean_seed42.csv")
    ap.add_argument("--images", default="/mnt/c/Users/lawso/OneDrive/Desktop/SkinCancer-Detection/model_development/data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/rq5_shortcut.json")
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    idx = build_image_index(args.images)
    test = man[man["split"] == "test"].copy()
    test["path"] = test["image_id"].map(idx)
    assert test["path"].notna().all(), "missing test image paths"
    paths = test["path"].tolist()
    y = test["label"].to_numpy().astype(int)
    benign = y == 0
    mask = _center_mask(SIZE)

    report = {"framing": "test-time perturbation SENSITIVITY (OOD); not a reliance claim",
              "n_test": int(len(y)), "n_benign": int(benign.sum()), "models": {}}
    print(f"\n=== RQ5 perturbation sensitivity (seed {args.seed}; T={len(y)}) ===")
    print(f"{'model':16s} {'AUC_full':>8s} {'periph_0':>10s} {'periph_mean':>10s} {'center_mean':>10s}  benign ink dP[CI]")
    for b in BACKBONE_LIST:
        mpath = Path(f"runs/shortcut_{b}_s{args.seed}/model.keras")
        if not mpath.exists():
            print(f"{b}: MISSING {mpath}"); continue
        model = tf.keras.models.load_model(mpath, compile=False)
        preprocess = BACKBONES[b][1]
        p_full = predict(model, paths, preprocess, "full", mask)
        rec = {"auc_full": round(float(roc_auc_score(y, p_full)), 4), "auc_full_ci": auc_ci(y, p_full)}
        # occlusion under BOTH zero-fill and mean-fill (control for the black-disk OOD cue), with CIs
        for fill in ("zero", "mean"):
            pc = predict(model, paths, preprocess, "center_only", mask, fill)
            pp = predict(model, paths, preprocess, "periphery_only", mask, fill)
            rec[f"auc_center_only_{fill}"] = round(float(roc_auc_score(y, pc)), 4)
            rec[f"auc_center_only_{fill}_ci"] = auc_ci(y, pc)
            rec[f"auc_periphery_only_{fill}"] = round(float(roc_auc_score(y, pp)), 4)
            rec[f"auc_periphery_only_{fill}_ci"] = auc_ci(y, pp)
        # synthetic-artifact prob shift on benign images (vs same model's full-image benign prob), with CI
        bpaths = [paths[i] for i in np.where(benign)[0]]
        base_b = p_full[benign]
        for art in ("ink", "ruler"):
            d = predict(model, bpaths, preprocess, art, mask) - base_b
            rec[f"{art}_shift_benign"] = round(float(d.mean()), 4)
            rec[f"{art}_shift_ci"] = shift_ci(d)
        report["models"][b] = rec
        print(f"{b:16s} {rec['auc_full']:>8.3f} {rec['auc_periphery_only_zero']:>10.3f} "
              f"{rec['auc_periphery_only_mean']:>10.3f} {rec['auc_center_only_mean']:>10.3f}  "
              f"ink {rec['ink_shift_benign']:+.3f}{rec['ink_shift_ci']}")

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nInterpretation: periphery-only AUC above 0.5 = sensitivity to non-central pixels; "
          f"positive ink/ruler shift = synthetic artifacts push benign cases toward 'malignant'.")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
