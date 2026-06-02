"""RQ4 fork B — within-clinical fine-tune on DDI, K-fold, emit the pooled out-of-fold table.

Per docs/RQ4_DESIGN.md (v3, Codex-reviewed). Holds MODALITY constant by fine-tuning on DDI itself
(clinical photos), so the per-FST gap is attributable to skin tone, not the dermoscopy->clinical
shift that confounds fork A. Design choices forced by DDI being tiny (656 imgs) + Codex's review:
  * ONE locked primary backbone (default efficientnetv2s; best HAM + DDI-A AUC), run over 3 seeds;
    other backbones are sensitivity checks, not headline.
  * Image-disjoint K-fold (no patient IDs in DDI -> exploratory; see manifest). Each image is
    predicted exactly once by the fold-model that did NOT train on it -> pooled OOF table.
  * Heavy overfitting controls: freeze most of the backbone (fine-tune head + last ~20% only),
    strong augmentation (in make_dataset), low LR, dropout, early stopping on a small internal val.
The fairness metrics (sens@80%spec per FST, AUC/pAUC, the I-II vs V-VI gap) are computed downstream
by bench/ddi_fairness.py over the pooled OOF table -- sens@spec is invariant to the monotonic
temperature transform, so calibration is not needed to rank the gap.

Run in WSL2 TF-GPU (one seed at a time; the for-loop does not expand under wsl.exe):
    python bench/ddi_finetune.py --seed 0 --model efficientnetv2s
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.train_eval import BACKBONES, build_model, make_dataset  # noqa: E402

FREEZE_FRACTION = 0.80  # freeze the bottom 80% of backbone layers; fine-tune only the top 20% + head


def _internal_val(train_df: pd.DataFrame, seed: int, frac: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified (fst x label) hold-out from the training folds, for early stopping only."""
    val = train_df.groupby(["fst", "label"], group_keys=False).sample(frac=frac, random_state=seed)
    tr = train_df.drop(val.index)
    return tr, val


def train_fold(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, backbone: str, size: int,
               batch: int, seed: int, head_epochs: int, ft_epochs: int) -> np.ndarray:
    backbone_cls, preprocess = BACKBONES[backbone]
    tf.keras.utils.set_random_seed(seed)
    train_ds = make_dataset(tr, size, batch, preprocess, True, seed)
    val_ds = make_dataset(va, size, batch, preprocess, False, seed)
    test_ds = make_dataset(te, size, batch, preprocess, False, seed)

    model, base = build_model(backbone_cls, size, dropout=0.4)  # heavier dropout for the small set
    loss = tf.keras.losses.BinaryFocalCrossentropy(apply_class_balancing=True, alpha=0.75, gamma=2.0)

    # Stage 1: head only (backbone frozen).
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=[tf.keras.metrics.AUC(name="auc")])
    model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping("val_auc", mode="max", patience=3, restore_best_weights=True)])

    # Stage 2: unfreeze ONLY the top (1 - FREEZE_FRACTION) of the backbone, fine-tune at low LR.
    base.trainable = True
    cut = int(len(base.layers) * FREEZE_FRACTION)
    for layer in base.layers[:cut]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-5), loss=loss, metrics=[tf.keras.metrics.AUC(name="auc")])
    model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping("val_auc", mode="max", patience=5, restore_best_weights=True)])

    return model.predict(test_ds, verbose=0).ravel()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=None, help="default manifests/ddi_folds_s<seed>.csv")
    ap.add_argument("--model", default="efficientnetv2s", choices=list(BACKBONES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--head-epochs", type=int, default=4)
    ap.add_argument("--ft-epochs", type=int, default=14)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    man_path = Path(args.manifest) if args.manifest else Path("manifests") / f"ddi_folds_s{args.seed}.csv"
    man = pd.read_csv(man_path)
    folds = sorted(man["fold"].unique())
    print(f"DDI fork B fine-tune | model={args.model} seed={args.seed} | {len(man)} imgs, {len(folds)} folds",
          flush=True)

    oof = []
    for f in folds:
        te = man[man["fold"] == f]
        train_all = man[man["fold"] != f]
        tr, va = _internal_val(train_all, args.seed)
        print(f"\n--- fold {f}: train={len(tr)} val={len(va)} test={len(te)} "
              f"(test malignant={int(te['label'].sum())}) ---", flush=True)
        prob = train_fold(tr, va, te, args.model, args.image_size, args.batch, args.seed,
                          args.head_epochs, args.ft_epochs)
        t = te.reset_index(drop=True)
        for i in range(len(t)):
            oof.append({"image_id": t["image_id"][i], "fst": int(t["fst"][i]), "label": int(t["label"][i]),
                        "prob": float(prob[i]), "model": args.model, "seed": args.seed, "fold": int(f)})

    out = Path(args.out) if args.out else Path("runs") / f"ddi_ft_{args.model}_s{args.seed}" / "oof_predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(oof).to_csv(out, index=False)
    print(f"\nwrote {out} ({len(oof)} OOF predictions, each image predicted once by a non-training fold)",
          flush=True)


if __name__ == "__main__":
    main()
