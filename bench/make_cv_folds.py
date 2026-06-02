"""RQ2: K lesion-grouped CV-fold manifests for the homogeneous k-fold ensemble.

Reuses the RQ1 clean manifest's splits so the ensemble shares the SAME fixed sets as the
single/heterogeneous units:
  * C (calibration/threshold set) = inject_clean val  (1,040 images)  -- identical for every member
  * T (test)                      = inject_clean test  (897 images)   -- identical for every member
Only the clean-TRAIN pool (7,794) is partitioned, lesion-grouped + stratified, into K folds.
Member k trains on all-but-fold-k (leave-one-fold-out CV ensembling, like the deployed fold7/fold9).

Each emitted manifest has split = train (all-but-fold-k), val (C), test (T). No T or C lesion is
ever in a member's train. The ensemble threshold + temperature are later fit on the ensemble's
mean prob over C (in ensemble_eval.py), evaluated on T.

Usage:
    python bench/make_cv_folds.py --k 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-manifest", default="manifests/inject_clean_seed42.csv")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="manifests")
    args = ap.parse_args()

    man = pd.read_csv(args.clean_manifest)
    train = man[man["split"] == "train"].reset_index(drop=True)
    C = man[man["split"] == "val"]
    T = man[man["split"] == "test"]

    # Lesion-grouped, label-stratified K-fold over the clean-train pool.
    sgkf = StratifiedGroupKFold(n_splits=args.k, shuffle=True, random_state=args.seed)
    fold_of = pd.Series(-1, index=train.index)
    for fold, (_, test_idx) in enumerate(sgkf.split(train, train["label"], groups=train["lesion_id"])):
        fold_of.iloc[test_idx] = fold
    assert (fold_of >= 0).all(), "some train rows unassigned to a fold"

    out = Path(args.out)
    Tles = set(T["lesion_id"])
    print(f"CV{args.k}: clean-train {len(train)} -> {args.k} lesion-grouped folds | C={len(C)} T={len(T)}\n")
    for k in range(args.k):
        member_train = train[fold_of != k]  # leave-one-fold-out
        # integrity: member train shares no lesion with C or T
        assert not set(member_train["lesion_id"]) & Tles, f"fold {k}: T lesion in train"
        assert not set(member_train["lesion_id"]) & set(C["lesion_id"]), f"fold {k}: C lesion in train"
        rows = pd.concat([
            member_train.assign(split="train"),
            C.assign(split="val"),
            T.assign(split="test"),
        ], ignore_index=True)[["image_id", "lesion_id", "dx", "label", "split", "leakable"]]
        path = out / f"cv{args.k}_fold{k}_seed{args.seed}.csv"
        rows.to_csv(path, index=False)
        held = train[fold_of == k]
        print(f"  fold {k}: train={len(member_train)} (malignant={member_train['label'].mean():.3f}) "
              f"held-out={len(held)} -> {path.name}")

    print(f"\n{args.k} fold manifests written. Each member trains on ~{(args.k-1)/args.k:.0%} of clean-train, "
          f"predicts the shared C + T.")


if __name__ == "__main__":
    main()
