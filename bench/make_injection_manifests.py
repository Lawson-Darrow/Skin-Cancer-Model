"""Phase 0 / RQ1: paired leakage-INJECTION manifests on a common clean test.

Fixes the confound in the naive-vs-grouped comparison (different test populations).
Here a single clean test set T is frozen, and two training manifests are emitted that
differ ONLY in whether sibling images of T's lesions are injected into train:

  * clean  — train/val are lesion-grouped over the DEV pool; NO image of any T lesion
             is in train. Honest.
  * leaky  — same, but sibling images of T's lesions are injected into train, with an
             equal number of DEV images removed PER LABEL so train size AND class
             balance match clean exactly. The only changed variable is the leakage.

Both manifests share the identical T (test) and val rows, so evaluating both models on
T and taking the paired delta isolates the leakage-inflation effect. Test rows are
tagged `leakable` (1 if their lesion contributed >=1 injected sibling) for a crisp
subset analysis. Splits are frozen by --seed; training seed is varied separately.

Usage:
    python bench/make_injection_manifests.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CLASS_TO_BINARY  # noqa: E402


def _lesion_split(lesions: pd.DataFrame, test_size: float, seed: int):
    a, b = train_test_split(lesions, test_size=test_size, random_state=seed, stratify=lesions["label"])
    return set(a["lesion_id"]), set(b["lesion_id"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", default="data/raw/HAM10000_metadata.csv")
    ap.add_argument("--out", default="manifests")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.12, help="fraction of lesions held out as T")
    ap.add_argument("--val-frac", type=float, default=0.12, help="fraction of DEV lesions used for val")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(args.metadata)
    df = df[df["dx"].isin(CLASS_TO_BINARY)].copy()
    df["label"] = df["dx"].map(CLASS_TO_BINARY).astype(int)
    df["lesion_id"] = df["lesion_id"].fillna(df["image_id"])
    df = df[["image_id", "lesion_id", "dx", "label"]].reset_index(drop=True)

    lesions = df.groupby("lesion_id", as_index=False).agg(label=("label", "max"))

    # 1) Hold out test lesions -> T = one image per test lesion; rest are siblings.
    # _lesion_split returns (1-test_size set, test_size set); dev is the large 1-frac side.
    dev_les, test_les = _lesion_split(lesions, args.test_frac, args.seed)
    test_imgs = df[df["lesion_id"].isin(test_les)].sort_values(["lesion_id", "image_id"])
    T = test_imgs.groupby("lesion_id", as_index=False).first()          # 1 image / test lesion
    sibling_imgs = test_imgs[~test_imgs["image_id"].isin(set(T["image_id"]))]  # the rest
    leakable_lesions = set(sibling_imgs["lesion_id"])

    # 2) DEV pool -> lesion-grouped train/val.
    dev = df[df["lesion_id"].isin(dev_les)]
    dev_lesion_frame = lesions[lesions["lesion_id"].isin(dev_les)]
    val_les, train_les = _lesion_split(dev_lesion_frame, 1.0 - args.val_frac, args.seed)
    dev_train = dev[dev["lesion_id"].isin(train_les)]
    dev_val = dev[dev["lesion_id"].isin(val_les)]

    # 3) Build leaky train: inject siblings, remove equal #DEV-train images PER LABEL.
    keep = dev_train.copy()
    for lab in (0, 1):
        n_inject = int((sibling_imgs["label"] == lab).sum())
        pool = keep[keep["label"] == lab]
        if n_inject > len(pool):
            raise ValueError(f"label {lab}: want to remove {n_inject} but dev-train has {len(pool)}")
        drop_ids = rng.choice(pool["image_id"].to_numpy(), size=n_inject, replace=False)
        keep = keep[~keep["image_id"].isin(set(drop_ids))]
    leaky_train = pd.concat([keep, sibling_imgs], ignore_index=True)

    def manifest(train_part: pd.DataFrame) -> pd.DataFrame:
        rows = pd.concat([
            train_part.assign(split="train"),
            dev_val.assign(split="val"),
            T.assign(split="test"),
        ], ignore_index=True)
        rows["leakable"] = ((rows["split"] == "test") & rows["lesion_id"].isin(leakable_lesions)).astype(int)
        return rows[["image_id", "lesion_id", "dx", "label", "split", "leakable"]]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clean = manifest(dev_train)
    leaky = manifest(leaky_train)
    clean.to_csv(out / f"inject_clean_seed{args.seed}.csv", index=False)
    leaky.to_csv(out / f"inject_leaky_seed{args.seed}.csv", index=False)

    def bal(frame, split):
        s = frame[frame["split"] == split]
        return f"n={len(s)} malignant={s['label'].mean():.4f}"

    print(f"Lesions: {len(test_les)} test / {len(dev_les)} dev | T={len(T)} test images "
          f"({len(leakable_lesions)} leakable) | siblings injected={len(sibling_imgs)}\n")
    print("CLEAN  train", bal(clean, "train"), "| val", bal(clean, "val"), "| test", bal(clean, "test"))
    print("LEAKY  train", bal(leaky, "train"), "| val", bal(leaky, "val"), "| test", bal(leaky, "test"))
    # Integrity checks: matched train size+balance; identical val & test; no clean leakage.
    ct, lt = clean[clean.split == "train"], leaky[leaky.split == "train"]
    assert len(ct) == len(lt), "train sizes differ"
    assert ct["label"].sum() == lt["label"].sum(), "train malignant counts differ"
    assert set(clean[clean.split == "test"]["image_id"]) == set(leaky[leaky.split == "test"]["image_id"]), "T differs"
    assert set(clean[clean.split == "val"]["image_id"]) == set(leaky[leaky.split == "val"]["image_id"]), "val differs"
    test_lesions = set(T["lesion_id"])
    assert not set(ct["lesion_id"]) & test_lesions, "CLEAN train leaks a test lesion!"
    n_leak = len(set(lt["lesion_id"]) & test_lesions)
    print(f"\nIntegrity OK: train size+balance matched; T & val identical; clean has 0 test lesions in train; "
          f"leaky injects {n_leak} test lesions.")
    print(f"-> {out / f'inject_clean_seed{args.seed}.csv'} , {out / f'inject_leaky_seed{args.seed}.csv'}")


if __name__ == "__main__":
    main()
