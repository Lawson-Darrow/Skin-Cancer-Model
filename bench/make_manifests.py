"""Phase 0: build FROZEN split manifests for the leakage-controlled benchmark.

Produces two committed manifest CSVs from the HAM10000 metadata:
  * grouped — lesion-level grouped split (all images of a lesion stay in one split;
    the correct, leakage-controlled protocol).
  * naive   — image-level stratified split (ignores lesion_id; the deliberately-leaky
    baseline that exists only to measure the inflation delta in RQ1).

Both use the same seed and the same train/val/test ratios, so the ONLY difference is
grouping. The script also reports how much lesion-level leakage the naive split
introduces (lesions whose images straddle train/test), which is the quantity RQ1 studies.

Manifests are the source of truth for every downstream run — splits are read from these
files, never regenerated. Columns: image_id, lesion_id, dx, label, split.

Usage:
    python bench/make_manifests.py
    python bench/make_manifests.py --metadata data/raw/HAM10000_metadata.csv --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CLASS_TO_BINARY  # noqa: E402


def _three_way(frame: pd.DataFrame, stratify_col: str, seed: float, ratios=(0.8, 0.1, 0.1)):
    """Stratified train/val/test split of the rows of `frame`."""
    train_r, val_r, test_r = ratios
    train, temp = train_test_split(
        frame, test_size=(1.0 - train_r), random_state=seed, stratify=frame[stratify_col]
    )
    rel = test_r / (val_r + test_r)
    val, test = train_test_split(
        temp, test_size=rel, random_state=seed, stratify=temp[stratify_col]
    )
    return set(train.index), set(val.index), set(test.index)


def build_grouped(df: pd.DataFrame, seed: int) -> pd.Series:
    """Lesion-grouped split: group by lesion_id (label = max over the lesion's images)."""
    grouped = df.groupby("lesion_id", as_index=True).agg(label=("label", "max"))
    tr, va, te = _three_way(grouped, "label", seed)
    lesion_split = {}
    for lid in tr:
        lesion_split[lid] = "train"
    for lid in va:
        lesion_split[lid] = "val"
    for lid in te:
        lesion_split[lid] = "test"
    return df["lesion_id"].map(lesion_split)


def build_naive(df: pd.DataFrame, seed: int) -> pd.Series:
    """Image-level stratified split: ignores lesion_id (deliberately leaky baseline)."""
    tr, va, te = _three_way(df, "label", seed)
    out = pd.Series(index=df.index, dtype=object)
    out.iloc[list(tr)] = "train"
    out.iloc[list(va)] = "val"
    out.iloc[list(te)] = "test"
    return out


def leakage_report(df: pd.DataFrame, split_col: str) -> dict:
    """For a split assignment, how many lesions straddle splits / images leak train<->test."""
    per_lesion_splits = df.groupby("lesion_id")[split_col].nunique()
    straddling = int((per_lesion_splits > 1).sum())
    # images in test whose lesion also has an image in train
    train_lesions = set(df.loc[df[split_col] == "train", "lesion_id"])
    test_mask = df[split_col] == "test"
    test_imgs_leaked = int(df.loc[test_mask, "lesion_id"].isin(train_lesions).sum())
    n_test = int(test_mask.sum())
    return {
        "lesions_straddling_splits": straddling,
        "test_images_with_lesion_in_train": test_imgs_leaked,
        "test_images": n_test,
        "test_leak_pct": round(100 * test_imgs_leaked / max(n_test, 1), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", default="data/raw/HAM10000_metadata.csv")
    ap.add_argument("--out", default="manifests")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.metadata)
    df = df[df["dx"].isin(CLASS_TO_BINARY)].copy()
    df["label"] = df["dx"].map(CLASS_TO_BINARY).astype(int)
    # Defensive: a handful of HAM rows can miss lesion_id; treat each as its own lesion.
    df["lesion_id"] = df["lesion_id"].fillna(df["image_id"])
    df = df[["image_id", "lesion_id", "dx", "label"]].reset_index(drop=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Source: {args.metadata} | {len(df)} images, {df['lesion_id'].nunique()} lesions, "
          f"{df['label'].mean()*100:.1f}% malignant\n")

    for name, builder in (("grouped", build_grouped), ("naive", build_naive)):
        df["split"] = builder(df, args.seed)
        assert df["split"].notna().all(), f"{name}: unassigned rows"
        path = out / f"{name}_seed{args.seed}.csv"
        df[["image_id", "lesion_id", "dx", "label", "split"]].to_csv(path, index=False)
        counts = df["split"].value_counts().to_dict()
        rep = leakage_report(df, "split")
        print(f"[{name:7s}] {dict(sorted(counts.items()))}")
        print(f"          lesions straddling splits: {rep['lesions_straddling_splits']} | "
              f"test images sharing a lesion with train: {rep['test_images_with_lesion_in_train']}"
              f"/{rep['test_images']} ({rep['test_leak_pct']}%)")
        print(f"          -> {path}\n")

    print("Manifests frozen. RQ1 measures the metric gap between the naive (leaky) and "
          "grouped (clean) splits above.")


if __name__ == "__main__":
    main()
