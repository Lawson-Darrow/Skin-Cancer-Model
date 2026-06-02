"""RQ4 fork B — build the DDI cross-validation manifest.

Per docs/RQ4_DESIGN.md (v3). Image-disjoint, FST x label stratified K-fold assignment over all 656
DDI images. DDI ships NO patient/lesion ID (confirmed: the public release + DDI-Code loader expose
only DDI_file/skin_tone/malignant/disease), so folds are IMAGE-disjoint, not patient-disjoint --
labelled exploratory until AIMI supplies patient-group IDs. Stratifying by (FST group x malignant)
keeps all three tone groups near table prevalence in every fold so the pooled out-of-fold table
supports per-FST metrics.

    python bench/ddi_manifest.py --seed 0
writes manifests/ddi_folds_s<seed>.csv  (image_id, path, label, fst, disease, fold)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.train_eval import build_image_index  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ddi-dir", default="data/ddi")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta = pd.read_csv(Path(args.ddi_dir) / "ddi_metadata.csv")
    idx = build_image_index(args.ddi_dir)  # stem -> path
    meta["image_id"] = meta["DDI_file"].str.replace(".png", "", regex=False)
    meta["path"] = meta["image_id"].map(idx)
    n_missing = int(meta["path"].isna().sum())
    if n_missing:
        raise SystemExit(f"{n_missing} DDI image_ids have no file under {args.ddi_dir}; aborting")
    meta["label"] = meta["malignant"].astype(bool).astype(int)
    meta["fst"] = meta["skin_tone"].astype(int)

    # Image-disjoint, FST x label stratified fold assignment (round-robin within each stratum).
    rng = np.random.default_rng(args.seed)
    meta["fold"] = -1
    for _, grp in meta.groupby(["fst", "label"]):
        ids = grp.index.to_numpy().copy()
        rng.shuffle(ids)
        for i, row_idx in enumerate(ids):
            meta.at[row_idx, "fold"] = i % args.k

    out = Path(args.out) if args.out else Path("manifests") / f"ddi_folds_s{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["image_id", "path", "label", "fst", "disease", "fold"]
    meta[cols].to_csv(out, index=False)

    print(f"wrote {out} ({len(meta)} images, k={args.k}, seed={args.seed})")
    print("per-fold FST x label counts (malignant):")
    tab = (meta.groupby(["fold", "fst"])["label"].agg(["size", "sum"])
           .rename(columns={"size": "n", "sum": "malignant"}))
    print(tab.to_string())


if __name__ == "__main__":
    main()
