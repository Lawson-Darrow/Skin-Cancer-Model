"""RQ2: train the K-fold homogeneous ensemble members (fold x seed).

Fresh subprocess per run (clean GPU state), resumable (skips existing predictions). Each member
trains on its cv{K}_fold{k} manifest (all-but-fold-k of clean-train) and predicts the shared C + T.

Run in WSL2 TF-GPU:
    ~/skin-tf/bin/python bench/run_cv.py --k 3 --model efficientnetb0 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

IMG = "/mnt/c/Users/lawso/OneDrive/Desktop/SkinCancer-Detection/model_development/data"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--model", default="efficientnetb0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    runs = list(itertools.product(range(args.k), args.seeds))
    print(f"{len(runs)} CV runs: {args.model} x fold[0..{args.k-1}] x seeds {args.seeds}", flush=True)
    for i, (fold, seed) in enumerate(runs, 1):
        manifest = f"manifests/cv{args.k}_fold{fold}_seed42.csv"
        out = Path(f"runs/cv{args.k}_{args.model}_fold{fold}_s{seed}")
        if (out / "predictions.csv").exists():
            print(f"[{i}/{len(runs)}] skip {out.name} (done)", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{len(runs)}] training fold{fold} seed{seed} -> {out.name}", flush=True)
        with open(out / "train.log", "w") as log:
            rc = subprocess.run(
                [sys.executable, "bench/train_eval.py", "--manifest", manifest, "--images", IMG,
                 "--model", args.model, "--out", str(out), "--seed", str(seed)],
                stdout=log, stderr=subprocess.STDOUT,
            ).returncode
        print(f"    {out.name} rc={rc}" + ("" if rc == 0 else "  <-- FAILED"), flush=True)
    print("CV_DONE", flush=True)


if __name__ == "__main__":
    main()
