"""Run the paired leakage-injection matrix: {clean, leaky} x backbones x seeds.

Each run is a fresh subprocess (clean GPU state, memory released between models) and is
resumable — a run whose predictions.csv already exists is skipped. Splits are frozen in the
inject_{clean,leaky}_seed42 manifests; only the training seed varies across seeds.

Run in the WSL2 TF-GPU env:
    ~/skin-tf/bin/python bench/run_matrix.py                       # effb0 x 3 seeds (6 runs)
    ~/skin-tf/bin/python bench/run_matrix.py --models efficientnetb0 efficientnetv2s mobilenetv2
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

IMG = "/mnt/c/Users/lawso/OneDrive/Desktop/SkinCancer-Detection/model_development/data"
CONDITIONS = {
    "clean": "manifests/inject_clean_seed42.csv",
    "leaky": "manifests/inject_leaky_seed42.csv",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["efficientnetb0"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    runs = list(itertools.product(args.models, args.seeds, CONDITIONS.items()))
    print(f"{len(runs)} runs: models={args.models} seeds={args.seeds} x [clean, leaky]", flush=True)

    for i, (model, seed, (cond, manifest)) in enumerate(runs, 1):
        out = Path(f"runs/{model}_{cond}_s{seed}")
        if (out / "predictions.csv").exists():
            print(f"[{i}/{len(runs)}] skip {out.name} (already done)", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{len(runs)}] training {model} {cond} seed={seed} -> {out.name}", flush=True)
        with open(out / "train.log", "w") as log:
            rc = subprocess.run(
                [sys.executable, "bench/train_eval.py", "--manifest", manifest, "--images", IMG,
                 "--model", model, "--out", str(out), "--seed", str(seed)],
                stdout=log, stderr=subprocess.STDOUT,
            ).returncode
        print(f"    {out.name} rc={rc}" + ("" if rc == 0 else "  <-- FAILED (see train.log)"), flush=True)

    print("MATRIX_DONE", flush=True)


if __name__ == "__main__":
    main()
