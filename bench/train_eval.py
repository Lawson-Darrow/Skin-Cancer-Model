"""Phase 0: train one backbone on a FROZEN manifest, emit the validated prediction table.

Consumes a manifest from bench/make_manifests.py (NOT src.create_datasets, which regenerates
splits and imputes metadata after oversampling). Image-only; focal loss handles class imbalance
in training while val/test stay at natural prevalence so calibration is meaningful. Two-stage
transfer learning (frozen-head warmup -> partial fine-tune), early stopping on val AUC.

Writes runs/<name>/predictions.csv with the exact schema bench/metrics.py enforces.

Run in the WSL2 TF-GPU env:
  ~/skin-tf/bin/python bench/train_eval.py \
      --manifest manifests/grouped_seed42.csv \
      --images /mnt/c/Users/lawso/OneDrive/Desktop/SkinCancer-Detection/model_development/data \
      --model efficientnetb0 --out runs/effb0_grouped --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE
# (backbone class, preprocess fn). EfficientNet rescales internally -> identity preprocess.
BACKBONES = {
    "efficientnetb0": (tf.keras.applications.EfficientNetB0, lambda x: x),
    "efficientnetv2s": (tf.keras.applications.EfficientNetV2S, lambda x: x),
    "mobilenetv2": (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
}


def build_image_index(images_dir: str) -> dict[str, str]:
    idx: dict[str, str] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for p in Path(images_dir).rglob(ext):
            idx[p.stem] = str(p)
    return idx


def _decode(path, label, size):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, [size, size], method="bilinear")
    return tf.cast(img, tf.float32), label


def make_dataset(df, size, batch, preprocess, training, seed):
    paths = df["path"].to_numpy()
    labels = df["label"].to_numpy().astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: _decode(p, y, size), num_parallel_calls=AUTOTUNE)
    if training:
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.2),
        ], name="augment")
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
    return ds.batch(batch).prefetch(AUTOTUNE)


def build_model(backbone_cls, size, dropout=0.3):
    base = backbone_cls(include_top=False, weights="imagenet", input_shape=(size, size, 3), pooling="avg")
    base.trainable = False
    inp = tf.keras.Input((size, size, 3))
    x = base(inp, training=False)  # BN kept in inference mode during fine-tune (transfer-learning stability)
    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out), base


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", default="efficientnetb0", choices=list(BACKBONES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head-epochs", type=int, default=4)
    ap.add_argument("--ft-epochs", type=int, default=16)
    ap.add_argument("--save-model", action="store_true", help="save the trained Keras model (for RQ5 perturbation eval)")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    backbone_cls, preprocess = BACKBONES[args.model]

    man = pd.read_csv(args.manifest)
    idx = build_image_index(args.images)
    man["path"] = man["image_id"].map(idx)
    n_missing = int(man["path"].isna().sum())
    if n_missing:  # fail hard: a partial benchmark run is worse than no run
        raise SystemExit(f"{n_missing} manifest image_ids have no file under {args.images}; aborting")
    print(f"manifest {Path(args.manifest).name}: {len(man)} images", flush=True)

    tr = man[man["split"] == "train"]
    va = man[man["split"] == "val"]
    te = man[man["split"] == "test"]
    print(f"  train={len(tr)} val={len(va)} test={len(te)} | train malignant={tr['label'].mean():.3f}", flush=True)

    train_ds = make_dataset(tr, args.image_size, args.batch, preprocess, True, args.seed)
    val_ds = make_dataset(va, args.image_size, args.batch, preprocess, False, args.seed)

    model, base = build_model(backbone_cls, args.image_size)
    loss = tf.keras.losses.BinaryFocalCrossentropy(apply_class_balancing=True, alpha=0.75, gamma=2.0)

    # Stage 1: train head on frozen backbone.
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=[tf.keras.metrics.AUC(name="auc")])
    model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs,
              callbacks=[tf.keras.callbacks.EarlyStopping("val_auc", mode="max", patience=3, restore_best_weights=True)],
              verbose=2)

    # Stage 2: unfreeze top half of backbone, fine-tune at low LR.
    base.trainable = True
    for layer in base.layers[: len(base.layers) // 2]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(5e-5), loss=loss, metrics=[tf.keras.metrics.AUC(name="auc")])
    model.fit(train_ds, validation_data=val_ds, epochs=args.ft_epochs,
              callbacks=[tf.keras.callbacks.EarlyStopping("val_auc", mode="max", patience=5, restore_best_weights=True)],
              verbose=2)

    # Predict val + test (order preserved -> aligns with frame rows) and write the contract table.
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.save_model:
        model.save(out / "model.keras")
    rows = []
    for split, frame in (("val", va), ("test", te)):
        ds = make_dataset(frame, args.image_size, args.batch, preprocess, False, args.seed)
        prob = model.predict(ds, verbose=0).ravel()
        f = frame.reset_index(drop=True)
        for i in range(len(f)):
            rows.append({
                "image_id": f["image_id"][i], "lesion_id": f["lesion_id"][i], "dx": f["dx"][i],
                "label": int(f["label"][i]), "split": split, "prob": float(prob[i]),
                "model": args.model, "seed": args.seed, "fold": 0,
                "manifest": Path(args.manifest).stem, "calibration_method": "none",
                "calibration_fit_split": "val",
            })
    pred_path = out / "predictions.csv"
    pd.DataFrame(rows).to_csv(pred_path, index=False)
    print(f"wrote {pred_path} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
