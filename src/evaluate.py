from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)

from .config import TrainingConfig, ensure_project_dirs
from .data_loader import build_metadata_features, build_tf_dataset


def _load_split_df(cfg: TrainingConfig) -> pd.DataFrame:
    split_path = cfg.processed_data_dir / "splits.csv"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found at {split_path}. "
            "Run training first to generate data splits."
        )

    return pd.read_csv(split_path)


def _load_test_split(cfg: TrainingConfig) -> pd.DataFrame:
    split_df = _load_split_df(cfg)
    test_df = split_df[split_df["split"] == "test"].copy()
    if test_df.empty:
        raise ValueError("No test rows found in splits.csv.")
    return test_df


def _plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (Binary)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, roc_auc: float, output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _predict_probabilities(
    model: tf.keras.Model,
    test_df: pd.DataFrame,
    metadata: np.ndarray | None,
    cfg: TrainingConfig,
    model_name: str,
    tta: bool,
) -> np.ndarray:
    base_ds = build_tf_dataset(
        paths=test_df["image_path"].values,
        labels=test_df["label"].values.astype(np.float32),
        metadata=metadata,
        cfg=cfg,
        model_name=model_name,
        training=False,
    )
    probs = [model.predict(base_ds, verbose=0).ravel()]

    if not tta:
        return probs[0]

    transforms = [
        tf.image.flip_left_right,
        tf.image.flip_up_down,
        lambda x: tf.image.rot90(x, k=1),
        lambda x: tf.image.rot90(x, k=2),
        lambda x: tf.image.rot90(x, k=3),
    ]
    for image_transform in transforms:
        tta_ds = build_tf_dataset(
            paths=test_df["image_path"].values,
            labels=test_df["label"].values.astype(np.float32),
            metadata=metadata,
            cfg=cfg,
            model_name=model_name,
            training=False,
            image_transform=image_transform,
        )
        probs.append(model.predict(tta_ds, verbose=0).ravel())
    return np.mean(np.stack(probs, axis=0), axis=0)


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float | np.ndarray]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def evaluate_model(model_path: Path, model_name: str, cfg: TrainingConfig, tta: bool = False) -> dict[str, float]:
    ensure_project_dirs(cfg)
    model = tf.keras.models.load_model(model_path, compile=False)

    split_df = _load_split_df(cfg)
    test_df = _load_test_split(cfg)
    y_true = test_df["label"].values.astype(np.int32)
    model_input_names = {tensor.name.split(":")[0] for tensor in model.inputs}
    use_metadata = "meta_input" in model_input_names
    metadata = None
    if use_metadata:
        train_df = split_df[split_df["split"] == "train"].copy()
        _, age_fill_value = build_metadata_features(train_df)
        metadata, _ = build_metadata_features(test_df, age_fill_value=age_fill_value)

    predict_start = time.perf_counter()
    y_prob = _predict_probabilities(model, test_df, metadata, cfg, model_name=model_name, tta=tta)
    predict_seconds = time.perf_counter() - predict_start
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    # Select the operating threshold on the VALIDATION split, never on test.
    # Choosing it from the test ROC contaminates every thresholded "optimal" metric.
    val_df = split_df[split_df["split"] == "val"].copy()
    val_metadata = None
    if use_metadata:
        val_metadata, _ = build_metadata_features(val_df, age_fill_value=age_fill_value)
    val_true = val_df["label"].values.astype(np.int32)
    val_prob = _predict_probabilities(model, val_df, val_metadata, cfg, model_name=model_name, tta=tta)
    v_fpr, v_tpr, v_thr = roc_curve(val_true, val_prob)
    optimal_threshold = float(v_thr[int(np.argmax(v_tpr - v_fpr))])

    default_metrics = _binary_metrics(y_true, y_prob, threshold=0.5)
    optimal_metrics = _binary_metrics(y_true, y_prob, threshold=optimal_threshold)

    inference_time_ms = (predict_seconds / max(len(y_true), 1)) * 1000.0
    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    eval_dir = cfg.models_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    _plot_confusion_matrix(
        default_metrics["confusion_matrix"],
        eval_dir / f"{model_name}_confusion_matrix_threshold_0_5.png",
    )
    _plot_confusion_matrix(
        optimal_metrics["confusion_matrix"],
        eval_dir / f"{model_name}_confusion_matrix.png",
    )
    _plot_roc_curve(fpr, tpr, roc_auc, eval_dir / f"{model_name}_roc_curve.png")

    metrics = {
        "threshold": float(optimal_metrics["threshold"]),
        "accuracy": float(optimal_metrics["accuracy"]),
        "precision": float(optimal_metrics["precision"]),
        "recall": float(optimal_metrics["recall"]),
        "f1": float(optimal_metrics["f1"]),
        "auc": float(roc_auc),
        "tta_enabled": bool(tta),
        "inference_time_ms_per_image": float(inference_time_ms),
        "model_size_mb": float(model_size_mb),
        "default_threshold_metrics": {
            "threshold": float(default_metrics["threshold"]),
            "accuracy": float(default_metrics["accuracy"]),
            "precision": float(default_metrics["precision"]),
            "recall": float(default_metrics["recall"]),
            "f1": float(default_metrics["f1"]),
        },
    }

    with (eval_dir / f"{model_name}_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with (eval_dir / f"{model_name}_classification_report.txt").open("w", encoding="utf-8") as f:
        f.write("=== Metrics @ threshold=0.5 ===\n")
        f.write(default_metrics["classification_report"])
        f.write("\n\n=== Metrics @ optimal threshold ===\n")
        f.write(f"Optimal threshold: {optimal_threshold:.4f}\n\n")
        f.write(optimal_metrics["classification_report"])

    print("Evaluation metrics:")
    for key, value in metrics.items():
        if isinstance(value, (float, int)):
            print(f"- {key}: {value:.6f}")
    print("\nClassification report:\n")
    print(f"Default threshold (0.5)\n{default_metrics['classification_report']}")
    print(f"\nOptimal threshold ({optimal_threshold:.4f})\n{optimal_metrics['classification_report']}")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained skin lesion model.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to saved .keras model.")
    parser.add_argument("--model-name", type=str, required=True, help="Name for output artifacts.")
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable test-time augmentation for evaluation predictions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainingConfig()
    evaluate_model(model_path=args.model_path, model_name=args.model_name, cfg=cfg, tta=args.tta)


if __name__ == "__main__":
    main()
