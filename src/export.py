from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import TrainingConfig, ensure_project_dirs
from .data_loader import _apply_imagenet_normalization, _decode_and_resize


def _load_test_split(cfg: TrainingConfig) -> pd.DataFrame:
    split_path = cfg.processed_data_dir / "splits.csv"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found at {split_path}. Run training first."
        )
    split_df = pd.read_csv(split_path)
    test_df = split_df[split_df["split"] == "test"].copy()
    if test_df.empty:
        raise ValueError("No test rows found in splits.csv for TFLite validation.")
    return test_df


def _representative_dataset(
    paths: np.ndarray,
    labels: np.ndarray,
    image_size: int,
    max_samples: int = 200,
):
    del labels  # labels are not used by representative generator
    sample_paths = paths[:max_samples]
    for path in sample_paths:
        tensor_path = tf.convert_to_tensor(path)
        image, _ = _decode_and_resize(tensor_path, tf.constant(0.0), image_size)
        image, _ = _apply_imagenet_normalization(image, tf.constant(0.0))
        image = tf.expand_dims(image, axis=0)
        yield [image]


def _run_tflite_inference(interpreter: tf.lite.Interpreter, x: np.ndarray) -> np.ndarray:
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_tensor = x.astype(np.float32)
    if input_details["dtype"] != np.float32:
        scale, zero_point = input_details["quantization"]
        if scale == 0:
            scale = 1.0
        input_tensor = np.round(input_tensor / scale + zero_point).astype(input_details["dtype"])

    interpreter.set_tensor(input_details["index"], input_tensor)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])

    if output_details["dtype"] != np.float32:
        scale, zero_point = output_details["quantization"]
        if scale == 0:
            scale = 1.0
        output = (output.astype(np.float32) - zero_point) * scale
    return output


def _validate_tflite_accuracy(
    tflite_path: Path,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> float:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    preds = []
    for i in range(len(x_test)):
        x = np.expand_dims(x_test[i], axis=0)
        y_prob = _run_tflite_inference(interpreter, x).ravel()[0]
        preds.append(1 if y_prob >= 0.5 else 0)
    preds = np.array(preds, dtype=np.int32)
    return float((preds == y_test).mean())


def export_tflite(model_path: Path, model_name: str, cfg: TrainingConfig) -> None:
    ensure_project_dirs(cfg)
    model = tf.keras.models.load_model(model_path)
    test_df = _load_test_split(cfg)

    # Build normalized test arrays for validation.
    images = []
    labels = test_df["label"].values.astype(np.int32)
    for image_path in test_df["image_path"].values:
        image, _ = _decode_and_resize(
            tf.convert_to_tensor(image_path),
            tf.constant(0.0),
            cfg.image_size,
        )
        image, _ = _apply_imagenet_normalization(image, tf.constant(0.0))
        images.append(image.numpy())
    x_test = np.asarray(images, dtype=np.float32)

    keras_prob = model.predict(x_test, verbose=0).ravel()
    keras_pred = (keras_prob >= 0.5).astype(np.int32)
    keras_acc = float((keras_pred == labels).mean())

    model_dir = cfg.models_dir
    fp32_path = model_dir / f"{model_name}_fp32.tflite"
    int8_path = model_dir / f"{model_name}_int8.tflite"

    # FP32 conversion
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    fp32_tflite_model = converter.convert()
    fp32_path.write_bytes(fp32_tflite_model)

    # INT8 conversion
    converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_int8.representative_dataset = lambda: _representative_dataset(
        test_df["image_path"].values,
        labels,
        cfg.image_size,
        max_samples=200,
    )
    converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_int8.inference_input_type = tf.int8
    converter_int8.inference_output_type = tf.int8
    int8_tflite_model = converter_int8.convert()
    int8_path.write_bytes(int8_tflite_model)

    fp32_acc = _validate_tflite_accuracy(fp32_path, x_test, labels)
    int8_acc = _validate_tflite_accuracy(int8_path, x_test, labels)

    export_metrics = {
        "keras_accuracy": keras_acc,
        "fp32_tflite_accuracy": fp32_acc,
        "int8_tflite_accuracy": int8_acc,
        "fp32_tflite_size_mb": fp32_path.stat().st_size / (1024 * 1024),
        "int8_tflite_size_mb": int8_path.stat().st_size / (1024 * 1024),
    }
    with (model_dir / f"{model_name}_tflite_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(export_metrics, f, indent=2)

    print(f"Export complete: {fp32_path}")
    print(f"Export complete: {int8_path}")
    print("Validation metrics:")
    for key, value in export_metrics.items():
        print(f"- {key}: {value:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Keras model to TFLite.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to .keras model file.")
    parser.add_argument("--model-name", type=str, required=True, help="Name prefix for TFLite artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainingConfig()
    export_tflite(model_path=args.model_path, model_name=args.model_name, cfg=cfg)


if __name__ == "__main__":
    main()
