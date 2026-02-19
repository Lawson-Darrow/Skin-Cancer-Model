from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import tensorflow as tf

from .config import TrainingConfig, ensure_project_dirs
from .data_loader import create_datasets
from .model import SUPPORTED_MODELS, build_model, set_trainable_for_stage


def build_callbacks(model_name: str, cfg: TrainingConfig) -> list[tf.keras.callbacks.Callback]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = cfg.logs_dir / f"{model_name}_{timestamp}"
    checkpoint_path = cfg.models_dir / f"{model_name}_best.keras"

    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg.early_stopping_patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(log_dir)),
    ]


def binary_focal_loss(alpha: float = 0.75, gamma: float = 2.0):
    def focal_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_float = tf.cast(y_true, tf.float32)
        y_pred_clipped = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        bce = tf.keras.backend.binary_crossentropy(y_true_float, y_pred_clipped)
        p_t = y_true_float * y_pred_clipped + (1.0 - y_true_float) * (1.0 - y_pred_clipped)
        alpha_factor = y_true_float * alpha + (1.0 - y_true_float) * (1.0 - alpha)
        modulating_factor = tf.pow(1.0 - p_t, gamma)
        return alpha_factor * modulating_factor * bce

    return focal_loss


def compile_binary_model(
    model: tf.keras.Model,
    learning_rate: float | tf.keras.optimizers.schedules.LearningRateSchedule,
    focal_alpha: float,
    focal_gamma: float,
) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=binary_focal_loss(alpha=focal_alpha, gamma=focal_gamma),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )


def train_model(
    model_name: str,
    cfg: TrainingConfig,
    resume_from: Path | None = None,
    start_stage: int = 1,
) -> None:
    ensure_project_dirs(cfg)
    tf.keras.utils.set_random_seed(cfg.random_seed)

    train_ds, val_ds, _test_ds, split_df, metadata_dim = create_datasets(cfg, model_name=model_name)
    split_path = cfg.processed_data_dir / "splits.csv"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(split_path, index=False)

    model, base_model = build_model(
        model_name=model_name,
        image_size=cfg.image_size,
        dropout_rate=cfg.dropout_rate,
        use_metadata=cfg.use_metadata,
        metadata_dim=metadata_dim,
    )
    if resume_from is not None:
        if not resume_from.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_from}")
        model.load_weights(resume_from)
        print(f"Loaded weights from: {resume_from}")

    callbacks = build_callbacks(model_name=model_name, cfg=cfg)

    history_stage1: dict[str, list[float]] = {}
    history_stage2: dict[str, list[float]] = {}

    if start_stage <= 1:
        # Stage 1: train only classification head.
        set_trainable_for_stage(base_model, stage=1)
        compile_binary_model(
            model,
            learning_rate=cfg.stage1_lr,
            focal_alpha=cfg.focal_alpha,
            focal_gamma=cfg.focal_gamma,
        )
        stage1_callbacks = callbacks.copy()
        if cfg.stage1_warmup_epochs > 0:
            target_lr = cfg.stage1_lr
            start_lr = cfg.stage1_warmup_start_lr

            def warmup_schedule(epoch: int, _lr: float) -> float:
                if epoch >= cfg.stage1_warmup_epochs:
                    return target_lr
                progress = (epoch + 1) / float(cfg.stage1_warmup_epochs)
                return start_lr + (target_lr - start_lr) * progress

            stage1_callbacks.append(tf.keras.callbacks.LearningRateScheduler(warmup_schedule))

        stage1_history_obj = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.stage1_epochs,
            callbacks=stage1_callbacks,
            verbose=1,
        )
        history_stage1 = stage1_history_obj.history

    if start_stage <= 2:
        # Stage 2: fine-tune top portion of backbone.
        set_trainable_for_stage(
            base_model,
            stage=2,
            unfreeze_top_fraction=cfg.unfreeze_top_fraction,
        )
        steps_per_epoch = int(tf.data.experimental.cardinality(train_ds).numpy())
        decay_steps = max(1, steps_per_epoch * cfg.stage2_epochs)
        stage2_schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=cfg.stage2_lr,
            decay_steps=decay_steps,
            alpha=cfg.cosine_decay_alpha,
        )
        compile_binary_model(
            model,
            learning_rate=stage2_schedule,
            focal_alpha=cfg.focal_alpha,
            focal_gamma=cfg.focal_gamma,
        )
        stage2_history_obj = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.stage2_epochs,
            callbacks=callbacks,
            verbose=1,
        )
        history_stage2 = stage2_history_obj.history

    final_model_path = cfg.models_dir / f"{model_name}_final.keras"
    model.save(final_model_path)

    history = {
        "stage1": history_stage1,
        "stage2": history_stage2,
    }
    with (cfg.models_dir / f"{model_name}_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Training complete. Best checkpoint: {cfg.models_dir / f'{model_name}_best.keras'}")
    print(f"Final model: {final_model_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train binary skin lesion classifier.")
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        choices=list(SUPPORTED_MODELS),
        help="Backbone to train.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional checkpoint weights path to resume from.",
    )
    parser.add_argument(
        "--start-stage",
        type=int,
        choices=[1, 2],
        default=1,
        help="Training stage to start from (1=head training, 2=fine-tuning).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainingConfig()
    train_model(
        model_name=args.model_name,
        cfg=cfg,
        resume_from=args.resume_from,
        start_stage=args.start_stage,
    )


if __name__ == "__main__":
    main()
