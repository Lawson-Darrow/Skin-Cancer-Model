from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .config import CLASS_TO_BINARY, TrainingConfig

SEX_VOCAB = ("female", "male", "unknown")
SITE_VOCAB = (
    "anterior torso",
    "head/neck",
    "lower extremity",
    "oral/genital",
    "palms/soles",
    "posterior torso",
    "upper extremity",
    "unknown",
)


class RandomCutout(tf.keras.layers.Layer):
    """Apply a random rectangular cutout on each training image."""

    def __init__(self, max_mask_fraction: float = 0.2, fill_value: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.max_mask_fraction = max_mask_fraction
        self.fill_value = fill_value

    def _cutout_one(self, image: tf.Tensor) -> tf.Tensor:
        shape = tf.shape(image)
        height = shape[0]
        width = shape[1]
        channels = shape[2]

        max_mask_h = tf.maximum(1, tf.cast(tf.cast(height, tf.float32) * self.max_mask_fraction, tf.int32))
        max_mask_w = tf.maximum(1, tf.cast(tf.cast(width, tf.float32) * self.max_mask_fraction, tf.int32))
        mask_h = tf.random.uniform([], minval=1, maxval=max_mask_h + 1, dtype=tf.int32)
        mask_w = tf.random.uniform([], minval=1, maxval=max_mask_w + 1, dtype=tf.int32)

        center_y = tf.random.uniform([], minval=0, maxval=height, dtype=tf.int32)
        center_x = tf.random.uniform([], minval=0, maxval=width, dtype=tf.int32)

        y1 = tf.clip_by_value(center_y - (mask_h // 2), 0, height)
        y2 = tf.clip_by_value(y1 + mask_h, 0, height)
        x1 = tf.clip_by_value(center_x - (mask_w // 2), 0, width)
        x2 = tf.clip_by_value(x1 + mask_w, 0, width)

        cutout_mask = tf.ones((y2 - y1, x2 - x1, channels), dtype=image.dtype) * self.fill_value
        top = image[:y1, :, :]
        middle = tf.concat([image[y1:y2, :x1, :], cutout_mask, image[y1:y2, x2:, :]], axis=1)
        bottom = image[y2:, :, :]
        return tf.concat([top, middle, bottom], axis=0)

    def call(self, images: tf.Tensor, training: bool = False) -> tf.Tensor:
        if not training:
            return images
        rank = images.shape.rank
        if rank == 3:
            return self._cutout_one(images)
        if rank == 4:
            return tf.map_fn(self._cutout_one, images)
        raise ValueError(f"RandomCutout expected rank 3 or 4 input, got rank={rank}")


def find_metadata_file(raw_data_dir: Path, candidates: Iterable[str]) -> Path:
    for filename in candidates:
        candidate = raw_data_dir / filename
        if candidate.exists():
            return candidate

    all_csv = sorted(raw_data_dir.rglob("*.csv"))
    if not all_csv:
        raise FileNotFoundError(
            f"No metadata CSV found under {raw_data_dir}. "
            "Expected HAM10000 metadata (e.g., HAM10000_metadata.csv)."
        )
    return all_csv[0]


def _build_image_index(raw_data_dir: Path) -> dict[str, str]:
    """Build a fast lookup from image_id -> absolute image path."""
    index: dict[str, str] = {}
    for extension in ("*.jpg", "*.jpeg", "*.png"):
        for image_path in raw_data_dir.rglob(extension):
            index[image_path.stem] = str(image_path)
    return index


def load_metadata_with_binary_labels(cfg: TrainingConfig) -> pd.DataFrame:
    metadata_path = find_metadata_file(cfg.raw_data_dir, cfg.metadata_candidates)
    df = pd.read_csv(metadata_path)

    # Support two common HAM10000 metadata formats:
    # 1) Kaggle-style columns: image_id, dx
    # 2) ISIC CLI export columns: isic_id, diagnosis_1, diagnosis_3, ...
    if {"image_id", "dx"}.issubset(df.columns):
        df = df[df["dx"].isin(CLASS_TO_BINARY.keys())].copy()
        if df.empty:
            raise ValueError("No HAM10000 lesion classes matched expected labels.")
        df["label"] = df["dx"].map(CLASS_TO_BINARY).astype(np.int32)
    elif {"isic_id", "diagnosis_1"}.issubset(df.columns):
        df = df.copy()
        df["image_id"] = df["isic_id"]
        diagnosis = df["diagnosis_1"].fillna("").str.strip().str.lower()
        mapping = {"benign": 0, "malignant": 1}
        df["label"] = diagnosis.map(mapping)
        df = df[df["label"].notna()].copy()
        if df.empty:
            raise ValueError(
                "No rows with diagnosis_1 in {Benign, Malignant} found in metadata."
            )
        df["label"] = df["label"].astype(np.int32)
    else:
        raise ValueError(
            "Metadata file does not match supported HAM10000 formats. "
            "Expected either {image_id, dx} or {isic_id, diagnosis_1} columns."
        )

    image_index = _build_image_index(cfg.raw_data_dir)
    df["image_path"] = df["image_id"].map(image_index)
    df = df[df["image_path"].notna()].copy()
    if df.empty:
        raise ValueError(
            f"No image files found for metadata entries under {cfg.raw_data_dir}. "
            "Ensure HAM10000 image files are present."
        )
    df["image_path"] = df["image_path"].astype(str)

    return df.reset_index(drop=True)


def stratified_split(
    df: pd.DataFrame,
    cfg: TrainingConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    group_col = "lesion_id" if "lesion_id" in df.columns else "image_id"
    grouped = (
        df.groupby(group_col, as_index=False)
        .agg(label=("label", "max"))
        .reset_index(drop=True)
    )

    train_groups, temp_groups = train_test_split(
        grouped,
        test_size=(1.0 - cfg.train_split),
        random_state=cfg.random_seed,
        stratify=grouped["label"],
    )
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=0.5,
        random_state=cfg.random_seed,
        stratify=temp_groups["label"],
    )

    train_ids = set(train_groups[group_col].astype(str))
    val_ids = set(val_groups[group_col].astype(str))
    test_ids = set(test_groups[group_col].astype(str))

    group_values = df[group_col].astype(str)
    train_df = df[group_values.isin(train_ids)].copy()
    val_df = df[group_values.isin(val_ids)].copy()
    test_df = df[group_values.isin(test_ids)].copy()

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def compute_binary_class_weights(labels: np.ndarray) -> dict[int, float]:
    # Kept for backward compatibility if older logs/scripts import this symbol.
    unique_classes = np.array([0, 1], dtype=np.int32)
    positives = max(1, int((labels == 1).sum()))
    negatives = max(1, int((labels == 0).sum()))
    total = positives + negatives
    return {
        0: float(total / (2.0 * negatives)),
        1: float(total / (2.0 * positives)),
    }


def oversample_minority_class(train_df: pd.DataFrame, random_seed: int) -> pd.DataFrame:
    benign_df = train_df[train_df["label"] == 0]
    malignant_df = train_df[train_df["label"] == 1]
    if benign_df.empty or malignant_df.empty:
        return train_df

    if len(malignant_df) >= len(benign_df):
        return train_df

    oversampled_malignant = malignant_df.sample(
        n=len(benign_df),
        replace=True,
        random_state=random_seed,
    )
    balanced = pd.concat([benign_df, oversampled_malignant], ignore_index=True)
    return balanced.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)


def build_augmentation_layers() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.25),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.2),
            tf.keras.layers.RandomTranslation(0.08, 0.08),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0.0, 255.0)),
            RandomCutout(max_mask_fraction=0.15),
        ],
        name="train_augmentation",
    )


def _decode_and_resize(path: tf.Tensor, label: tf.Tensor, image_size: int) -> tuple[tf.Tensor, tf.Tensor]:
    image_bytes = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image_bytes, channels=3)
    image = tf.image.resize(image, [image_size, image_size], method=tf.image.ResizeMethod.BILINEAR)
    image = tf.cast(image, tf.float32)
    return image, label


def get_preprocess_fn(model_name: str):
    model_name = model_name.lower()
    if model_name == "mobilenetv2":
        return tf.keras.applications.mobilenet_v2.preprocess_input
    if model_name in {"efficientnetb0", "efficientnetv2s"}:
        # EfficientNet in tf.keras includes rescaling internally.
        return lambda x: x
    raise ValueError(f"Unsupported model for preprocessing: {model_name}")


def _apply_model_preprocessing(
    image: tf.Tensor,
    metadata: tf.Tensor,
    label: tf.Tensor,
    preprocess_fn,
) -> tuple[dict[str, tf.Tensor], tf.Tensor]:
    image = preprocess_fn(image)
    return {"image_input": image, "meta_input": metadata}, label


def _apply_model_preprocessing_image_only(
    image: tf.Tensor,
    label: tf.Tensor,
    preprocess_fn,
) -> tuple[tf.Tensor, tf.Tensor]:
    image = preprocess_fn(image)
    return image, label


def _sample_beta_distribution(alpha: float, shape: tuple[int, ...]) -> tf.Tensor:
    gamma_1 = tf.random.gamma(shape=shape, alpha=alpha)
    gamma_2 = tf.random.gamma(shape=shape, alpha=alpha)
    return gamma_1 / (gamma_1 + gamma_2)


def _mixup_batch(features: dict[str, tf.Tensor], labels: tf.Tensor, alpha: float) -> tuple[dict[str, tf.Tensor], tf.Tensor]:
    images = features["image_input"]
    metadata = features["meta_input"]
    batch_size = tf.shape(images)[0]
    indices = tf.random.shuffle(tf.range(batch_size))
    images_shuffled = tf.gather(images, indices)
    metadata_shuffled = tf.gather(metadata, indices)
    labels_shuffled = tf.gather(labels, indices)

    lam = _sample_beta_distribution(alpha=alpha, shape=(batch_size, 1))
    lam_img = tf.reshape(lam, (batch_size, 1, 1, 1))

    mixed_images = lam_img * images + (1.0 - lam_img) * images_shuffled
    mixed_metadata = lam * metadata + (1.0 - lam) * metadata_shuffled
    mixed_labels = tf.squeeze(lam, axis=-1) * labels + (1.0 - tf.squeeze(lam, axis=-1)) * labels_shuffled
    return {"image_input": mixed_images, "meta_input": mixed_metadata}, mixed_labels


def _rand_bbox(batch_size: tf.Tensor, height: tf.Tensor, width: tf.Tensor, lam: tf.Tensor):
    cut_rat = tf.sqrt(1.0 - lam)
    cut_w = tf.cast(tf.cast(width, tf.float32) * cut_rat, tf.int32)
    cut_h = tf.cast(tf.cast(height, tf.float32) * cut_rat, tf.int32)

    cx = tf.random.uniform((batch_size,), 0, width, dtype=tf.int32)
    cy = tf.random.uniform((batch_size,), 0, height, dtype=tf.int32)

    x1 = tf.clip_by_value(cx - cut_w // 2, 0, width)
    y1 = tf.clip_by_value(cy - cut_h // 2, 0, height)
    x2 = tf.clip_by_value(cx + cut_w // 2, 0, width)
    y2 = tf.clip_by_value(cy + cut_h // 2, 0, height)
    return x1, y1, x2, y2


def _cutmix_batch(features: dict[str, tf.Tensor], labels: tf.Tensor, alpha: float) -> tuple[dict[str, tf.Tensor], tf.Tensor]:
    images = features["image_input"]
    metadata = features["meta_input"]
    batch_size = tf.shape(images)[0]
    h = tf.shape(images)[1]
    w = tf.shape(images)[2]

    indices = tf.random.shuffle(tf.range(batch_size))
    images_shuffled = tf.gather(images, indices)
    metadata_shuffled = tf.gather(metadata, indices)
    labels_shuffled = tf.gather(labels, indices)

    lam = tf.squeeze(_sample_beta_distribution(alpha=alpha, shape=(batch_size, 1)), axis=-1)
    x1, y1, x2, y2 = _rand_bbox(batch_size, h, w, lam)

    ys = tf.reshape(tf.range(h), (1, h, 1))
    xs = tf.reshape(tf.range(w), (1, 1, w))
    mask_y = (ys >= tf.reshape(y1, (-1, 1, 1))) & (ys < tf.reshape(y2, (-1, 1, 1)))
    mask_x = (xs >= tf.reshape(x1, (-1, 1, 1))) & (xs < tf.reshape(x2, (-1, 1, 1)))
    mask = tf.cast(mask_y & mask_x, images.dtype)
    mask = tf.expand_dims(mask, axis=-1)

    mixed_images = images * (1.0 - mask) + images_shuffled * mask
    area = tf.cast((x2 - x1) * (y2 - y1), tf.float32)
    lam_adjusted = 1.0 - (area / tf.cast(h * w, tf.float32))

    lam_adjusted = tf.reshape(lam_adjusted, (-1, 1))
    mixed_metadata = lam_adjusted * metadata + (1.0 - lam_adjusted) * metadata_shuffled
    mixed_labels = tf.squeeze(lam_adjusted, axis=-1) * labels + (1.0 - tf.squeeze(lam_adjusted, axis=-1)) * labels_shuffled
    return {"image_input": mixed_images, "meta_input": mixed_metadata}, mixed_labels


def _maybe_apply_mix_augment(
    features: dict[str, tf.Tensor],
    labels: tf.Tensor,
    cfg: TrainingConfig,
) -> tuple[dict[str, tf.Tensor], tf.Tensor]:
    if cfg.mixup_probability > 0.0:
        if tf.random.uniform(()) < cfg.mixup_probability:
            features, labels = _mixup_batch(features, labels, alpha=cfg.mixup_alpha)
    if cfg.cutmix_probability > 0.0:
        if tf.random.uniform(()) < cfg.cutmix_probability:
            features, labels = _cutmix_batch(features, labels, alpha=cfg.cutmix_alpha)
    return features, labels


def _normalize_metadata(df: pd.DataFrame, age_fill_value: float | None = None) -> tuple[np.ndarray, float]:
    work = df.copy()
    if age_fill_value is None:
        age_fill_value = float(work["age_approx"].dropna().astype(float).median())
        if np.isnan(age_fill_value):
            age_fill_value = 50.0

    age = pd.to_numeric(work["age_approx"], errors="coerce").fillna(age_fill_value).astype(np.float32)
    age_norm = np.clip(age.values / 100.0, 0.0, 1.0)

    sex = work["sex"].fillna("unknown").astype(str).str.strip().str.lower()
    sex = np.where(np.isin(sex, SEX_VOCAB), sex, "unknown")
    sex_onehot = np.stack([(sex == s).astype(np.float32) for s in SEX_VOCAB], axis=1)

    site = work["anatom_site_general"].fillna("unknown").astype(str).str.strip().str.lower()
    site = np.where(np.isin(site, SITE_VOCAB), site, "unknown")
    site_onehot = np.stack([(site == s).astype(np.float32) for s in SITE_VOCAB], axis=1)

    metadata = np.concatenate([age_norm.reshape(-1, 1), sex_onehot, site_onehot], axis=1).astype(np.float32)
    return metadata, float(age_fill_value)


def build_metadata_features(df: pd.DataFrame, age_fill_value: float | None = None) -> tuple[np.ndarray, float]:
    """Public helper to generate normalized metadata vectors."""
    return _normalize_metadata(df, age_fill_value=age_fill_value)


def build_tf_dataset(
    paths: np.ndarray,
    labels: np.ndarray,
    metadata: np.ndarray | None,
    cfg: TrainingConfig,
    model_name: str,
    training: bool,
    augmentation: tf.keras.Model | None = None,
    image_transform=None,
) -> tf.data.Dataset:
    preprocess_fn = get_preprocess_fn(model_name)
    if metadata is not None:
        ds = tf.data.Dataset.from_tensor_slices((paths, metadata, labels))
    else:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(paths), seed=cfg.random_seed, reshuffle_each_iteration=True)

    if metadata is not None:
        ds = ds.map(
            lambda p, m, y: (_decode_and_resize(p, y, cfg.image_size)[0], m, y),
            num_parallel_calls=1,
        )
    else:
        ds = ds.map(
            lambda p, y: _decode_and_resize(p, y, cfg.image_size),
            num_parallel_calls=1,
        )

    if image_transform is not None:
        if metadata is not None:
            ds = ds.map(
                lambda x, m, y: (image_transform(x), m, y),
                num_parallel_calls=1,
            )
        else:
            ds = ds.map(
                lambda x, y: (image_transform(x), y),
                num_parallel_calls=1,
            )

    if training and augmentation is not None:
        if metadata is not None:
            ds = ds.map(
                lambda x, m, y: (augmentation(x, training=True), m, y),
                num_parallel_calls=1,
            )
        else:
            ds = ds.map(
                lambda x, y: (augmentation(x, training=True), y),
                num_parallel_calls=1,
            )

    if metadata is not None:
        ds = ds.map(
            lambda x, m, y: _apply_model_preprocessing(x, m, y, preprocess_fn),
            num_parallel_calls=1,
        )
        ds = ds.batch(cfg.batch_size)
        if training and (cfg.mixup_probability > 0.0 or cfg.cutmix_probability > 0.0):
            ds = ds.map(lambda f, y: _maybe_apply_mix_augment(f, y, cfg), num_parallel_calls=1)
    else:
        ds = ds.map(
            lambda x, y: _apply_model_preprocessing_image_only(x, y, preprocess_fn),
            num_parallel_calls=1,
        )
        ds = ds.batch(cfg.batch_size)
    ds = ds.prefetch(1)
    return ds


def create_datasets(
    cfg: TrainingConfig,
    model_name: str,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, pd.DataFrame, int]:
    df = load_metadata_with_binary_labels(cfg)
    train_df, val_df, test_df = stratified_split(df, cfg)
    train_balanced_df = oversample_minority_class(train_df, random_seed=cfg.random_seed)
    train_meta, age_fill_value = _normalize_metadata(train_balanced_df)
    val_meta, _ = _normalize_metadata(val_df, age_fill_value=age_fill_value)
    test_meta, _ = _normalize_metadata(test_df, age_fill_value=age_fill_value)
    metadata_dim = int(train_meta.shape[1])

    augmentation = build_augmentation_layers()

    train_ds = build_tf_dataset(
        train_balanced_df["image_path"].values,
        train_balanced_df["label"].values.astype(np.float32),
        train_meta if cfg.use_metadata else None,
        cfg=cfg,
        model_name=model_name,
        training=True,
        augmentation=augmentation,
    )
    val_ds = build_tf_dataset(
        val_df["image_path"].values,
        val_df["label"].values.astype(np.float32),
        val_meta if cfg.use_metadata else None,
        cfg=cfg,
        model_name=model_name,
        training=False,
    )
    test_ds = build_tf_dataset(
        test_df["image_path"].values,
        test_df["label"].values.astype(np.float32),
        test_meta if cfg.use_metadata else None,
        cfg=cfg,
        model_name=model_name,
        training=False,
    )

    split_df = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    return train_ds, val_ds, test_ds, split_df, metadata_dim
