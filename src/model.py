from __future__ import annotations

import tensorflow as tf


SUPPORTED_MODELS = ("efficientnetb0", "efficientnetv2s", "mobilenetv2")


def _build_binary_head(
    base_model: tf.keras.Model,
    input_shape: tuple[int, int, int],
    dropout_rate: float,
    use_metadata: bool = False,
    metadata_dim: int = 0,
) -> tf.keras.Model:
    image_input = tf.keras.Input(shape=input_shape, name="image_input")
    x = base_model(image_input, training=False)
    channels = int(x.shape[-1])
    se = tf.keras.layers.GlobalAveragePooling2D(name="se_squeeze")(x)
    se = tf.keras.layers.Dense(max(channels // 8, 1), activation="relu", name="se_dense_1")(se)
    se = tf.keras.layers.Dense(channels, activation="sigmoid", name="se_dense_2")(se)
    se = tf.keras.layers.Reshape((1, 1, channels), name="se_reshape")(se)
    x = tf.keras.layers.Multiply(name="se_scale")([x, se])
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    inputs: tf.keras.layers.Input | list[tf.keras.layers.Input] = image_input
    if use_metadata:
        if metadata_dim <= 0:
            raise ValueError("metadata_dim must be > 0 when use_metadata=True")
        meta_input = tf.keras.Input(shape=(metadata_dim,), name="meta_input")
        meta_x = tf.keras.layers.Dense(32, activation="relu", name="meta_dense_1")(meta_input)
        meta_x = tf.keras.layers.Dense(16, activation="relu", name="meta_dense_2")(meta_x)
        x = tf.keras.layers.Concatenate(name="image_meta_concat")([x, meta_x])
        inputs = [image_input, meta_input]
    x = tf.keras.layers.Dense(256, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="head_batchnorm")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="binary_output")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=f"{base_model.name}_binary")


def build_backbone(model_name: str, input_shape: tuple[int, int, int]) -> tf.keras.Model:
    model_name = model_name.lower()
    if model_name == "efficientnetb0":
        return tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    if model_name == "mobilenetv2":
        return tf.keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    if model_name == "efficientnetv2s":
        return tf.keras.applications.EfficientNetV2S(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    raise ValueError(f"Unsupported model: {model_name}. Expected one of: {SUPPORTED_MODELS}")


def build_model(
    model_name: str,
    image_size: int = 224,
    dropout_rate: float = 0.4,
    use_metadata: bool = False,
    metadata_dim: int = 0,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    input_shape = (image_size, image_size, 3)
    base_model = build_backbone(model_name=model_name, input_shape=input_shape)
    model = _build_binary_head(
        base_model=base_model,
        input_shape=input_shape,
        dropout_rate=dropout_rate,
        use_metadata=use_metadata,
        metadata_dim=metadata_dim,
    )
    return model, base_model


def set_trainable_for_stage(
    base_model: tf.keras.Model,
    stage: int,
    unfreeze_top_fraction: float = 0.3,
) -> None:
    if stage == 1:
        base_model.trainable = False
        return

    if stage != 2:
        raise ValueError("stage must be 1 or 2")

    base_model.trainable = True
    total_layers = len(base_model.layers)
    unfreeze_start = int(total_layers * (1.0 - unfreeze_top_fraction))
    for idx, layer in enumerate(base_model.layers):
        layer.trainable = idx >= unfreeze_start
