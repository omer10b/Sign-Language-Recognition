"""EfficientNetV2B2 architecture, augmentation, and checkpoint loading."""

import logging

import keras
from keras import layers

from .config import HEAD_CHECKPOINT_PATH, IMAGE_HEIGHT, IMAGE_WIDTH, SEED

logger = logging.getLogger(__name__)


@keras.saving.register_keras_serializable(package="hermes")
class RandomShear(layers.RandomShear):
    """Save symmetric shear factors in a form Keras can deserialize."""

    def get_config(self):
        """Store symmetric ranges as scalar arguments accepted by RandomShear."""
        config = super().get_config()
        for key in ("x_factor", "y_factor"):
            lower, upper = config[key]
            if lower == -upper:
                config[key] = upper
        return config


def create_transforms():
    """
    Create a pipeline containing 12 moderate augmentations.
    Parameters: None
    Returns: keras.Sequential
    """

    augmentations = [
        # Switch between right-handed and left-handed signing.
        layers.RandomFlip(
            mode="horizontal",
            seed=SEED + 1,
        ),
        # Rotate by up to approximately 14 degrees.
        layers.RandomRotation(
            factor=0.04,
            fill_mode="reflect",
            seed=SEED + 2,
        ),
        # Simulate moderate hand position changes.
        layers.RandomTranslation(
            height_factor=0.08,
            width_factor=0.08,
            fill_mode="reflect",
            seed=SEED + 3,
        ),
        # Simulate moderate changes in distance from the camera.
        layers.RandomZoom(
            height_factor=0.12,
            width_factor=0.12,
            fill_mode="reflect",
            seed=SEED + 4,
        ),
        # Simulate different contrast conditions.
        layers.RandomContrast(
            factor=0.20,
            value_range=(0, 255),
            seed=SEED + 5,
        ),
        # Simulate brighter and darker environments.
        layers.RandomBrightness(
            factor=0.15,
            value_range=(0, 255),
            seed=SEED + 6,
        ),
        # Apply moderate saturation changes.
        layers.RandomSaturation(
            factor=(0.35, 0.65),
            value_range=(0, 255),
            seed=SEED + 7,
        ),
        # Simulate small lighting color changes.
        layers.RandomHue(
            factor=0.05,
            value_range=(0, 255),
            seed=SEED + 8,
        ),
        # Apply moderate sharpness changes.
        layers.RandomSharpness(
            factor=(0.35, 0.65),
            value_range=(0, 255),
            seed=SEED + 9,
        ),
        # Occasionally apply a small perspective transformation.
        layers.RandomPerspective(
            factor=0.20,
            scale=0.08,
            interpolation="bilinear",
            seed=SEED + 10,
        ),
        # Apply a small horizontal and vertical shear.
        RandomShear(
            x_factor=0.05,
            y_factor=0.03,
            interpolation="bilinear",
            fill_mode="reflect",
            seed=SEED + 11,
        ),
        # Occasionally simulate a slightly blurred camera.
        layers.RandomGaussianBlur(
            factor=0.20,
            kernel_size=3,
            sigma=(0.30, 1.00),
            value_range=(0, 255),
            seed=SEED + 12,
        ),
    ]

    train_transform = keras.Sequential(
        augmentations,
        name="augmentation_pipeline",
    )

    return train_transform


def create_model(train_transform, num_classes, *, backbone_weights="imagenet"):
    """
    Create the EfficientNetV2B2 sign-language recognition model.
    Parameters: train_transform, num_classes, backbone_weights
    Returns: tuple: model, base_model
    """

    if num_classes < 1:
        raise ValueError("The classifier requires at least one class.")
    logger.debug("Initializing EfficientNetV2B2 with %d labels", num_classes)

    # During training, load EfficientNetV2B2 pretrained on ImageNet without its original
    # classification head. include_preprocessing=True means the backbone
    # rescales/normalizes pixels internally - no manual /255 needed anywhere.
    base_model = keras.applications.EfficientNetV2B2(
        input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        include_top=False,
        weights=backbone_weights,
        include_preprocessing=True,
    )

    # Freeze the backbone for Stage 1 (head-only training).
    base_model.trainable = False

    inputs = keras.Input(shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3), name="image")

    # Apply the augmentation pipeline (disabled automatically at inference time).
    x = train_transform(inputs)

    # training=False keeps the backbone's BatchNorm running stats from
    # ImageNet, instead of adapting them to our much smaller dataset.
    x = base_model(x, training=False)

    # Randomly zero out entire feature channels - regularizes the backbone's output.
    x = layers.SpatialDropout2D(0.10, name="spatial_dropout")(x)

    average_features = layers.GlobalAveragePooling2D(name="average_features")(x)
    maximum_features = layers.GlobalMaxPooling2D(name="maximum_features")(x)

    x = layers.Concatenate(name="combined_features")([average_features, maximum_features])

    x = layers.BatchNormalization(name="head_batch_norm_1")(x)
    x = layers.Dropout(0.35, name="head_dropout_1")(x)

    # use_bias=False because the following BatchNormalization has its own bias.
    x = layers.Dense(
        512, use_bias=False, kernel_regularizer=keras.regularizers.l2(1e-4), name="sign_features"
    )(x)

    x = layers.BatchNormalization(name="head_batch_norm_2")(x)
    x = layers.Activation("swish", name="sign_features_activation")(x)
    x = layers.Dropout(0.40, name="head_dropout_2")(x)

    # dtype="float32" keeps the softmax numerically stable under mixed precision.
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(
        x
    )

    model = keras.Model(inputs=inputs, outputs=outputs, name="HERMES_EfficientNetV2B2")

    return model, base_model


def compile_model(model, learning_rate, weight_decay):
    """
    Compile the model with loss, optimizer, and metrics.
    Parameters: model, learning_rate, weight_decay
    Returns: None
    """

    # XLA is disabled because advanced random image transformations (especially
    # perspective and elastic transforms) are not XLA-compatible on every
    # TensorFlow/Windows setup.
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=learning_rate, weight_decay=weight_decay, clipnorm=1.0
        ),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(
                k=min(3, model.output_shape[-1]), name="top3_accuracy"
            ),
        ],
        jit_compile=False,
        steps_per_execution=8,
    )


def load_head_checkpoint(num_classes, path=HEAD_CHECKPOINT_PATH):
    """Restore all classifier weights locally from a head or fine-tuned checkpoint."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint: {path}. "
            "Extract the supplied model assets into output/ or run the train command."
        )

    model, _ = create_model(create_transforms(), num_classes, backbone_weights=None)
    logger.info("Loading checkpoint from %s", path)
    model.load_weights(path)
    return model
