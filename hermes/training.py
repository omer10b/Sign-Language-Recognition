"""Train the classification head, then fine-tune the EfficientNet backbone."""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np
from keras import layers
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

from .config import (
    CLASS_NAMES_PATH,
    DATASET_PATH,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_LAYERS,
    FINE_TUNE_LEARNING_RATE,
    HEAD_EPOCHS,
    HEAD_LEARNING_RATE,
    MODEL_PATH,
    OUTPUT_DIRECTORY,
    SPLIT_MANIFEST_PATH,
    TRAINING_HISTORY_PATH,
    WEIGHTS_PATH,
)
from .data import create_dataloaders, discover_class_names_from_dataset, load_split_manifest
from .model import compile_model, create_model, create_transforms
from .reports import combine_training_histories, evaluate_dataset, plot_training_history

logger = logging.getLogger(__name__)


class EpochMetricsLogger(keras.callbacks.Callback):
    """Log training and validation accuracy and loss after each epoch."""

    def on_epoch_end(self, epoch, logs=None):
        """Emit a single structured message for a completed epoch."""
        logs = logs or {}
        logger.info(
            "Epoch %d | train accuracy %.2f%%, loss %.4f | validation accuracy %.2f%%, loss %.4f",
            epoch + 1,
            100 * logs.get("accuracy", float("nan")),
            logs.get("loss", float("nan")),
            100 * logs.get("val_accuracy", float("nan")),
            logs.get("val_loss", float("nan")),
        )


def create_training_tools(
    model,
    learning_rate,
    weight_decay,
    checkpoint_path=MODEL_PATH,
    prefix="HERMES",
):
    """
    Compile the model for a training stage and create all of its callbacks.
    Parameters: model, learning_rate, weight_decay, checkpoint_path, prefix
    Returns: list: callbacks
    """

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    compile_model(
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )

    # The epoch number is part of the filename,
    # so no checkpoint is overwritten.
    every_epoch_weights_path = checkpoint_path.parent / f"{prefix}_epoch_{{epoch:02d}}.weights.h5"

    callbacks = [
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=every_epoch_weights_path,
            save_weights_only=True,
            save_best_only=False,
            save_freq="epoch",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.25,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        EpochMetricsLogger(),
        keras.callbacks.TerminateOnNaN(),
    ]

    return callbacks


def unfreeze_for_fine_tuning(base_model, num_layers):
    """
    Unfreeze the last `num_layers` layers of the backbone for fine-tuning.
    BatchNormalization layers stay frozen so their pretrained running
    statistics are not disturbed by a much smaller, task-specific dataset.
    Parameters: base_model, num_layers
    Returns: None
    """

    base_model.trainable = True
    freeze_until = max(len(base_model.layers) - num_layers, 0)

    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    for layer in base_model.layers[freeze_until:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def train(*, dataset_path=DATASET_PATH, output_dir=OUTPUT_DIRECTORY):
    """Train and validate in a temporary directory before replacing saved artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hermes-train-", dir=output_dir) as staging:
        staging_dir = Path(staging)
        train_classifier(dataset_path, staging_dir)
        for artifact in staging_dir.iterdir():
            artifact.replace(output_dir / artifact.name)
    logger.info("Saved training checkpoints, labels, and diagnostics to %s", output_dir)


def train_classifier(dataset_path, output_dir):
    """Run both training stages and write their outputs in the selected directory."""
    class_names = discover_class_names_from_dataset(dataset_path)
    num_classes = len(class_names)
    logger.info("Training on %d classes: %s", num_classes, ", ".join(class_names))

    manifest_path = output_dir / SPLIT_MANIFEST_PATH.name
    model_path = output_dir / MODEL_PATH.name
    train_ds, val_ds, _ = create_dataloaders(
        class_names,
        force_recreate_split=True,
        dataset_path=dataset_path,
        manifest_path=manifest_path,
    )
    train_transform = create_transforms()
    model, base_model = create_model(train_transform, num_classes)
    if logger.isEnabledFor(logging.DEBUG):
        model.summary(print_fn=logger.debug)

    # ---------------------------------------------------
    # Weight each class inversely to how often it appears in the training split.
    # ---------------------------------------------------
    manifest = load_split_manifest(class_names, manifest_path)
    train_labels = manifest.loc[manifest["split"] == "train", "label"].to_numpy()
    class_weight_values = compute_class_weight(
        class_weight="balanced", classes=np.arange(num_classes), y=train_labels
    )
    class_weight = {label: weight for label, weight in enumerate(class_weight_values)}

    logger.info("Starting head training with a frozen backbone")
    head_callbacks = create_training_tools(
        model,
        learning_rate=HEAD_LEARNING_RATE,
        weight_decay=1e-4,
        checkpoint_path=model_path,
        prefix="HERMES_head",
    )
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        callbacks=head_callbacks,
        class_weight=class_weight,
        shuffle=False,
        verbose=0,
    )
    validate_training_history(history_head)

    logger.info("Starting fine-tuning for the final %d backbone layers", FINE_TUNE_LAYERS)
    unfreeze_for_fine_tuning(base_model, FINE_TUNE_LAYERS)
    fine_tune_callbacks = create_training_tools(
        model,
        learning_rate=FINE_TUNE_LEARNING_RATE,
        weight_decay=1e-5,
        checkpoint_path=model_path,
        prefix="HERMES_finetune",
    )
    fine_tune_start_epoch = history_head.epoch[-1] + 1
    total_epochs = fine_tune_start_epoch + FINE_TUNE_EPOCHS
    history_fine_tune = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=fine_tune_start_epoch,
        callbacks=fine_tune_callbacks,
        class_weight=class_weight,
        shuffle=False,
        verbose=0,
    )
    validate_training_history(history_fine_tune)

    model.save(model_path)
    model.save_weights(output_dir / WEIGHTS_PATH.name)

    labels_path = output_dir / CLASS_NAMES_PATH.name
    labels_path.write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    history_table = combine_training_histories(
        [
            ("head", history_head),
            ("fine_tuning", history_fine_tune),
        ]
    )
    history_table.to_csv(output_dir / TRAINING_HISTORY_PATH.name, index=False)

    # Validation is used for model selection and training diagnostics.
    # The untouched test split is evaluated only by the `evaluate` command.
    # show=False: graphs are saved to disk here, and only ever displayed on
    # screen by the separate `graphs` command.
    plot_training_history(history_table, output_dir=output_dir)
    evaluate_dataset(model, val_ds, "validation", class_names, output_dir=output_dir)


def validate_training_history(history):
    """Stop before publishing artifacts if an epoch produced invalid losses."""
    train_loss = history.history.get("loss", [])
    validation_loss = history.history.get("val_loss", [])
    if (
        not train_loss
        or not validation_loss
        or not np.isfinite(train_loss).all()
        or not np.isfinite(validation_loss).all()
    ):
        raise RuntimeError("Training did not produce finite train and validation losses.")
