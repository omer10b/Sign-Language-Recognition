"""Train the classification head, then fine-tune the EfficientNet backbone."""

import json

import keras
import numpy as np
import pandas as pd
from keras import layers
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

from .config import (
    CLASS_NAMES_PATH,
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
from .data import create_dataloaders, discover_class_names_from_dataset
from .model import compile_model, create_model, create_transforms
from .reports import combine_training_histories, evaluate_dataset, plot_training_history


class EpochMetricsPrinter(keras.callbacks.Callback):
    """
    Print training and validation accuracy and loss after every epoch.
    """

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        train_accuracy = logs.get("accuracy", 0.0) * 100
        validation_accuracy = logs.get("val_accuracy", 0.0) * 100

        train_loss = logs.get("loss", 0.0)
        validation_loss = logs.get("val_loss", 0.0)

        print(
            f"\nEpoch {epoch + 1} results:"
            f"\nTrain accuracy:      {train_accuracy:.2f}%"
            f"\nTrain loss:          {train_loss:.4f}"
            f"\nValidation accuracy: {validation_accuracy:.2f}%"
            f"\nValidation loss:     {validation_loss:.4f}\n"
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

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    compile_model(
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )

    # The epoch number is part of the filename,
    # so no checkpoint is overwritten.
    every_epoch_weights_path = OUTPUT_DIRECTORY / f"{prefix}_epoch_{{epoch:02d}}.weights.h5"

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
        EpochMetricsPrinter(),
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


def train():
    """
    Runs the full training pipeline: build data + model, Stage 1 (head-only),
    Stage 2 (fine-tuning), then saves the final model, weights, and class names.
    Parameters: None
    Returns: None
    """

    # Classes come from the dataset's own folder structure - add/remove a
    # sign by adding/removing a folder under DATASET_PATH, nothing else.
    class_names = discover_class_names_from_dataset()
    num_classes = len(class_names)
    print(f"Using {num_classes} classes: {', '.join(class_names)}")

    train_ds, val_ds, _ = create_dataloaders(class_names, force_recreate_split=True)
    train_transform = create_transforms()
    model, base_model = create_model(train_transform, num_classes)
    model.summary()

    # ---------------------------------------------------
    # Weight each class inversely to how often it appears in the training split.
    # ---------------------------------------------------
    manifest = pd.read_csv(SPLIT_MANIFEST_PATH)
    train_labels = manifest.loc[manifest["split"] == "train", "label"].to_numpy()
    class_weight_values = compute_class_weight(
        class_weight="balanced", classes=np.arange(num_classes), y=train_labels
    )
    class_weight = {label: weight for label, weight in enumerate(class_weight_values)}

    # ---- Stage 1: train only the head, backbone frozen ----
    head_callbacks = create_training_tools(
        model,
        learning_rate=HEAD_LEARNING_RATE,
        weight_decay=1e-4,
        prefix="HERMES_head",
    )
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        callbacks=head_callbacks,
        class_weight=class_weight,
        verbose=0,
    )

    # ---- Stage 2: unfreeze the top of the backbone and fine-tune ----
    unfreeze_for_fine_tuning(base_model, FINE_TUNE_LAYERS)
    fine_tune_callbacks = create_training_tools(
        model,
        learning_rate=FINE_TUNE_LEARNING_RATE,
        weight_decay=1e-5,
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
        verbose=0,
    )

    # ---- Save everything needed for evaluation/inference later, without retraining ----
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    # Early stopping restores the best weights from the fine-tuning stage.
    model.save(MODEL_PATH)
    model.save_weights(WEIGHTS_PATH)

    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    history_table = combine_training_histories(
        [
            ("head", history_head),
            ("fine_tuning", history_fine_tune),
        ]
    )
    history_table.to_csv(TRAINING_HISTORY_PATH, index=False)

    print(f"Saved complete trained model to: {MODEL_PATH}")
    print(f"Saved trained weights to: {WEIGHTS_PATH}")
    print(f"Saved {num_classes} class names to: {CLASS_NAMES_PATH}")
    print(f"Saved training history to: {TRAINING_HISTORY_PATH}")

    # Validation is used for model selection and training diagnostics.
    # The untouched test split is evaluated only by the `evaluate` command.
    # show=False: graphs are saved to disk here, and only ever displayed on
    # screen by the separate `graphs` command.
    plot_training_history(history_table, show=False)
    evaluate_dataset(model, val_ds, "validation", class_names)
