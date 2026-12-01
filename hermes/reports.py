"""Training curves and evaluation reports."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from .config import OUTPUT_DIRECTORY


def combine_training_histories(stage_histories):
    """
    Combine Keras History objects from multiple training stages.
    Parameters: stage_histories
    Returns: pandas.DataFrame
    """

    rows = []

    for stage_name, history in stage_histories:
        for position, epoch_index in enumerate(history.epoch):
            row = {"stage": stage_name, "epoch": epoch_index + 1}
            for metric_name, values in history.history.items():
                row[metric_name] = values[position]
            rows.append(row)

    return pd.DataFrame(rows)


def plot_training_history(history_table, show=False):
    """
    Save loss, accuracy, and top-3 accuracy curves to disk.
    Only displays them on screen when show=True (used by the `graphs` command).
    Parameters: history_table, show
    Returns: None
    """

    figure, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    plot_definitions = [
        ("loss", "val_loss", "Loss", "Loss"),
        ("accuracy", "val_accuracy", "Accuracy", "Accuracy"),
        ("top3_accuracy", "val_top3_accuracy", "Top-3 Accuracy", "Accuracy"),
    ]

    for axis, (train_metric, validation_metric, title, y_label) in zip(axes, plot_definitions):
        axis.plot(
            history_table["epoch"],
            history_table[train_metric],
            marker="o",
            markersize=3,
            label="Train",
        )
        axis.plot(
            history_table["epoch"],
            history_table[validation_metric],
            marker="o",
            markersize=3,
            label="Validation",
        )
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(y_label)
        axis.grid(alpha=0.25)
        axis.legend()

    fine_tuning_rows = history_table[history_table["stage"] == "fine_tuning"]
    if not fine_tuning_rows.empty:
        fine_tuning_start = fine_tuning_rows["epoch"].min()
        for axis in axes:
            axis.axvline(fine_tuning_start - 0.5, color="gray", linestyle="--", linewidth=1.2)

    figure.suptitle("HERMES Training and Validation Curves", fontsize=16)
    figure.tight_layout()
    output_path = OUTPUT_DIRECTORY / "HERMES_training_validation_curves.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved training graphs to: {output_path}")

    # Graphs are only ever displayed on screen by the `graphs` command -
    # train()/evaluate() always save the PNG to disk and stop there.
    if show:
        plt.show()
    plt.close(figure)


def evaluate_dataset(model, dataset, split_name, class_names, show=False):
    """
    Evaluate one clean dataset and create a report, confusion matrix,
    per-class accuracy graph, and confidence graph.
    Parameters: model, dataset, split_name, class_names, show
    Returns: dict
    """

    split_title = split_name.title()

    # verbose=0 here mirrors the verbose=0 used in model.fit() during train():
    # Keras' own per-batch progress bar is suppressed, and only the clean,
    # hand-formatted summary below is printed - same "look" in both commands.
    metrics = model.evaluate(dataset, verbose=0, return_dict=True)

    print(f"\n{split_title} results")
    print("=" * (len(split_title) + 8))
    print(f"Loss:           {metrics['loss']:.4f}")
    print(f"Accuracy:       {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"Top-3 accuracy: {metrics['top3_accuracy']:.4f} ({metrics['top3_accuracy'] * 100:.2f}%)")

    y_true = np.concatenate([labels.numpy() for _, labels in dataset]).astype(int)
    probabilities = model.predict(dataset, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)

    report_text = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
    )
    report_dictionary = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )

    print("\nClassification report:")
    print(report_text)
    print(f"Macro F1-score: {report_dictionary['macro avg']['f1-score']:.4f}")
    print(f"Weighted F1-score: {report_dictionary['weighted avg']['f1-score']:.4f}")

    report_path = OUTPUT_DIRECTORY / f"HERMES_{split_name}_classification_report.csv"
    pd.DataFrame(report_dictionary).transpose().to_csv(report_path)

    confusion = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    row_totals = confusion.sum(axis=1, keepdims=True)
    normalized_confusion = np.divide(
        confusion, row_totals, out=np.zeros_like(confusion, dtype=float), where=row_totals != 0
    )
    per_class_accuracy = np.diag(normalized_confusion)

    # Confusion matrix: normalized by the number of true examples in each row.
    confusion_figure, confusion_axis = plt.subplots(figsize=(20, 17))
    sns.heatmap(
        normalized_confusion,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Fraction of true class"},
        ax=confusion_axis,
    )
    confusion_axis.set_xlabel("Predicted label")
    confusion_axis.set_ylabel("True label")
    confusion_axis.set_title(f"{split_title} Normalized Confusion Matrix")
    confusion_figure.tight_layout()
    confusion_path = OUTPUT_DIRECTORY / f"HERMES_{split_name}_confusion_matrix.png"
    confusion_figure.savefig(confusion_path, dpi=200, bbox_inches="tight")

    # Diagnostic dashboard: per-class accuracy and confidence quality.
    diagnostics_figure, diagnostics_axes = plt.subplots(2, 1, figsize=(18, 11))

    diagnostics_axes[0].bar(class_names, per_class_accuracy * 100, color="#277DA1")
    diagnostics_axes[0].axhline(
        metrics["accuracy"] * 100, color="#F94144", linestyle="--", label="Overall accuracy"
    )
    diagnostics_axes[0].set_ylim(0, 100)
    diagnostics_axes[0].set_ylabel("Accuracy (%)")
    diagnostics_axes[0].set_title(f"{split_title} Accuracy by Class")
    diagnostics_axes[0].tick_params(axis="x", rotation=70)
    diagnostics_axes[0].grid(axis="y", alpha=0.25)
    diagnostics_axes[0].legend()

    correct_predictions = confidence[y_pred == y_true]
    incorrect_predictions = confidence[y_pred != y_true]
    bins = np.linspace(0.0, 1.0, 21)
    diagnostics_axes[1].hist(
        correct_predictions, bins=bins, alpha=0.70, color="#43AA8B", label="Correct predictions"
    )
    diagnostics_axes[1].hist(
        incorrect_predictions, bins=bins, alpha=0.70, color="#F94144", label="Incorrect predictions"
    )
    diagnostics_axes[1].set_xlabel("Prediction confidence")
    diagnostics_axes[1].set_ylabel("Number of images")
    diagnostics_axes[1].set_title(f"{split_title} Prediction Confidence")
    diagnostics_axes[1].grid(alpha=0.25)
    diagnostics_axes[1].legend()

    diagnostics_figure.tight_layout()
    diagnostics_path = OUTPUT_DIRECTORY / f"HERMES_{split_name}_diagnostics.png"
    diagnostics_figure.savefig(diagnostics_path, dpi=200, bbox_inches="tight")

    print(f"Saved classification report to: {report_path}")
    print(f"Saved confusion matrix to: {confusion_path}")
    print(f"Saved diagnostic graphs to: {diagnostics_path}")

    # Graphs are only ever displayed on screen by the `graphs` command -
    # train()/evaluate() always save the PNGs to disk and stop there.
    if show:
        plt.show()
    plt.close(confusion_figure)
    plt.close(diagnostics_figure)

    return metrics


def graphs():
    """
    Display every graph that train()/evaluate() already saved to disk.
    This is the ONLY command that ever opens a plot window - train() and
    evaluate() always save their PNGs and move on without displaying them.
    Does not touch the dataset, retrain, or re-evaluate anything.
    Parameters: None
    Returns: None
    """

    graph_files = [
        (
            "Training & Validation Curves",
            OUTPUT_DIRECTORY / "HERMES_training_validation_curves.png",
        ),
        (
            "Validation Confusion Matrix",
            OUTPUT_DIRECTORY / "HERMES_validation_confusion_matrix.png",
        ),
        (
            "Validation Diagnostics (per-class accuracy + confidence)",
            OUTPUT_DIRECTORY / "HERMES_validation_diagnostics.png",
        ),
        ("Test Confusion Matrix", OUTPUT_DIRECTORY / "HERMES_test_confusion_matrix.png"),
        (
            "Test Diagnostics (per-class accuracy + confidence)",
            OUTPUT_DIRECTORY / "HERMES_test_diagnostics.png",
        ),
    ]

    found_any_graph = False

    for title, image_path in graph_files:
        if not image_path.exists():
            print(
                f"Skipping '{title}' - not found yet ({image_path.name}). Run `train` and/or `evaluate` first."
            )
            continue

        found_any_graph = True

        image = plt.imread(image_path)
        figure = plt.figure(figsize=(image.shape[1] / 100, image.shape[0] / 100))
        plt.imshow(image)
        plt.axis("off")
        plt.title(title)
        plt.tight_layout()
        plt.show()
        plt.close(figure)

    if not found_any_graph:
        print("No saved graphs found yet. Run `train` (and optionally `evaluate`) first.")
