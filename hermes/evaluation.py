"""Evaluate a checkpoint against a class-frequency baseline on the recorded test split."""

import json
import logging

import numpy as np
from sklearn.metrics import f1_score

from .config import (
    CLASS_NAMES_PATH,
    DATASET_PATH,
    HEAD_CHECKPOINT_PATH,
    HEAD_LEARNING_RATE,
    OUTPUT_DIRECTORY,
    SPLIT_MANIFEST_PATH,
)
from .data import build_split_dataset, load_class_names_from_file, load_split_manifest

logger = logging.getLogger(__name__)


def frequency_baseline(manifest, class_names):
    """Rank labels by train frequency and score those fixed predictions on test labels."""
    train_labels = manifest.loc[manifest["split"] == "train", "label"].to_numpy()
    test_labels = manifest.loc[manifest["split"] == "test", "label"].to_numpy()
    class_indices = np.arange(len(class_names))
    frequencies = np.bincount(train_labels, minlength=len(class_names))
    ranking = np.argsort(-frequencies, kind="stable")
    top_three = ranking[:3]
    predictions = np.full_like(test_labels, ranking[0])
    return {
        "strategy": "training_class_frequency",
        "train_samples": len(train_labels),
        "test_samples": len(test_labels),
        "top_classes": [class_names[index] for index in top_three],
        "accuracy": float(np.mean(predictions == test_labels)),
        "top3_accuracy": float(np.mean(np.isin(test_labels, top_three))),
        "macro_f1": float(
            f1_score(
                test_labels, predictions, labels=class_indices, average="macro", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                test_labels, predictions, labels=class_indices, average="weighted", zero_division=0
            )
        ),
    }


def baseline(*, output_dir=OUTPUT_DIRECTORY):
    """Print the train-frequency baseline using only the saved manifest and class list."""
    class_names = load_class_names_from_file(output_dir / CLASS_NAMES_PATH.name)
    manifest = load_split_manifest(class_names, output_dir / SPLIT_MANIFEST_PATH.name)
    print(json.dumps(frequency_baseline(manifest, class_names), indent=2))


def evaluate(*, dataset_path=DATASET_PATH, output_dir=OUTPUT_DIRECTORY, checkpoint=None):
    """Evaluate one checkpoint on the saved test split and write the model comparison."""
    from .model import compile_model, load_head_checkpoint
    from .reports import evaluate_dataset

    class_names = load_class_names_from_file(output_dir / CLASS_NAMES_PATH.name)
    manifest_path = output_dir / SPLIT_MANIFEST_PATH.name
    manifest = load_split_manifest(class_names, manifest_path)
    test_dataset = build_split_dataset(manifest, "test", dataset_path=dataset_path)

    checkpoint = checkpoint or output_dir / HEAD_CHECKPOINT_PATH.name
    model = load_head_checkpoint(len(class_names), checkpoint)
    compile_model(model, HEAD_LEARNING_RATE, weight_decay=1e-4)
    model_metrics = evaluate_dataset(
        model, test_dataset, "test", class_names, output_dir=output_dir
    )
    baseline_metrics = frequency_baseline(manifest, class_names)
    summary = {
        "split": "test",
        "manifest": manifest_path.name,
        "checkpoint": checkpoint.name,
        "class_count": len(class_names),
        "test_samples": baseline_metrics["test_samples"],
        "model": model_metrics,
        "baseline": baseline_metrics,
    }
    report_path = output_dir / "HERMES_test_metrics.json"
    report_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logger.info(
        "Train-frequency baseline | Accuracy %.2f%% | Top-3 %.2f%% | macro F1 %.4f",
        100 * baseline_metrics["accuracy"],
        100 * baseline_metrics["top3_accuracy"],
        baseline_metrics["macro_f1"],
    )
    logger.info("Saved checkpoint and baseline comparison to %s", report_path)
    return summary
