"""Tests for the train-only baseline and evaluation outputs."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import cv2
import keras
import numpy as np
import pandas as pd

from hermes.config import CLASS_NAMES_PATH, SPLIT_MANIFEST_PATH
from hermes.evaluation import baseline, evaluate, frequency_baseline


class EvaluationTests(unittest.TestCase):
    def test_baseline_uses_only_train_labels_and_breaks_ties_in_class_order(self):
        labels = ["A", "B", "C", "D"]
        manifest = pd.DataFrame(
            {
                "split": ["train"] * 7 + ["validation"] * 2 + ["test"] * 4,
                "label": [0, 1, 1, 2, 3, 3, 3, 0, 0, 0, 0, 0, 3],
            }
        )
        result = frequency_baseline(manifest, labels)
        self.assertEqual(result["top_classes"], ["D", "B", "A"])
        self.assertEqual(result["accuracy"], 0.25)
        self.assertEqual(result["top3_accuracy"], 1.0)
        self.assertEqual(result["train_samples"], 7)

    def test_evaluation_writes_comparable_metrics_for_both_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            labels = ["1", "A", "B"]
            dataset_path = directory / "images"
            rows = []
            for index, label in enumerate(labels):
                class_path = dataset_path / label
                class_path.mkdir(parents=True)
                for split in ("train", "validation", "test"):
                    filename = f"{split}.png"
                    if split == "test":
                        image = np.full((12, 12, 3), (100, 50, 30), dtype=np.uint8)
                        self.assertTrue(cv2.imwrite(str(class_path / filename), image))
                    rows.append((f"{label}/{filename}", index, label, split))
            columns = ["relative_path", "label", "class_name", "split"]
            pd.DataFrame(rows, columns=columns).to_csv(
                directory / SPLIT_MANIFEST_PATH.name, index=False
            )
            (directory / CLASS_NAMES_PATH.name).write_text(json.dumps(labels), encoding="utf-8")

            with redirect_stdout(StringIO()) as output:
                baseline(output_dir=directory)
            baseline_json = json.loads(output.getvalue())
            self.assertAlmostEqual(baseline_json["accuracy"], 1 / 3)

            model = keras.Sequential(
                [
                    keras.Input((224, 224, 3)),
                    keras.layers.GlobalAveragePooling2D(),
                    keras.layers.Dense(3, activation="softmax", kernel_initializer="zeros"),
                ]
            )
            with patch("hermes.model.load_head_checkpoint", return_value=model):
                result = evaluate(dataset_path=dataset_path, output_dir=directory)

            self.assertEqual(result["test_samples"], 3)
            self.assertAlmostEqual(result["model"]["accuracy"], 1 / 3)
            self.assertAlmostEqual(result["model"]["top3_accuracy"], 1.0)
            self.assertTrue(np.isfinite(result["model"]["loss"]))
            self.assertEqual(result["baseline"], baseline_json)
            stored = json.loads(
                (directory / "HERMES_test_metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(stored, result)
            for filename in (
                "HERMES_test_classification_report.csv",
                "HERMES_test_confusion_matrix.png",
                "HERMES_test_diagnostics.png",
            ):
                self.assertTrue((directory / filename).is_file(), filename)


if __name__ == "__main__":
    unittest.main()
