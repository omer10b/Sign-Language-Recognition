"""Tests for entry points, serialization, and failed-run recovery."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import keras
import numpy as np

from hermes.cli import main
from hermes.model import RandomShear
from hermes.training import train


class RuntimeTests(unittest.TestCase):
    def test_both_entry_points_show_the_commands(self):
        for command in (["-m", "hermes"], ["HERMES_Model.py"]):
            result = subprocess.run(
                [sys.executable, *command, "--help"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertIn("webcam", result.stdout)
            self.assertIn("evaluate", result.stdout)
            self.assertIn("benchmark", result.stdout)

    def test_baseline_reports_missing_assets_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertLogs("hermes.cli", level="ERROR") as captured:
                self.assertEqual(main(["--output-dir", directory, "baseline"]), 1)
        self.assertIn("No saved class names", captured.output[0])
        self.assertNotIn("Traceback", captured.output[0])

    def test_shear_layer_can_be_saved_and_restored(self):
        model = keras.Sequential(
            [keras.Input((8, 8, 3)), RandomShear(x_factor=0.05, y_factor=0.03, seed=42)]
        )
        inputs = np.random.default_rng(42).random((1, 8, 8, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "test.keras"
            model.save(saved)
            restored = keras.models.load_model(saved)
        np.testing.assert_array_equal(
            restored(inputs, training=False), model(inputs, training=False)
        )
        self.assertEqual(restored.layers[0].get_config()["x_factor"], 0.05)

    def test_failed_training_does_not_replace_existing_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = output / "HERMES_data_split.csv"
            manifest.write_text("original", encoding="utf-8")

            def fail_after_writing(_dataset, staging):
                (staging / manifest.name).write_text("incomplete", encoding="utf-8")
                raise RuntimeError("training interrupted")

            with patch("hermes.training.train_classifier", side_effect=fail_after_writing):
                with self.assertRaisesRegex(RuntimeError, "training interrupted"):
                    train(dataset_path=output / "data", output_dir=output)
            self.assertEqual(manifest.read_text(encoding="utf-8"), "original")
            self.assertEqual(list(output.iterdir()), [manifest])


if __name__ == "__main__":
    unittest.main()
