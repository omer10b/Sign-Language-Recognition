"""Regression tests for label mapping and leakage checks on recorded splits."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from hermes.data import (
    build_split_dataset,
    create_split_manifest,
    discover_class_names_from_dataset,
    load_class_names_from_file,
    load_split_manifest,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.labels = ["1", "NA"]
        self.manifest_path = self.root / "reports" / "split.csv"
        for label in self.labels:
            class_dir = self.root / "images" / label
            class_dir.mkdir(parents=True)
            for index in range(10):
                (class_dir / f"{index}.jpg").touch()

    def save_split(self):
        return create_split_manifest(
            self.labels,
            force_recreate=True,
            dataset_path=self.root / "images",
            manifest_path=self.manifest_path,
        )

    def test_split_is_reproducible_and_labels_survive_csv(self):
        self.assertEqual(discover_class_names_from_dataset(self.root / "images"), self.labels)
        first = self.save_split()
        second = self.save_split()
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(
            first["split"].value_counts().to_dict(), {"train": 12, "validation": 4, "test": 4}
        )
        self.assertTrue(first["relative_path"].is_unique)
        loaded = load_split_manifest(self.labels, self.manifest_path)
        pd.testing.assert_frame_equal(first, loaded, check_dtype=False)

    def test_split_rejects_duplicate_paths(self):
        manifest = self.save_split()
        repeated = manifest.iloc[[0]].assign(split="test")
        pd.concat([manifest, repeated]).to_csv(self.manifest_path, index=False)
        with self.assertRaisesRegex(ValueError, "more than once"):
            load_split_manifest(self.labels, self.manifest_path)

    def test_split_rejects_paths_outside_the_class(self):
        manifest = self.save_split()
        for path in ("../outside.jpg", "1/../outside.jpg", "/tmp/x.png", "C:/outside.jpg"):
            with self.subTest(path=path):
                invalid = manifest.copy()
                invalid.loc[0, "relative_path"] = path
                invalid.to_csv(self.manifest_path, index=False)
                with self.assertRaisesRegex(ValueError, "invalid relative class image path"):
                    load_split_manifest(self.labels, self.manifest_path)

    def test_split_rejects_mismatched_labels(self):
        manifest = self.save_split()
        manifest.loc[0, "label"] = 99
        manifest.to_csv(self.manifest_path, index=False)
        with self.assertRaisesRegex(ValueError, "saved class order"):
            load_split_manifest(self.labels, self.manifest_path)

    def test_missing_test_image_is_reported(self):
        manifest = self.save_split()
        first_test_path = manifest.loc[manifest["split"] == "test", "relative_path"].iloc[0]
        (self.root / "images" / first_test_path).unlink()
        with self.assertRaisesRegex(FileNotFoundError, "test split is missing"):
            build_split_dataset(manifest, "test", dataset_path=self.root / "images")

    def test_invalid_class_names_get_an_actionable_error(self):
        path = self.root / "labels.json"
        for labels in ([], ["A", "A"], ["../other"], ["   "], ["A", 2]):
            with self.subTest(labels=labels):
                path.write_text(json.dumps(labels), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "unique directory names"):
                    load_class_names_from_file(path)


if __name__ == "__main__":
    unittest.main()
