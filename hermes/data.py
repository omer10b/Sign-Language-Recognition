"""Class labels, stratified dataset splits, and TensorFlow input pipelines."""

import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    BATCH_SIZE,
    CLASS_NAMES_PATH,
    DATASET_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    SEED,
    SPLIT_MANIFEST_PATH,
    SUPPORTED_IMAGE_EXTENSIONS,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
)

logger = logging.getLogger(__name__)
SPLIT_NAMES = ("train", "validation", "test")
MANIFEST_COLUMNS = {"relative_path", "label", "class_name", "split"}


def discover_class_names_from_dataset(dataset_path=DATASET_PATH):
    """Find visible class folders in a stable, alphabetical order."""
    validate_dataset((), dataset_path)

    class_names = sorted(
        entry.name
        for entry in dataset_path.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    )

    if not class_names:
        raise ValueError(f"No class folders found under: {dataset_path}")

    validate_class_names(class_names, dataset_path)
    return class_names


def load_class_names_from_file(path=CLASS_NAMES_PATH):
    """Load the ordered labels saved alongside a model checkpoint."""
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved class names found at: {path}. "
            "Extract the supplied model assets into output/ or run the train command."
        )

    try:
        with path.open(encoding="utf-8") as class_file:
            class_names = json.load(class_file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in class list {path}: {error.msg}") from error
    validate_class_names(class_names, path)
    return class_names


def validate_class_names(class_names, source):
    """Check that class labels are distinct single directory names."""
    if (
        not isinstance(class_names, list)
        or not class_names
        or any(
            not isinstance(name, str)
            or not name.strip()
            or name in {".", ".."}
            or any(char in name for char in "/\\:\0")
            for name in class_names
        )
        or len(set(class_names)) != len(class_names)
    ):
        raise ValueError(f"Invalid class list at {source}. Expected unique directory names.")


def validate_dataset(class_names, dataset_path=DATASET_PATH):
    """Check that the dataset and the requested class folders exist."""
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {dataset_path}. "
            "Place the class folders inside DataSet/ at the project root."
        )

    missing_classes = [name for name in class_names if not (dataset_path / name).is_dir()]

    if missing_classes:
        raise FileNotFoundError("Missing class directories: " + ", ".join(missing_classes))


def load_split_manifest(class_names, path=SPLIT_MANIFEST_PATH):
    """Read a saved split and validate its labels and relative image paths."""
    validate_class_names(class_names, path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing split manifest: {path}. Restore the manifest for this checkpoint or train."
        )

    manifest = pd.read_csv(
        path,
        dtype={"relative_path": str, "class_name": str, "split": str},
        keep_default_na=False,
    )
    if not MANIFEST_COLUMNS.issubset(manifest.columns):
        raise ValueError(f"Missing required columns in split manifest: {path}")
    if set(manifest["split"]) != set(SPLIT_NAMES):
        raise ValueError(f"Expected nonempty train, validation, and test splits in {path}.")

    label_values = pd.to_numeric(manifest["label"], errors="coerce")
    expected_names = label_values.map(dict(enumerate(class_names)))
    if not expected_names.eq(manifest["class_name"]).all():
        raise ValueError(f"Split manifest labels do not match the saved class order: {path}")

    image_paths = manifest["relative_path"]
    valid_paths = image_paths.str.fullmatch(r"[^/\\:\x00]+(?:/[^/\\:\x00]+)+")
    has_dot_components = image_paths.str.contains(r"(?:^|/)\.{1,2}(?:/|$)", regex=True)
    matches_class = image_paths.str.split("/", n=1).str[0].eq(manifest["class_name"])
    if not (valid_paths & ~has_dot_components & matches_class).all():
        raise ValueError(f"Split manifest contains an invalid relative class image path: {path}")
    if image_paths.duplicated().any():
        raise ValueError(f"Split manifest lists an image more than once: {path}")

    manifest["label"] = label_values.astype("int32")
    return manifest


def create_split_manifest(
    class_names,
    force_recreate=False,
    *,
    dataset_path=DATASET_PATH,
    manifest_path=SPLIT_MANIFEST_PATH,
):
    """Create or reuse a deterministic, class-stratified 60/20/20 split."""
    validate_class_names(class_names, dataset_path)
    validate_dataset(class_names, dataset_path)

    if not np.isclose(TRAIN_SPLIT + VALIDATION_SPLIT + TEST_SPLIT, 1.0):
        raise ValueError("TRAIN_SPLIT + VALIDATION_SPLIT + TEST_SPLIT must equal 1.0.")

    if manifest_path.exists() and not force_recreate:
        return load_split_manifest(class_names, manifest_path)

    all_relative_paths = []
    all_labels = []

    for label, class_name in enumerate(class_names):
        class_directory = dataset_path / class_name
        image_paths = sorted(
            path.relative_to(dataset_path).as_posix()
            for path in class_directory.rglob("*")
            if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS and path.is_file()
        )

        # Five images are the minimum needed to keep at least one sample from
        # this class in both the 20% validation and 20% test partitions.
        if len(image_paths) < 5:
            raise ValueError(
                f"Class '{class_name}' contains only {len(image_paths)} images. "
                "At least 5 are required for a 60/20/20 split."
            )

        all_relative_paths.extend(image_paths)
        all_labels.extend([label] * len(image_paths))

    # First keep exactly 60% for training. The remaining 40% is then divided
    # equally into 20% validation and 20% test. `stratify` preserves the class
    # distribution in all three partitions.
    train_paths, remaining_paths, train_labels, remaining_labels = train_test_split(
        all_relative_paths,
        all_labels,
        train_size=TRAIN_SPLIT,
        random_state=SEED,
        shuffle=True,
        stratify=all_labels,
    )

    validation_paths, test_paths, validation_labels, test_labels = train_test_split(
        remaining_paths,
        remaining_labels,
        test_size=TEST_SPLIT / (VALIDATION_SPLIT + TEST_SPLIT),
        random_state=SEED,
        shuffle=True,
        stratify=remaining_labels,
    )

    split_parts = []
    for split_name, paths, labels_for_split in (
        ("train", train_paths, train_labels),
        ("validation", validation_paths, validation_labels),
        ("test", test_paths, test_labels),
    ):
        split_parts.append(
            pd.DataFrame(
                {
                    "relative_path": paths,
                    "label": labels_for_split,
                    "class_name": [class_names[label] for label in labels_for_split],
                    "split": split_name,
                }
            )
        )

    manifest = pd.concat(split_parts, ignore_index=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=manifest_path.parent,
        prefix=".split-",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        try:
            manifest.to_csv(temporary_file, index=False)
            temporary_file.close()
            temporary_path.replace(manifest_path)
        finally:
            temporary_file.close()
            temporary_path.unlink(missing_ok=True)
    logger.info("Saved the stratified split to %s", manifest_path)
    return manifest


def load_and_resize_image(path, label):
    """
    Read one image from disk and resize it for EfficientNetV2B2.
    Parameters: path, label
    Returns: tuple: image, label
    """

    import tensorflow as tf

    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (IMAGE_HEIGHT, IMAGE_WIDTH), antialias=True)
    image = tf.cast(image, tf.float32)

    return image, label


def build_dataset(paths, labels, training=False):
    """
    Build one efficient tf.data pipeline.
    Parameters: paths, labels, training
    Returns: tf.data.Dataset
    """

    import tensorflow as tf

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(buffer_size=len(paths), seed=SEED, reshuffle_each_iteration=True)

    dataset = dataset.map(load_and_resize_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def build_split_dataset(manifest, split_name, *, dataset_path=DATASET_PATH):
    """Build one dataset from the specified split of the manifest."""
    split_rows = manifest[manifest["split"] == split_name]
    if split_rows.empty:
        raise ValueError(f"The split manifest contains no {split_name} images.")

    image_paths = [dataset_path / path for path in split_rows["relative_path"]]
    first_missing = next((path for path in image_paths if not path.is_file()), None)
    if first_missing is not None:
        raise FileNotFoundError(f"Image from the {split_name} split is missing: {first_missing}")

    labels = split_rows["label"].astype("int32").to_numpy()
    logger.info(
        "%s split has %d images (%.1f%%)",
        split_name.title(),
        len(split_rows),
        100 * len(split_rows) / len(manifest),
    )
    return build_dataset(
        [str(path) for path in image_paths], labels, training=(split_name == "train")
    )


def create_dataloaders(
    class_names,
    force_recreate_split=False,
    *,
    dataset_path=DATASET_PATH,
    manifest_path=SPLIT_MANIFEST_PATH,
):
    """Return training, validation, and test datasets in that order."""
    manifest = create_split_manifest(
        class_names,
        force_recreate=force_recreate_split,
        dataset_path=dataset_path,
        manifest_path=manifest_path,
    )
    return tuple(
        build_split_dataset(manifest, split_name, dataset_path=dataset_path)
        for split_name in SPLIT_NAMES
    )
