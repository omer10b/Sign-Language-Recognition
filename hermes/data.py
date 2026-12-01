"""Class labels, stratified dataset splits, and TensorFlow input pipelines."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    BATCH_SIZE,
    CLASS_NAMES_PATH,
    DATASET_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    OUTPUT_DIRECTORY,
    SEED,
    SPLIT_MANIFEST_PATH,
    SUPPORTED_IMAGE_EXTENSIONS,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
)


def discover_class_names_from_dataset():
    """
    Discover the sign classes by scanning DATASET_PATH's sub-folders -
    one folder per class, alphabetically sorted for a deterministic order.
    This means adding/removing a sign is just adding/removing a folder;
    no code changes are needed.
    Parameters: None
    Returns: list[str]
    """

    validate_dataset(())

    class_names = sorted(
        entry.name
        for entry in DATASET_PATH.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    )

    if not class_names:
        raise ValueError(f"No class folders found under: {DATASET_PATH}")

    return class_names


def load_class_names_from_file():
    """
    Load the class list that was saved by train() at CLASS_NAMES_PATH.
    Used by webcam() (and anywhere else without access to the dataset)
    so the class order always matches what the saved model was trained on,
    even if the dataset folders have changed since then.
    Parameters: None
    Returns: list[str]
    """

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"No saved class names found at: {CLASS_NAMES_PATH}\n"
            "Extract the supplied model assets into output/ or run the train command."
        )

    with CLASS_NAMES_PATH.open(encoding="utf-8") as class_file:
        class_names = json.load(class_file)
    if (
        not isinstance(class_names, list)
        or not class_names
        or any(not isinstance(name, str) or not name for name in class_names)
        or len(set(class_names)) != len(class_names)
    ):
        raise ValueError(f"Invalid class list: {CLASS_NAMES_PATH}")
    return class_names


def validate_dataset(class_names):
    """
    Validate that the local dataset and all required class folders exist.
    Parameters: class_names
    Returns: None
    """

    if not DATASET_PATH.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {DATASET_PATH}\n"
            "Place the class folders inside DataSet/ at the project root."
        )

    missing_classes = [c for c in class_names if not (DATASET_PATH / c).is_dir()]

    if missing_classes:
        raise FileNotFoundError("Missing class directories: " + ", ".join(missing_classes))


def create_split_manifest(class_names, force_recreate=False):
    """
    Create a deterministic, class-stratified 60/20/20 split and save it.
    Relative paths are stored so the split can be reused by evaluate().
    Parameters: class_names, force_recreate
    Returns: pandas.DataFrame
    """

    validate_dataset(class_names)

    if not np.isclose(TRAIN_SPLIT + VALIDATION_SPLIT + TEST_SPLIT, 1.0):
        raise ValueError("TRAIN_SPLIT + VALIDATION_SPLIT + TEST_SPLIT must equal 1.0.")

    if SPLIT_MANIFEST_PATH.exists() and not force_recreate:
        manifest = pd.read_csv(
            SPLIT_MANIFEST_PATH, dtype={"class_name": str}, keep_default_na=False
        )
        required_columns = {"relative_path", "label", "class_name", "split"}

        if not required_columns.issubset(manifest.columns):
            raise ValueError(f"Invalid split manifest: {SPLIT_MANIFEST_PATH}")

        expected_names = manifest["label"].map(dict(enumerate(class_names)))
        if not expected_names.eq(manifest["class_name"]).all():
            raise ValueError(
                f"Split manifest labels do not match the saved class order: {SPLIT_MANIFEST_PATH}"
            )

        return manifest

    all_relative_paths = []
    all_labels = []

    for label, class_name in enumerate(class_names):
        class_directory = DATASET_PATH / class_name
        image_paths = sorted(
            path
            for path in class_directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )

        # Five images are the minimum needed to keep at least one sample from
        # this class in both the 20% validation and 20% test partitions.
        if len(image_paths) < 5:
            raise ValueError(
                f"Class '{class_name}' contains only {len(image_paths)} images. "
                "At least 5 are required for a 60/20/20 split."
            )

        all_relative_paths.extend(path.relative_to(DATASET_PATH).as_posix() for path in image_paths)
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
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(SPLIT_MANIFEST_PATH, index=False)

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


def build_split_dataset(manifest, split_name):
    """Build one dataset from the specified split of the manifest."""
    split_rows = manifest[manifest["split"] == split_name]
    if split_rows.empty:
        raise ValueError(f"The split manifest contains no {split_name} images.")

    absolute_paths = [str(DATASET_PATH / path) for path in split_rows["relative_path"]]
    labels = split_rows["label"].astype("int32").to_numpy()
    dataset = build_dataset(absolute_paths, labels, training=(split_name == "train"))
    print(
        f"{split_name.title():10s}: {len(split_rows):6d} images ({len(split_rows) / len(manifest):.1%})"
    )
    return dataset


def create_dataloaders(class_names, force_recreate_split=False):
    """Return training, validation, and test datasets in that order."""
    manifest = create_split_manifest(class_names, force_recreate=force_recreate_split)
    print(f"Initializing datasets from: {DATASET_PATH}")
    train = build_split_dataset(manifest, "train")
    validation = build_split_dataset(manifest, "validation")
    test = build_split_dataset(manifest, "test")
    print("Training, validation, and test datasets are ready.")
    return train, validation, test
