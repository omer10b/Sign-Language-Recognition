"""Evaluate the original head checkpoint on the held-out test images."""

from .config import HEAD_LEARNING_RATE
from .data import build_split_dataset, create_split_manifest, load_class_names_from_file
from .model import compile_model, load_head_checkpoint
from .reports import evaluate_dataset


def evaluate():
    class_names = load_class_names_from_file()
    manifest = create_split_manifest(class_names)
    test_dataset = build_split_dataset(manifest, "test")

    model = load_head_checkpoint(len(class_names))
    compile_model(model, HEAD_LEARNING_RATE, weight_decay=1e-4)
    evaluate_dataset(model, test_dataset, "test", class_names)
