"""Reproducible batch-one latency benchmark for the released classifier."""

import json
import platform
from time import perf_counter

import keras
import numpy as np
import tensorflow as tf

from .config import CLASS_NAMES_PATH, HEAD_CHECKPOINT_PATH, OUTPUT_DIRECTORY, SEED
from .data import load_class_names_from_file
from .model import load_head_checkpoint
from .runtime import get_device


def benchmark(*, output_dir=OUTPUT_DIRECTORY, checkpoint=None, runs=20, warmup=5):
    """Measure model invocation latency after warm-up on one fixed synthetic RGB input."""
    if runs < 1 or warmup < 1:
        raise ValueError("Benchmark run and warm-up counts must both be positive.")
    class_names = load_class_names_from_file(output_dir / CLASS_NAMES_PATH.name)
    checkpoint = checkpoint or output_dir / HEAD_CHECKPOINT_PATH.name
    model = load_head_checkpoint(len(class_names), checkpoint)
    image = np.random.default_rng(SEED).integers(0, 256, size=(1, *model.input_shape[1:]))
    batch = tf.convert_to_tensor(image, dtype=tf.float32)

    for _ in range(warmup):
        model(batch, training=False).numpy()

    times = []
    for _ in range(runs):
        start = perf_counter()
        # Bringing the output to the CPU synchronizes device execution.
        probabilities = model(batch, training=False).numpy()
        times.append(1000 * (perf_counter() - start))

    if not np.allclose(probabilities.sum(axis=-1), 1.0, atol=1e-5):
        raise ValueError("The checkpoint did not produce normalized class probabilities.")
    result = {
        "checkpoint": checkpoint.name,
        "class_count": len(class_names),
        "input_shape": list(batch.shape),
        "seed": SEED,
        "warmup": warmup,
        "runs": runs,
        "median_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "device": get_device(),
        "precision": keras.mixed_precision.global_policy().name,
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
    }
    print(json.dumps(result, indent=2))
    return result
