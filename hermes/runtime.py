"""Configure deterministic seeds and the TensorFlow precision policy."""

import random

import keras
import numpy as np
import tensorflow as tf

from .config import SEED


def get_device():
    """
    Select the best available device for training.
    Parameters: None
    Returns: str
    """

    # tf.config.list_physical_devices("GPU") returns every GPU TensorFlow can see.
    available_gpus = tf.config.list_physical_devices("GPU")

    # If at least one GPU exists, use the first one.
    if available_gpus:
        return available_gpus[0].name

    # Otherwise fall back to the CPU.
    return "/CPU:0"


def configure_runtime():
    """
    Configure random seeds, enable mixed precision, and print runtime information.
    Parameters: None
    Returns: None
    """

    random.seed(SEED)
    np.random.seed(SEED)
    keras.utils.set_random_seed(SEED)

    device = get_device()

    # Mixed float16 is useful on a compatible GPU, but is usually slower on a
    # normal Windows CPU. Keep CPU training in float32 for compatibility.
    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
    else:
        keras.mixed_precision.set_global_policy("float32")

    print(f"Keras version: {keras.__version__}")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Selected device: {device}")
    print(f"Mixed precision policy: {keras.mixed_precision.global_policy().name}")
