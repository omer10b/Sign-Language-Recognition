"""Configure deterministic seeds and the TensorFlow precision policy."""

import logging

import keras
import tensorflow as tf

from .config import SEED

logger = logging.getLogger(__name__)


def get_device():
    """Return the first visible GPU, or the default CPU device."""
    available_gpus = tf.config.list_physical_devices("GPU")
    if available_gpus:
        return available_gpus[0].name
    return "/CPU:0"


def configure_runtime():
    """Set the Python, NumPy, and TensorFlow seeds and choose the precision policy."""
    keras.utils.set_random_seed(SEED)
    device = get_device()
    policy = "float32" if device == "/CPU:0" else "mixed_float16"
    keras.mixed_precision.set_global_policy(policy)

    logger.info(
        "TensorFlow %s | Keras %s | %s | precision %s | seed %d",
        tf.__version__,
        keras.__version__,
        device,
        policy,
        SEED,
    )
