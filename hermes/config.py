"""Project paths and defaults used for training and inference."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "DataSet"
OUTPUT_DIRECTORY = ROOT_DIR / "output"

MODEL_PATH = OUTPUT_DIRECTORY / "HERMES_best_model.keras"
WEIGHTS_PATH = OUTPUT_DIRECTORY / "HERMES_best.weights.h5"
HEAD_CHECKPOINT_PATH = OUTPUT_DIRECTORY / "HERMES_head_epoch_02.weights.h5"
CLASS_NAMES_PATH = OUTPUT_DIRECTORY / "HERMES_class_names.json"
SPLIT_MANIFEST_PATH = OUTPUT_DIRECTORY / "HERMES_data_split.csv"
TRAINING_HISTORY_PATH = OUTPUT_DIRECTORY / "HERMES_training_history.csv"
HOLISTIC_MODEL_PATH = OUTPUT_DIRECTORY / "holistic_landmarker.task"
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

SEED = 42
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
BATCH_SIZE = 64
TRAIN_SPLIT = 0.60
VALIDATION_SPLIT = 0.20
TEST_SPLIT = 0.20

HEAD_EPOCHS = 12
FINE_TUNE_EPOCHS = 6
FINE_TUNE_LAYERS = 30
HEAD_LEARNING_RATE = 3e-4
FINE_TUNE_LEARNING_RATE = 1e-5
