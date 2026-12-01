# HERMES Sign Language Recognition

HERMES classifies hand signs using an EfficientNetV2B2 model. The supplied checkpoint covers 35 image classes, A–Z and 1–9. The webcam demo uses MediaPipe to locate a hand and OpenCV to show the predicted symbol, confidence, and top three guesses. Each classification uses a single hand crop.

## Setup

Use 64-bit Python 3.12. Run the commands from the project directory.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m hermes --help
```

On Linux or macOS use `python3.12 -m venv .venv` and run the remaining commands with `.venv/bin/python`.
On Debian, install `libgles2` if MediaPipe reports that `libGLESv2.so.2` is missing.

## Model files

Extract `HERMES-model-assets.zip` into the project directory so the files land in `output/`. If you have the original HERMES ZIP, copy the files below from it into `output/`.

| File | Used for |
| --- | --- |
| `HERMES_head_epoch_02.weights.h5` | Checkpoint used by the original webcam and test evaluation commands |
| `HERMES_class_names.json` | Class order used by the supplied checkpoint |
| `holistic_landmarker.task` | MediaPipe model for webcam hand localization |
| `HERMES_data_split.csv` | Original train, validation, and test split |
| `HERMES_best_model.keras` | Complete Keras archive from the original training run |
| `HERMES_best.weights.h5` | Weights exported after fine-tuning |

The original `.keras` archive contains a shear configuration that Keras 3.15.1 cannot reload. To use the original fine-tuned model, rebuild it and load the paired weights.

```python
from hermes.data import load_class_names_from_file
from hermes.model import create_model, create_transforms

class_names = load_class_names_from_file()
model, _ = create_model(create_transforms(), len(class_names), backbone_weights=None)
model.load_weights("output/HERMES_best.weights.h5")
```

Models exported by the current training command save a reloadable shear layer. Import `hermes.model` before calling `keras.models.load_model()` to register that layer.

## Run HERMES

Use the Python interpreter from your virtual environment.

| Command | What it does |
| --- | --- |
| `python -m hermes webcam` | Runs the camera demo using the supplied checkpoint, class names, and MediaPipe asset. Press **Q** to exit. |
| `python -m hermes train` | Builds a stratified split, trains the classification head, then fine-tunes the backbone. Saves checkpoints, metrics, and validation plots in `output/`. |
| `python -m hermes evaluate` | Scores the head-epoch-2 checkpoint on the test split and saves metrics and diagnostic plots in `output/`. |
| `python -m hermes graphs` | Displays the training and evaluation plots already saved in `output/`. |

The original commands also work, for example `python HERMES_Model.py webcam`.

### Dataset

Training and test evaluation require the image dataset, which is supplied separately. Keep one subdirectory per class, for example `DataSet/A/`, `DataSet/B/`, and `DataSet/1/`. To reproduce test evaluation, place the original images at the paths listed in `HERMES_data_split.csv`, relative to `DataSet/`.

Training generates a new 60/20/20 split with seed 42 and writes its outputs into `output/`. Keep a copy of the supplied artifacts if you want to restore them after training. The first training run downloads the ImageNet backbone weights. Webcam inference uses the supplied checkpoint and runs with a local camera and graphical desktop.

## Code layout

| Module | Responsibility |
| --- | --- |
| `hermes/cli.py`, `hermes/config.py`, `hermes/runtime.py` | Commands, project paths and defaults, and TensorFlow setup |
| `hermes/data.py` | Class labels, stratified splits, and image input pipelines |
| `hermes/model.py` | Augmentation, EfficientNet architecture, and checkpoint loading |
| `hermes/training.py` | Head training, fine-tuning, and checkpoint exports |
| `hermes/evaluation.py`, `hermes/reports.py` | Test evaluation, metrics, and plots |
| `hermes/webcam.py`, `hermes/webcam_overlay.py` | Webcam recognition and on-screen display |

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Stable project version |
| `develop` | Integration branch for changes ready for review |
| `feature/training` | Training, data pipeline, and evaluation development |
| `feature/webcam` | Webcam and live recognition development |

Open feature pull requests into `develop`. Merge reviewed updates from `develop` into `main`.
