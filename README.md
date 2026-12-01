# HERMES Sign Language Recognition

Real-time recognition of hand signs with fine-tuning on EfficientNetV2B2. The released EfficientNetV2B2 checkpoint recognizes 35 labels, A–Z and 1–9. MediaPipe locates the hand, the classifier scores a 224 × 224 RGB crop, and OpenCV displays the prediction, its confidence, and the three highest-scoring labels.

The project brings together transfer learning, reproducible data splits, model evaluation, and a webcam demo in a single Python application.

## Architecture

```mermaid
flowchart TD
    Images["Labeled images"] --> Split["Stratified split manifest"]
    Split --> Train["Train head and fine-tune backbone"]
    Train --> Weights["EfficientNetV2B2 checkpoint"]
    Camera["Webcam frames"] --> Crop["MediaPipe hand crop"]
    Crop --> Classify["Single-crop classification"]
    Weights --> Classify
    Classify --> Overlay["OpenCV prediction overlay"]
    Split --> Evaluate["Test metrics and frequency baseline"]
    Weights --> Evaluate
```

| Technology | Role |
| --- | --- |
| Python 3.12 | Application, command-line interface, and tests |
| TensorFlow and Keras | Dataset pipeline, augmentation, transfer learning, and inference |
| MediaPipe and OpenCV | Hand landmarks, cropping, webcam capture, and display |
| NumPy, pandas, and scikit-learn | Split manifests, class weighting, and evaluation metrics |
| Matplotlib and seaborn | Learning curves, confusion matrices, and diagnostic plots |
| GitHub Actions and Ruff | Automated tests, linting, and formatting checks |

## Quick start

Clone the repository and use 64-bit Python 3.12. Run commands from the repository directory.

```bash
git clone https://github.com/omer10b/Sign-Language-Recognition.git
cd Sign-Language-Recognition
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m hermes --help
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m hermes --help
```

Download `HERMES-model-assets.zip` from the model release and extract it at the repository root. The archive creates `output/`. [Download model assets](https://github.com/omer10b/Sign-Language-Recognition/releases/tag/v0.1.0)

Use your virtual environment's interpreter for the commands below. Run `python -m hermes webcam`, hold a single sign in view of the camera, and press **Q** to exit. The demo displays the current prediction, a confidence bar, the top three labels, and the hand crop passed to the model. Webcam frames are processed locally by the application.

## Commands

| Command | Purpose |
| --- | --- |
| `python -m hermes webcam` | Run the webcam demo with the released head checkpoint |
| `python -m hermes train` | Train a new classification head, fine-tune the backbone, and export evaluation plots |
| `python -m hermes evaluate` | Compare a checkpoint and the class-frequency baseline on the same saved test split |
| `python -m hermes baseline` | Calculate baseline metrics using the split manifest and labels |
| `python -m hermes benchmark --runs 20 --warmup 5` | Measure batch-one classifier latency with a reproducible synthetic RGB input |
| `python -m hermes graphs` | Display saved diagnostics and training curves |

The original launcher also works, for example `python HERMES_Model.py webcam`. To override directories, put `--data-dir`, `--output-dir`, and `--verbose` before the command name. Use a separate output directory to keep a training run self-contained.

```bash
python -m hermes --data-dir DataSet --output-dir output/experiment train
python -m hermes --data-dir DataSet --output-dir output/experiment evaluate --checkpoint output/experiment/HERMES_best.weights.h5
python -m hermes --output-dir output/experiment graphs
```

## Data and methodology

Each image belongs to a class folder, for example `DataSet/A/` or `DataSet/1/`. The released class list records the exact output order. The released manifest records relative image paths, label IDs, class names, and split membership. The original image collection, its provenance, and applicable reuse terms have not been verified. [Third-party notices](THIRD_PARTY_NOTICES.md)

| Recorded split | Samples |
| --- | ---: |
| Train | 166,222 |
| Validation | 55,407 |
| Test | 55,408 |
| Total | 277,037 |

For a new run, HERMES sorts relative image paths and generates a stratified 60/20/20 split with seed 42. It decodes images to RGB and resizes them to 224 × 224. ImageNet preprocessing is built into EfficientNetV2B2. Training uses geometric and photometric augmentation and balances classes by inverse training frequency. Validation and test images use resizing and color conversion without random augmentation.

1. Train the custom classification head for up to 12 epochs with the ImageNet-initialized backbone frozen and an initial learning rate of 0.0003.
2. Fine-tune the tail of the backbone for up to six epochs with an initial learning rate of 0.00001. Batch normalization statistics in the backbone remain fixed.
3. Monitor validation accuracy and loss, apply early stopping, and export the model, weights, class order, split manifest, and learning curves. The final export uses the best restored weights from the fine-tuning stage.

The classifier combines global average and max pooling, followed by a regularized dense head and a softmax output. Webcam inference crops the larger detected hand and smooths predictions across recent frames.

### Released artifacts

| File | Purpose |
| --- | --- |
| `HERMES_head_epoch_02.weights.h5` | Original checkpoint used by the default webcam and evaluation commands |
| `HERMES_best.weights.h5` | Fine-tuned weights for the same classifier architecture |
| `HERMES_best_model.keras` | Full archive saved by the original training code |
| `HERMES_class_names.json` | Ordered class list paired with the classifier |
| `HERMES_data_split.csv` | Recorded train, validation, and test split |
| `holistic_landmarker.task` | Google MediaPipe hand-localization bundle |

The legacy full Keras archive contains a shear configuration that fails to deserialize with Keras 3.15.1. The paired fine-tuned weights can be loaded with `evaluate --checkpoint output/HERMES_best.weights.h5` or by rebuilding the architecture in Python. Import `hermes.model` before using `keras.models.load_model()` on archives generated by the current trainer to register its serializable shear layer.

```python
from hermes.data import load_class_names_from_file
from hermes.model import create_model, create_transforms

labels = load_class_names_from_file()
model, _ = create_model(create_transforms(), len(labels), backbone_weights=None)
model.load_weights("output/HERMES_best.weights.h5")
```

## Evaluation and measured results

### Saved model results

The best recorded validation Top-1 accuracy was **99.16%** at epoch 18, with **99.91%** Top-3 validation accuracy. The saved test report records **94.50%** Top-1 accuracy, with 52,362 correct predictions across 55,408 images. [Training history, classification reports, and test plots](results/README.md)

### Class-frequency baseline

The baseline ranks labels using the training portion of the released manifest. It always predicts the most frequent training label for top-1 and the three most frequent labels for top-3. The saved test label IDs provide ground truth for the baseline without loading images.

| Method on the recorded test split | Top-1 accuracy | Top-3 accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| Train-frequency baseline (`A`, `C`, `I`) | 3.87% | 11.05% | 0.00213 | 0.00289 |
| EfficientNetV2B2 (saved test report) | **94.50%** | Unreported | 0.92642 | 0.94572 |

To run a new evaluation, place the original images at the test paths listed in the manifest and run `python -m hermes evaluate`. The command validates the saved split, scores the model and baseline on that test set, and saves `HERMES_test_metrics.json`, a classification report, a normalized confusion matrix, and diagnostic plots.

### Classifier latency

The released epoch-2 checkpoint ran at a median of **365.59 ms** and a 95th percentile of **468.28 ms** for batch-one inference in one CPU-only run. The run used Linux x86-64 on a shared AMD EPYC 9V74 host, Python 3.12.14, TensorFlow 2.22.0, Keras 3.15.1, float32, five warm-up iterations, and 20 measured iterations.

```bash
CUDA_VISIBLE_DEVICES=-1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 python -m hermes benchmark --runs 20 --warmup 5
```

The measurement includes the classifier call and output transfer to the host. It excludes model loading and the webcam, landmark, and rendering stages.

### Limitations

- The model classifies isolated crops. It has no temporal model for moving signs, multi-hand gestures, words, or continuous signing.
- The image-level split can contain correlated examples from the same person or recording across partitions. The source and subject IDs are needed to measure generalization across signers.
- Low-light conditions, occlusion, and viewpoint changes affect landmark detection and classifier inputs. The displayed confidence is a model score without calibration.
- The repeatable split and pinned direct dependencies support reproducible experiments. Hardware, transitive libraries, and GPU kernels can still affect numerical results.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `HERMES_Model.py`, `hermes/cli.py` | Original launcher and command-line interface |
| `hermes/config.py`, `hermes/runtime.py` | Paths, model settings, seeding, and precision policy |
| `hermes/data.py` | Class order, split validation, and TensorFlow input pipelines |
| `hermes/model.py`, `hermes/training.py` | Augmentation, model definition, and staged training |
| `hermes/evaluation.py`, `hermes/reports.py`, `hermes/benchmark.py` | Baseline, evaluation, graphs, and latency |
| `hermes/webcam.py`, `hermes/webcam_overlay.py` | Hand cropping, live inference, and OpenCV display |
| `results/` | Saved training history, classification reports, and test plots |
| `tests/`, `.github/workflows/ci.yml` | Automated tests and continuous integration |

Dataset images, virtual environments, and new run outputs are stored locally. Model binaries are distributed through GitHub Releases.

## Development and tests

Install the development requirements and run the same checks as CI.

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

Tests use small fixtures and simulated webcam frames. They cover the entry points, class lists, deterministic splitting, invalid paths, baseline and report generation, checkpoint-layer serialization, and cleanup after capture or training failures. The GitHub Actions workflow runs on pushes and pull requests for `main` and `develop`.

Use `main` for stable versions and `develop` for integration. The `feature/training` and `feature/webcam` branches are available for focused changes. Open feature pull requests into `develop` and promote reviewed changes to `main`.

## Troubleshooting and licensing

- A missing checkpoint or class list usually means the release archive was extracted one level too deep. Each artifact should be directly inside the selected output directory.
- If MediaPipe reports a missing `libGLESv2.so.2` on Debian, install `libgles2`. The webcam command needs a graphical desktop and an available camera device.
- Use `--verbose` before the command name to see details for input, dependency, or runtime errors.

The HERMES source code is published without a project-wide software license. The released MediaPipe bundle has its own Apache 2.0 terms. [Third-party notices](THIRD_PARTY_NOTICES.md)
