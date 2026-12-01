# HERMES evaluation results

This folder contains the saved training history, validation and test classification reports, and test plots for HERMES. The per-class sample counts in both reports match their respective partitions in the released split manifest. [Model artifacts and split manifest](https://github.com/omer10b/Sign-Language-Recognition/releases/tag/v0.1.0)

## Recorded metrics

| Split | Images | Correct predictions | Top-1 accuracy | Macro recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 55,407 | 54,941 | **99.16%** | 99.16% | 0.98814 | 0.99161 |
| Test | 55,408 | 52,362 | **94.50%** | 94.48% | 0.92642 | 0.94572 |

The saved training history spans 12 epochs of head training and six epochs of fine-tuning. The highest recorded validation Top-1 accuracy was 99.16% at epoch 18. Top-3 validation accuracy was 99.91% at that epoch.

Macro recall gives each of the 35 labels equal weight. The test report provides aggregate Top-1 metrics. Its checkpoint identity and Top-3 accuracy are unspecified.

## Reports

| File | Contents |
| --- | --- |
| [Training history](HERMES_training_history.csv) | Epoch-by-epoch loss, accuracy, Top-3 accuracy, and learning rate |
| [Validation classification report](HERMES_validation_classification_report.csv) | Per-class precision, recall, F1, and sample counts on the validation split |
| [Test classification report](HERMES_test_classification_report.csv) | Per-class precision, recall, F1, and sample counts on the test split |

## Test confusion matrix

Rows show true classes and columns show predicted classes. Each row is normalized by its true class count.

![Row-normalized confusion matrix for the 35 test classes](HERMES_test_confusion_matrix.webp)

## Test diagnostics

The first panel shows the fraction of correctly classified examples in each class. The second shows the distributions of model confidence for correct and incorrect predictions.

![Per-class test recall and prediction confidence distributions](HERMES_test_diagnostics.webp)
