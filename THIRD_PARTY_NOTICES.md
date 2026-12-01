# Third-party notices

## MediaPipe Holistic Landmarker

HERMES uses the Google MediaPipe Holistic Landmarker FP16 task bundle to find hand landmarks in video. The `holistic_landmarker.task` included in the v0.1.0 model archive matches the SHA-256 published by LiteRT. The bundle is distributed under the Apache License 2.0. [Official documentation](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker) · [Model card and provenance](https://huggingface.co/litert-community/MediaPipe-HolisticLandmarker) · [Apache 2.0 license text](licenses/Apache-2.0.txt)

SHA-256: `e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8`

## Training initialization and dependencies

Training initializes EfficientNetV2B2 from the ImageNet weights distributed by Keras. The pinned Python dependencies retain their own licenses. [Keras EfficientNetV2 documentation](https://keras.io/api/applications/efficientnet_v2/)

The HERMES training-image provenance and reuse terms are unverified. The source repository has no project-wide software license.
