"""Run the original HERMES webcam demo using MediaPipe hand landmarks."""

import logging
import sys
import time
from collections import deque
from math import isfinite

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .config import CLASS_NAMES_PATH, HEAD_CHECKPOINT_PATH, HOLISTIC_MODEL_PATH, OUTPUT_DIRECTORY
from .data import load_class_names_from_file
from .model import load_head_checkpoint
from .webcam_overlay import draw_landmarks, render_overlay

logger = logging.getLogger(__name__)


def preprocess_frame(frame, image_size):
    """
    Convert a BGR webcam frame into a model-ready RGB batch of size 1.
    Parameters: frame, image_size
    Returns: np.ndarray
    """

    resized_frame = cv2.resize(frame, image_size)
    rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    batch = np.expand_dims(rgb_frame, axis=0).astype("float32")

    return batch


def get_hand_region(frame, holistic_results):
    """
    Find a square region around one detected hand.
    If two hands are detected, use the larger hand.
    """

    frame_height, frame_width = frame.shape[:2]

    hand_landmarks_list = [
        holistic_results.left_hand_landmarks,
        holistic_results.right_hand_landmarks,
    ]
    detected_hands = []

    for hand_landmarks in hand_landmarks_list:
        if not hand_landmarks:
            continue

        points = []

        for landmark in hand_landmarks:
            if isfinite(landmark.x) and isfinite(landmark.y):
                # Bound off-frame coordinates before calculating the padded crop.
                x = int(max(-1.0, min(2.0, landmark.x)) * frame_width)
                y = int(max(-1.0, min(2.0, landmark.y)) * frame_height)
                points.append((x, y))

        if not points:
            continue

        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]

        minimum_x = min(x_values)
        maximum_x = max(x_values)
        minimum_y = min(y_values)
        maximum_y = max(y_values)

        if maximum_x < 0 or maximum_y < 0 or minimum_x >= frame_width or minimum_y >= frame_height:
            continue

        hand_width = maximum_x - minimum_x
        hand_height = maximum_y - minimum_y
        hand_area = hand_width * hand_height

        detected_hands.append(
            {
                "minimum_x": minimum_x,
                "maximum_x": maximum_x,
                "minimum_y": minimum_y,
                "maximum_y": maximum_y,
                "area": hand_area,
            }
        )

    if not detected_hands:
        return None, None

    selected_hand = max(detected_hands, key=lambda hand: hand["area"])

    minimum_x = selected_hand["minimum_x"]
    maximum_x = selected_hand["maximum_x"]
    minimum_y = selected_hand["minimum_y"]
    maximum_y = selected_hand["maximum_y"]

    region_width = maximum_x - minimum_x
    region_height = maximum_y - minimum_y

    padding = int(max(region_width, region_height, 40) * 0.20)

    minimum_x -= padding
    maximum_x += padding
    minimum_y -= padding
    maximum_y += padding

    center_x = (minimum_x + maximum_x) // 2
    center_y = (minimum_y + maximum_y) // 2

    square_size = max(maximum_x - minimum_x, maximum_y - minimum_y)
    half_size = square_size // 2

    square_minimum_x = center_x - half_size
    square_maximum_x = center_x + half_size
    square_minimum_y = center_y - half_size
    square_maximum_y = center_y + half_size

    clipped_minimum_x = max(0, square_minimum_x)
    clipped_maximum_x = min(frame_width, square_maximum_x)
    clipped_minimum_y = max(0, square_minimum_y)
    clipped_maximum_y = min(frame_height, square_maximum_y)

    if clipped_maximum_x <= clipped_minimum_x or clipped_maximum_y <= clipped_minimum_y:
        return None, None

    cropped_region = frame[clipped_minimum_y:clipped_maximum_y, clipped_minimum_x:clipped_maximum_x]
    top_border = max(0, -square_minimum_y)
    bottom_border = max(0, square_maximum_y - frame_height)
    left_border = max(0, -square_minimum_x)
    right_border = max(0, square_maximum_x - frame_width)

    cropped_region = cv2.copyMakeBorder(
        cropped_region,
        top_border,
        bottom_border,
        left_border,
        right_border,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    bounding_box = (clipped_minimum_x, clipped_minimum_y, clipped_maximum_x, clipped_maximum_y)

    return cropped_region, bounding_box


def run_realtime_recognition(model, class_names, *, landmarker_path=HOLISTIC_MODEL_PATH):
    """Capture webcam video, isolate a hand, and classify it in real time."""
    confidence_threshold = 0.60
    prediction_interval = 3
    prediction_history = deque(maxlen=5)

    classification_update_seconds = 2.5
    last_classification_update = time.perf_counter() - classification_update_seconds

    predicted_label = "No hands detected"
    predicted_confidence = 0.0
    top3_predictions = []

    stable_label = "Waiting..."
    stable_confidence = 0.0
    stable_top3_predictions = []

    frame_number = 0
    last_timestamp_ms = 0

    input_height = model.input_shape[1]
    input_width = model.input_shape[2]

    previous_frame_time = time.perf_counter()
    smoothed_fps = 0.0

    if not landmarker_path.is_file():
        raise FileNotFoundError(f"Missing MediaPipe model: {landmarker_path}")
    holistic_options = mp_vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(landmarker_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.50,
        min_face_landmarks_confidence=0.50,
        min_pose_detection_confidence=0.50,
        min_pose_landmarks_confidence=0.50,
        min_hand_landmarks_confidence=0.50,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(0, backend)
    if not camera.isOpened() and backend == cv2.CAP_DSHOW:
        camera.release()
        camera = cv2.VideoCapture(0)

    window_name = "HERMES - Real-Time Sign Recognition"
    window_open = False
    try:
        if not camera.isOpened():
            raise RuntimeError(
                "Could not open the webcam. Check camera access in your OS settings."
            )
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        with mp_vision.HolisticLandmarker.create_from_options(holistic_options) as holistic:
            window_width = 960
            window_height = 540

            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            window_open = True

            # Explicitly force NORMAL mode, never fullscreen.
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

            # Fixed window size.
            cv2.resizeWindow(window_name, window_width, window_height)

            # Position the window slightly away from the top-left corner.
            cv2.moveWindow(window_name, 30, 30)

            while True:
                success, frame = camera.read()

                if not success or frame is None or frame.size == 0:
                    raise RuntimeError("Could not read a frame from the webcam.")

                # ====================================================
                # FPS
                # ====================================================

                current_frame_time = time.perf_counter()
                frame_time_difference = current_frame_time - previous_frame_time
                previous_frame_time = current_frame_time

                if frame_time_difference > 0:
                    current_fps = 1.0 / frame_time_difference

                    if smoothed_fps == 0.0:
                        smoothed_fps = current_fps
                    else:
                        smoothed_fps = 0.90 * smoothed_fps + 0.10 * current_fps

                # Mirror webcam.
                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame = np.ascontiguousarray(rgb_frame)

                mediapipe_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                current_timestamp_ms = int(time.monotonic_ns() // 1_000_000)
                timestamp_ms = max(current_timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                holistic_results = holistic.detect_for_video(mediapipe_image, timestamp_ms)

                hand_region, hand_box = get_hand_region(frame, holistic_results)

                frame_number += 1

                # ====================================================
                # HERMES MODEL PREDICTION
                # ====================================================

                if hand_region is not None:
                    if frame_number % prediction_interval == 0:
                        model_input = preprocess_frame(hand_region, (input_width, input_height))

                        probabilities = model(model_input, training=False).numpy()[0]

                        prediction_history.append(probabilities)

                        average_probabilities = np.mean(prediction_history, axis=0)
                        current_time = time.perf_counter()

                        # Update the visible result only every 2.5 seconds.
                        if (
                            current_time - last_classification_update
                            >= classification_update_seconds
                        ):
                            predicted_index = int(np.argmax(average_probabilities))

                            stable_label = str(class_names[predicted_index])
                            stable_confidence = float(average_probabilities[predicted_index])

                            number_of_predictions = min(3, len(average_probabilities))
                            top_indices = np.argsort(average_probabilities)[
                                -number_of_predictions:
                            ][::-1]

                            stable_top3_predictions = []

                            for index in top_indices:
                                stable_top3_predictions.append(
                                    (str(class_names[index]), float(average_probabilities[index]))
                                )

                            last_classification_update = current_time

                        predicted_label = stable_label
                        predicted_confidence = stable_confidence
                        top3_predictions = stable_top3_predictions

                else:
                    predicted_label = "No hands detected"
                    predicted_confidence = 0.0
                    top3_predictions = []

                    stable_label = "Waiting..."
                    stable_confidence = 0.0
                    stable_top3_predictions = []

                    prediction_history.clear()

                    # New hand can receive an immediate first prediction.
                    last_classification_update = time.perf_counter() - classification_update_seconds

                # ====================================================
                # DRAW LANDMARKS
                # ====================================================

                draw_landmarks(
                    frame,
                    holistic_results.left_hand_landmarks,
                    mp_vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    (255, 0, 255),
                    (255, 100, 255),
                    2,
                    2,
                    3,
                )

                draw_landmarks(
                    frame,
                    holistic_results.right_hand_landmarks,
                    mp_vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    (0, 165, 255),
                    (0, 220, 255),
                    2,
                    2,
                    3,
                )

                display_frame = render_overlay(
                    frame,
                    hand_region,
                    hand_box,
                    predicted_label,
                    predicted_confidence,
                    top3_predictions,
                    smoothed_fps,
                    confidence_threshold,
                )
                cv2.imshow(window_name, display_frame)
                cv2.resizeWindow(window_name, window_width, window_height)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        if window_open:
            cv2.destroyAllWindows()


def webcam(*, output_dir=OUTPUT_DIRECTORY):
    """Load the saved class order and run live recognition."""
    class_names = load_class_names_from_file(output_dir / CLASS_NAMES_PATH.name)
    model = load_head_checkpoint(len(class_names), output_dir / HEAD_CHECKPOINT_PATH.name)
    logger.info("Loaded webcam classifier with %d classes", len(class_names))
    run_realtime_recognition(
        model, class_names, landmarker_path=output_dir / HOLISTIC_MODEL_PATH.name
    )
