"""Exercise webcam preprocessing and the camera loop without a physical device."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from hermes import webcam


def detection(*points):
    """Build the hand-landmark fields returned by MediaPipe."""
    landmarks = [SimpleNamespace(x=x, y=y) for x, y in points]
    return SimpleNamespace(left_hand_landmarks=landmarks, right_hand_landmarks=[])


class WebcamTests(unittest.TestCase):
    def test_preprocessing_resizes_and_converts_bgr_to_rgb(self):
        frame = np.full((6, 4, 3), (10, 20, 30), dtype=np.uint8)
        batch = webcam.preprocess_frame(frame, (8, 8))
        self.assertEqual(batch.shape, (1, 8, 8, 3))
        self.assertEqual(batch.dtype, np.float32)
        np.testing.assert_array_equal(batch[0, 0, 0], [30, 20, 10])

    def test_partial_crop_is_padded_and_invalid_detections_are_skipped(self):
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        crop, box = webcam.get_hand_region(frame, detection((0.02, 0.02), (0.2, 0.22)))
        self.assertEqual(crop.shape[0], crop.shape[1])
        self.assertEqual(box[:2], (0, 0))
        for landmarks in (
            detection(),
            detection((-0.7, 0.3), (-0.4, 0.5)),
            detection((np.nan, 0.5)),
        ):
            self.assertEqual(webcam.get_hand_region(frame, landmarks), (None, None))

    def test_overlay_skips_connections_to_invalid_landmarks(self):
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        landmarks = detection((0.3, 0.5), (np.inf, 0.6)).left_hand_landmarks
        connection = SimpleNamespace(start=0, end=1)
        with (
            patch.object(webcam.cv2, "line") as line,
            patch.object(webcam.cv2, "circle") as circle,
        ):
            webcam.draw_landmarks(frame, landmarks, [connection], (0, 0, 0), (0, 0, 0), 1, 1, 2)
        line.assert_not_called()
        circle.assert_called_once()

    def test_camera_is_released_even_when_capturing_a_frame_fails(self):
        camera = Mock()
        camera.isOpened.return_value = True
        camera.read.return_value = (False, None)
        model = Mock(input_shape=(None, 224, 224, 3))
        with tempfile.TemporaryDirectory() as directory:
            task = Path(directory) / "holistic.task"
            task.touch()
            with (
                patch.object(webcam.cv2, "VideoCapture", return_value=camera),
                patch.object(webcam.cv2, "namedWindow"),
                patch.object(webcam.cv2, "setWindowProperty"),
                patch.object(webcam.cv2, "resizeWindow"),
                patch.object(webcam.cv2, "moveWindow"),
                patch.object(webcam.cv2, "destroyAllWindows") as close,
                patch.object(
                    webcam.mp_vision.HolisticLandmarker, "create_from_options"
                ) as landmarker,
            ):
                landmarker.return_value.__enter__ = Mock(return_value=Mock())
                landmarker.return_value.__exit__ = Mock(return_value=False)
                with self.assertRaisesRegex(RuntimeError, "Could not read a frame"):
                    webcam.run_realtime_recognition(model, ["A"], landmarker_path=task)
        camera.release.assert_called_once()
        close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
