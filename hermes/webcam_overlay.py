"""Draw the OpenCV webcam display."""

import time

import cv2
import numpy as np

COLOR_PANEL = (28, 28, 34)
COLOR_TEXT = (245, 245, 245)
COLOR_TEXT_SECONDARY = (175, 175, 185)
COLOR_SUCCESS = (80, 210, 110)
COLOR_WARNING = (0, 165, 255)
COLOR_ACCENT = (235, 150, 70)
COLOR_ACCENT_SECONDARY = (220, 110, 200)
COLOR_BAR_BACKGROUND = (65, 65, 72)
COLOR_BORDER = (70, 70, 80)

TOP3_COLORS = [COLOR_ACCENT, (210, 170, 80), COLOR_ACCENT_SECONDARY]


def fill_rounded_rectangle(image, top_left, bottom_right, color, radius=18):
    """Draw a filled rectangle with rounded corners."""

    x1, y1 = top_left
    x2, y2 = bottom_right

    width = x2 - x1
    height = y2 - y1
    radius = min(radius, width // 2, height // 2)

    cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)

    cv2.circle(image, (x1 + radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
    cv2.circle(image, (x2 - radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
    cv2.circle(image, (x1 + radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
    cv2.circle(image, (x2 - radius, y2 - radius), radius, color, -1, cv2.LINE_AA)


def draw_rounded_panel(
    image,
    top_left,
    bottom_right,
    background_color,
    alpha=0.88,
    radius=18,
    border_color=None,
    border_width=2,
):
    """Draw a semi-transparent rounded panel."""

    overlay = image.copy()

    if border_color is not None:
        fill_rounded_rectangle(overlay, top_left, bottom_right, border_color, radius)

        x1, y1 = top_left
        x2, y2 = bottom_right

        inner_top_left = (x1 + border_width, y1 + border_width)
        inner_bottom_right = (x2 - border_width, y2 - border_width)

        fill_rounded_rectangle(
            overlay,
            inner_top_left,
            inner_bottom_right,
            background_color,
            max(1, radius - border_width),
        )

    else:
        fill_rounded_rectangle(overlay, top_left, bottom_right, background_color, radius)

    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, image)


def draw_confidence_bar(image, x, y, width, height, confidence, active_color):
    """Draw a confidence progress bar."""

    confidence = max(0.0, min(1.0, confidence))

    fill_rounded_rectangle(
        image, (x, y), (x + width, y + height), COLOR_BAR_BACKGROUND, radius=height // 2
    )

    filled_width = int(width * confidence)

    if filled_width > 0:
        fill_rounded_rectangle(
            image,
            (x, y),
            (x + max(filled_width, height), y + height),
            active_color,
            radius=height // 2,
        )


def draw_landmarks(
    frame,
    landmarks,
    connections,
    landmark_color,
    connection_color,
    landmark_thickness,
    connection_thickness,
    circle_radius,
):
    """Draw MediaPipe Tasks landmarks with OpenCV."""

    if not landmarks:
        return

    frame_height, frame_width = frame.shape[:2]
    landmark_points = {}
    for index, landmark in enumerate(landmarks):
        if np.isfinite(landmark.x) and np.isfinite(landmark.y):
            x = min(frame_width - 1, int(max(0, min(1, landmark.x)) * frame_width))
            y = min(frame_height - 1, int(max(0, min(1, landmark.y)) * frame_height))
            landmark_points[index] = (x, y)

    for connection in connections:
        start_index = connection.start
        end_index = connection.end

        if start_index not in landmark_points or end_index not in landmark_points:
            continue

        cv2.line(
            frame,
            landmark_points[start_index],
            landmark_points[end_index],
            connection_color,
            connection_thickness,
            cv2.LINE_AA,
        )

    for point in landmark_points.values():
        cv2.circle(frame, point, circle_radius, landmark_color, landmark_thickness, cv2.LINE_AA)


def render_overlay(
    frame,
    hand_region,
    hand_box,
    predicted_label,
    predicted_confidence,
    top3_predictions,
    smoothed_fps,
    confidence_threshold,
):
    """Render the prediction panels for one camera frame."""
    if predicted_confidence >= confidence_threshold:
        display_color = COLOR_SUCCESS
    else:
        display_color = COLOR_WARNING

    # ====================================================
    # HAND BOUNDING BOX
    # ====================================================

    if hand_box is not None:
        minimum_x, minimum_y, maximum_x, maximum_y = hand_box

        cv2.rectangle(
            frame, (minimum_x, minimum_y), (maximum_x, maximum_y), display_color, 3, cv2.LINE_AA
        )

        box_text_y = max(30, minimum_y - 12)

        cv2.putText(
            frame,
            f"{predicted_label} {predicted_confidence * 100:.1f}%",
            (minimum_x, box_text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            display_color,
            2,
            cv2.LINE_AA,
        )

    # ====================================================
    # UI BASE RESOLUTION
    # ====================================================

    display_frame = cv2.resize(frame, (960, 540))

    # ====================================================
    # FPS PANEL
    # ====================================================

    draw_rounded_panel(display_frame, (844, 16), (944, 54), COLOR_PANEL, 0.90, 12, COLOR_BORDER)

    cv2.putText(
        display_frame,
        "FPS",
        (855, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        COLOR_TEXT_SECONDARY,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        display_frame,
        f"{smoothed_fps:.1f}",
        (892, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )

    # ====================================================
    # HAND DETECTED UI
    # ====================================================

    if hand_region is not None:
        # Main prediction panel.
        draw_rounded_panel(display_frame, (16, 16), (406, 116), COLOR_PANEL, 0.90, 16, COLOR_BORDER)

        cv2.putText(
            display_frame,
            "DETECTED SIGN",
            (32, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            COLOR_TEXT_SECONDARY,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            display_frame,
            predicted_label,
            (32, 69),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            display_color,
            2,
            cv2.LINE_AA,
        )

        # Confidence bar.
        cv2.putText(
            display_frame,
            "CONFIDENCE",
            (32, 96),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            COLOR_TEXT_SECONDARY,
            1,
            cv2.LINE_AA,
        )

        confidence_bar_x = 115
        confidence_bar_y = 86
        confidence_bar_width = 185
        confidence_bar_height = 10

        draw_confidence_bar(
            display_frame,
            confidence_bar_x,
            confidence_bar_y,
            confidence_bar_width,
            confidence_bar_height,
            predicted_confidence,
            display_color,
        )

        cv2.putText(
            display_frame,
            f"{predicted_confidence * 100:.1f}%",
            (315, 97),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            display_color,
            1,
            cv2.LINE_AA,
        )

        # ====================================================
        # TOP-3 PREDICTIONS
        # ====================================================

        if top3_predictions:
            panel_x1 = 720
            panel_y1 = 72
            panel_x2 = 944
            panel_y2 = 215

            draw_rounded_panel(
                display_frame,
                (panel_x1, panel_y1),
                (panel_x2, panel_y2),
                COLOR_PANEL,
                0.90,
                15,
                COLOR_BORDER,
            )

            cv2.putText(
                display_frame,
                "TOP PREDICTIONS",
                (panel_x1 + 14, panel_y1 + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                COLOR_TEXT_SECONDARY,
                1,
                cv2.LINE_AA,
            )

            for rank, (label, confidence) in enumerate(top3_predictions):
                row_y = panel_y1 + 50 + rank * 34
                bar_color = TOP3_COLORS[min(rank, len(TOP3_COLORS) - 1)]

                cv2.putText(
                    display_frame,
                    f"{rank + 1}",
                    (panel_x1 + 14, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    COLOR_TEXT_SECONDARY,
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display_frame,
                    label,
                    (panel_x1 + 35, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    COLOR_TEXT,
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display_frame,
                    f"{confidence * 100:.1f}%",
                    (panel_x2 - 60, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    bar_color,
                    1,
                    cv2.LINE_AA,
                )

                draw_confidence_bar(
                    display_frame, panel_x1 + 35, row_y + 7, 160, 5, confidence, bar_color
                )

        # ====================================================
        # MODEL INPUT PREVIEW
        # ====================================================

        preview_size = 105
        preview_margin = 14

        hand_preview = cv2.resize(hand_region, (preview_size, preview_size))

        preview_x = preview_margin
        preview_y = display_frame.shape[0] - preview_size - preview_margin

        draw_rounded_panel(
            display_frame,
            (preview_x - 6, preview_y - 25),
            (preview_x + preview_size + 6, preview_y + preview_size + 6),
            COLOR_PANEL,
            0.90,
            12,
            COLOR_BORDER,
        )

        cv2.putText(
            display_frame,
            "MODEL INPUT",
            (preview_x, preview_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            COLOR_TEXT_SECONDARY,
            1,
            cv2.LINE_AA,
        )

        display_frame[
            preview_y : preview_y + preview_size, preview_x : preview_x + preview_size
        ] = hand_preview

    # ====================================================
    # NO HAND DETECTED
    # ====================================================

    else:
        pulse = 0.70 + 0.30 * ((np.sin(time.perf_counter() * 4.0) + 1.0) / 2.0)
        pulse_color = tuple(int(channel * pulse) for channel in COLOR_ACCENT)

        center_x = display_frame.shape[1] // 2
        center_y = display_frame.shape[0] // 2

        draw_rounded_panel(
            display_frame,
            (center_x - 180, center_y - 50),
            (center_x + 180, center_y + 50),
            COLOR_PANEL,
            0.80,
            18,
            COLOR_BORDER,
        )

        message = "SHOW YOUR HAND"
        text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0]
        message_x = center_x - text_size[0] // 2

        cv2.putText(
            display_frame,
            message,
            (message_x, center_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            pulse_color,
            2,
            cv2.LINE_AA,
        )

        sub_message = "Place a sign inside the camera view"
        sub_text_size = cv2.getTextSize(sub_message, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0]
        sub_message_x = center_x - sub_text_size[0] // 2

        cv2.putText(
            display_frame,
            sub_message,
            (sub_message_x, center_y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            COLOR_TEXT_SECONDARY,
            1,
            cv2.LINE_AA,
        )

    # Exit text.
    cv2.putText(
        display_frame,
        "Q  Exit",
        (890, 525),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        COLOR_TEXT_SECONDARY,
        1,
        cv2.LINE_AA,
    )
    return display_frame
