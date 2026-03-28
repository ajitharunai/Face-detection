"""Utility functions for drawing overlays and image conversion."""

import cv2
from PIL import Image, ImageTk

# BGR colors for each emotion
EMOTION_COLORS = {
    "Angry":    (0, 0, 255),
    "Disgust":  (0, 140, 255),
    "Fear":     (200, 0, 200),
    "Happy":    (0, 220, 0),
    "Sad":      (255, 160, 0),
    "Surprise": (0, 230, 230),
    "Neutral":  (180, 180, 180),
    "Contempt": (128, 0, 128),
}


def draw_detection(frame, x, y, w, h, emotion, confidence):
    """Draw a colored rectangle around a face and label it with the emotion."""
    color = EMOTION_COLORS.get(emotion, (255, 255, 255))

    # Face bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Label with background
    label = f"{emotion} ({confidence:.0%})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale, thickness = 0.65, 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 4, y), color, cv2.FILLED)
    cv2.putText(frame, label, (x + 2, y - 6), font, font_scale, (0, 0, 0), thickness)

    return frame


def draw_scores_panel(frame, scores, x, y, w, h):
    """Draw a small bar chart of all emotion scores next to the face."""
    panel_x = x + w + 8
    panel_y = y
    bar_max_w = 80
    row_h = 18

    for i, (emotion, score) in enumerate(sorted(scores.items(), key=lambda v: -v[1])):
        ey = panel_y + i * row_h
        if ey + row_h > frame.shape[0]:
            break

        color = EMOTION_COLORS.get(emotion, (180, 180, 180))
        bar_w = int(score * bar_max_w)

        cv2.rectangle(frame, (panel_x, ey + 2), (panel_x + bar_w, ey + row_h - 2), color, cv2.FILLED)
        cv2.putText(
            frame, f"{emotion[:3]} {score:.0%}",
            (panel_x + bar_max_w + 4, ey + row_h - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1,
        )
    return frame


def frame_to_tkimage(frame, target_size=None):
    """Convert an OpenCV BGR frame to a Tkinter-compatible PhotoImage."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    if target_size:
        img = img.resize(target_size, Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(image=img)
