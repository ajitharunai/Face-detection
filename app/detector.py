"""Face detection module using OpenCV Haar cascade classifier."""

import cv2


class FaceDetector:
    """Detects faces in video frames."""

    def __init__(self, scale_factor=1.1, min_neighbors=5, min_size=(48, 48)):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)

        if self._cascade.empty():
            raise RuntimeError(
                f"Failed to load Haar cascade from {cascade_path}. "
                "Reinstall opencv-python."
            )

        self._scale_factor = scale_factor
        self._min_neighbors = min_neighbors
        self._min_size = min_size

    def detect(self, frame):
        """Detect faces in a BGR frame.

        Returns:
            faces: list of (x, y, w, h) tuples
            gray: grayscale version of the frame
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=self._min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        face_list = (
            [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
            if len(faces) > 0
            else []
        )
        return face_list, gray
