"""Webcam capture module using OpenCV."""

import cv2
import threading
import platform


class Camera:
    """Thread-safe webcam video capture."""

    def __init__(self, source=0, width=640, height=480):
        self.source = source
        self._width = width
        self._height = height
        self._cap = None
        self._lock = threading.Lock()
        self.is_running = False

    def start(self):
        """Open the webcam and configure resolution."""
        # Use DirectShow backend on Windows for faster startup
        if platform.system() == "Windows":
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(self.source)

        if not self._cap.isOpened():
            # Fallback: try default backend
            self._cap = cv2.VideoCapture(self.source)

        if not self._cap.isOpened():
            raise RuntimeError(
                "Cannot open webcam. Check that it is connected and not in use by another app."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self.is_running = True

    def read_frame(self):
        """Read a single frame. Returns the BGR frame or None."""
        if not self.is_running or self._cap is None:
            return None
        with self._lock:
            ret, frame = self._cap.read()
            return frame if ret else None

    def stop(self):
        """Release the webcam resource."""
        self.is_running = False
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def __del__(self):
        self.stop()
