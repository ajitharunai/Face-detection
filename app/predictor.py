"""Facial expression prediction module using OpenCV DNN.

Uses the FERPlus emotion model (ONNX format) from the ONNX Model Zoo,
loaded via OpenCV's built-in DNN module — no TensorFlow or ONNX Runtime needed.
"""

import os
import sys
import urllib.request
import cv2
import numpy as np


_MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
)

_FERPLUS_LABELS = [
    "Neutral", "Happy", "Surprise", "Sad",
    "Angry", "Disgust", "Fear", "Contempt",
]


class ExpressionPredictor:
    """Predicts facial expressions from grayscale face crops.

    Model loading priority:
        1. Explicit path passed to constructor
        2. models/emotion-ferplus-8.onnx in project root
        3. Auto-download from ONNX Model Zoo
    """

    EMOTIONS = _FERPLUS_LABELS
    INPUT_SIZE = (64, 64)

    def __init__(self, model_path=None):
        path = self._resolve_model_path(model_path)
        self._net = cv2.dnn.readNetFromONNX(path)

    def _resolve_model_path(self, model_path=None):
        """Find an existing model file, or download one."""
        if model_path and os.path.exists(model_path):
            return model_path

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        local_model = os.path.join(project_root, "models", "emotion-ferplus-8.onnx")
        if os.path.exists(local_model):
            return local_model

        # Auto-download
        print("Emotion model not found locally. Downloading (~34 MB)...")
        os.makedirs(os.path.dirname(local_model), exist_ok=True)
        try:
            self._download(local_model)
            print("Download complete.")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download emotion model: {exc}\n"
                "You can manually download from:\n"
                f"  {_MODEL_URL}\n"
                f"and place it at: {local_model}"
            ) from exc
        return local_model

    @staticmethod
    def _download(dest_path):
        """Download the model with a progress indicator."""
        def _progress(block, block_size, total):
            done = block * block_size
            pct = min(done * 100 // total, 100) if total > 0 else 0
            bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
            sys.stdout.write(f"\r  [{bar}] {pct}%")
            sys.stdout.flush()

        urllib.request.urlretrieve(_MODEL_URL, dest_path, reporthook=_progress)
        print()

    def predict(self, gray_face):
        """Predict emotion from a grayscale face crop.

        Args:
            gray_face: numpy array (H, W) of a detected face in grayscale

        Returns:
            emotion: str label (e.g. "Happy")
            confidence: float 0-1
            scores: dict mapping each emotion to its probability
        """
        face = cv2.resize(gray_face, self.INPUT_SIZE)
        blob = cv2.dnn.blobFromImage(
            face, scalefactor=1.0 / 255.0, size=self.INPUT_SIZE,
            mean=0, swapRB=False, crop=False,
        )

        self._net.setInput(blob)
        raw = self._net.forward()[0]

        # Softmax
        exp = np.exp(raw - np.max(raw))
        probs = exp / exp.sum()

        emotion_idx = int(np.argmax(probs))
        emotion = self.EMOTIONS[emotion_idx]
        confidence = float(probs[emotion_idx])

        scores = {
            e: round(float(p), 4)
            for e, p in zip(self.EMOTIONS, probs)
        }
        return emotion, confidence, scores
