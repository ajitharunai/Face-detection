# AI Facial Reaction Detector

A real-time desktop application that detects facial expressions through your webcam using OpenCV, TensorFlow/Keras, Pillow, and Tkinter.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)

## Detected Expressions

| Emotion   | Color Indicator |
|-----------|----------------|
| Happy     | Green          |
| Sad       | Orange         |
| Angry     | Red            |
| Surprise  | Yellow         |
| Fear      | Purple         |
| Disgust   | Dark Orange    |
| Neutral   | Gray           |

---

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────────┐     ┌──────────┐
│   Camera    │────▶│ FaceDetector │────▶│ ExpressionPredictor │────▶│    UI    │
│  (OpenCV)   │     │(Haar cascade)│     │  (Keras mini-XCEP)  │     │(Tkinter) │
└─────────────┘     └──────────────┘     └─────────────────────┘     └──────────┘
```

| Module         | Responsibility                                      |
|----------------|-----------------------------------------------------|
| `camera.py`    | Thread-safe webcam capture and release               |
| `detector.py`  | Face detection via OpenCV Haar cascade classifier    |
| `predictor.py` | Emotion classification using a pretrained Keras CNN  |
| `utils.py`     | Drawing overlays (Pillow) and image conversion       |
| `ui.py`        | Tkinter dark-themed GUI with video canvas            |
| `main.py`      | Application entry point                              |

**Model**: The app uses the mini-XCEPTION model (~60K params) trained on the FER2013 dataset, which ships with the [`fer`](https://pypi.org/project/fer/) package. No manual model download is needed — the model is loaded automatically from the installed package.

---

## Project Structure

```
Face detection/
├── app/
│   ├── __init__.py       # Package init
│   ├── main.py           # Entry point
│   ├── ui.py             # Tkinter GUI
│   ├── camera.py         # Webcam capture
│   ├── detector.py       # Face detection
│   ├── predictor.py      # Emotion prediction
│   └── utils.py          # Drawing & conversion utilities
├── models/               # Optional: place custom .hdf5 models here
├── assets/               # App assets (icons, images)
├── tests/                # Unit tests
├── requirements.txt
├── run.py                # Convenience runner
└── README.md
```

---

## Setup

### 1. Create a Virtual Environment

**Windows (PowerShell):**
```powershell
cd "D:\Face detection"
python -m venv venv
venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
cd "D:\Face detection"
python -m venv venv
venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
cd "Face detection"
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note**: TensorFlow and its dependencies may take a few minutes to install. The first run will also be slower as TensorFlow initializes.

### 3. Run the Application

```bash
python run.py
```

Or equivalently:
```bash
python app/main.py
```

---

## Usage

1. Click **▶ Start Camera** — the webcam feed will appear after the model finishes loading.
2. Face the camera — detected faces will be outlined with a colored rectangle showing the predicted emotion and confidence score.
3. A mini bar chart next to each face shows all emotion probabilities.
4. Click **■ Stop Camera** to pause.
5. Close the window to exit; all resources are cleaned up automatically.

---

## Model Details

| Property       | Value                                        |
|----------------|----------------------------------------------|
| Architecture   | Mini-XCEPTION (depthwise separable convolutions) |
| Parameters     | ~60,000                                      |
| Training Data  | FER2013 (35,887 grayscale 48×48 images)      |
| Classes        | 7 (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) |
| Source Package | [`fer`](https://pypi.org/project/fer/)       |

**Why not train from scratch?** For a beginner-friendly project focused on real-time inference, using a proven pretrained model is more practical. Training on FER2013 from scratch yields similar accuracy but adds complexity with no real benefit for this use case.

### Using a Custom Model

Place your Keras `.hdf5` model file in the `models/` directory as `emotion_model.hdf5`. The predictor will use it automatically. Requirements:
- Input shape: `(1, 48, 48, 1)` — batch of grayscale 48×48 images
- Output: 7 softmax probabilities in order: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Cannot open webcam" | Check webcam connection; close other apps using it |
| "Emotion model not found" | Run `pip install fer` to get the bundled model |
| TensorFlow warnings on startup | Normal — TF logs are suppressed but some may appear |
| Low FPS | Close other GPU-heavy apps; reduce window size in `ui.py` |
| No face detected | Improve lighting; face the camera directly |

---

## Future Improvements

1. **Better model**: Replace mini-XCEPTION with a more accurate model (e.g., EfficientNet-B0 fine-tuned on AffectNet).
2. **GPU acceleration**: Use TensorFlow-GPU or ONNX Runtime for faster inference.
3. **Emotion timeline**: Add a chart showing emotion changes over time.
4. **Screenshot/recording**: Add buttons to capture screenshots or record sessions.
5. **Multi-face tracking**: Assign IDs to faces for persistent tracking across frames.
6. **Confidence threshold**: Add a slider to filter out low-confidence predictions.
7. **Notification system**: Alert when a specific emotion is detected (e.g., distress detection).
8. **DeepFace integration**: Optionally use [DeepFace](https://github.com/serengil/deepface) for age, gender, and race analysis alongside emotion.
9. **PyInstaller packaging**: Bundle as a standalone `.exe` for distribution.
10. **Unit tests**: Add tests with mocked camera feeds for CI/CD.

---

## License

This project is for educational purposes. The emotion model is provided by the [fer](https://github.com/justinshenk/fer) package under the MIT License.
