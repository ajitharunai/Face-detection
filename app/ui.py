"""Tkinter GUI for the AI Facial Reaction Detector."""

import tkinter as tk
from tkinter import ttk
import threading

from app.camera import Camera
from app.detector import FaceDetector
from app.predictor import ExpressionPredictor
from app.utils import draw_detection, draw_scores_panel, frame_to_tkimage


class App:
    """Main application window with webcam feed and expression detection."""

    WINDOW_TITLE = "AI Facial Reaction Detector"
    VIDEO_W = 640
    VIDEO_H = 480
    FRAME_DELAY_MS = 33  # ~30 FPS

    def __init__(self):
        self._root = tk.Tk()
        self._root.title(self.WINDOW_TITLE)
        self._root.resizable(False, False)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._camera = Camera()
        self._detector = FaceDetector()
        self._predictor = None  # lazy-loaded on first camera start
        self._is_processing = False
        self._tk_image = None  # prevent garbage collection

        self._build_ui()
        self._set_status("Ready — click Start Camera to begin")

    # ── UI construction ──────────────────────────────────────────────

    def _build_ui(self):
        bg = "#1e1e2e"
        self._root.configure(bg=bg)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=bg)
        style.configure("TLabel", background=bg, foreground="#cdd6f4", font=("Segoe UI", 11))
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"), foreground="#89b4fa")
        style.configure("Status.TLabel", font=("Segoe UI", 10), foreground="#a6adc8")

        main = ttk.Frame(self._root, padding=15)
        main.pack(fill=tk.BOTH, expand=True)

        # Title
        ttk.Label(main, text=self.WINDOW_TITLE, style="Title.TLabel").pack(pady=(0, 10))

        # Video canvas
        self._canvas = tk.Canvas(
            main, width=self.VIDEO_W, height=self.VIDEO_H,
            bg="#181825", highlightthickness=1, highlightbackground="#45475a",
        )
        self._canvas.pack(pady=5)
        self._draw_placeholder()

        # Buttons
        btn_frame = ttk.Frame(main)
        btn_frame.pack(pady=10)

        self._btn_start = tk.Button(
            btn_frame, text="\u25B6  Start Camera", command=self._start_camera,
            bg="#a6e3a1", fg="#1e1e2e", font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT, padx=20, pady=8, cursor="hand2",
        )
        self._btn_start.pack(side=tk.LEFT, padx=8)

        self._btn_stop = tk.Button(
            btn_frame, text="\u25A0  Stop Camera", command=self._stop_camera,
            bg="#f38ba8", fg="#1e1e2e", font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT, padx=20, pady=8, cursor="hand2", state=tk.DISABLED,
        )
        self._btn_stop.pack(side=tk.LEFT, padx=8)

        # Status
        self._status_var = tk.StringVar()
        ttk.Label(main, textvariable=self._status_var, style="Status.TLabel").pack(pady=(5, 0))

    def _draw_placeholder(self):
        self._canvas.delete("all")
        self._canvas.create_text(
            self.VIDEO_W // 2, self.VIDEO_H // 2,
            text="Camera Off", fill="#6c7086", font=("Segoe UI", 20),
        )

    def _set_status(self, text):
        self._status_var.set(text)

    # ── Camera lifecycle ─────────────────────────────────────────────

    def _start_camera(self):
        self._btn_start.config(state=tk.DISABLED)
        self._set_status("Starting camera...")
        threading.Thread(target=self._init_and_run, daemon=True).start()

    def _init_and_run(self):
        """Initialize predictor (slow) and start camera — runs in a background thread."""
        try:
            if self._predictor is None:
                self._root.after(0, self._set_status, "Loading emotion model (first time may be slow)...")
                self._predictor = ExpressionPredictor()

            self._camera.start()
            self._is_processing = True
            self._root.after(0, self._on_camera_ready)
            self._root.after(0, self._process_frame)
        except Exception as e:
            self._root.after(0, self._on_error, str(e))

    def _on_camera_ready(self):
        self._btn_stop.config(state=tk.NORMAL)
        self._set_status("Camera active — detecting expressions...")

    def _on_error(self, msg):
        self._set_status(f"Error: {msg}")
        self._btn_start.config(state=tk.NORMAL)
        self._btn_stop.config(state=tk.DISABLED)
        self._is_processing = False

    def _stop_camera(self):
        self._is_processing = False
        self._camera.stop()
        self._btn_start.config(state=tk.NORMAL)
        self._btn_stop.config(state=tk.DISABLED)
        self._draw_placeholder()
        self._set_status("Camera stopped")

    # ── Frame processing loop ────────────────────────────────────────

    def _process_frame(self):
        if not self._is_processing:
            return

        frame = self._camera.read_frame()
        if frame is not None:
            faces, gray = self._detector.detect(frame)

            for (x, y, w, h) in faces:
                face_crop = gray[y:y + h, x:x + w]
                if face_crop.size == 0:
                    continue
                try:
                    emotion, confidence, scores = self._predictor.predict(face_crop)
                    draw_detection(frame, x, y, w, h, emotion, confidence)
                    draw_scores_panel(frame, scores, x, y, w, h)
                except Exception:
                    pass

            if faces:
                self._set_status(f"Tracking {len(faces)} face(s)")
            else:
                self._set_status("No face detected — look at the camera")

            self._tk_image = frame_to_tkimage(frame, (self.VIDEO_W, self.VIDEO_H))
            self._canvas.delete("all")
            self._canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_image)

        self._root.after(self.FRAME_DELAY_MS, self._process_frame)

    # ── Cleanup ──────────────────────────────────────────────────────

    def _on_close(self):
        self._is_processing = False
        self._camera.stop()
        self._root.destroy()

    def run(self):
        """Start the Tkinter main loop."""
        self._root.mainloop()
