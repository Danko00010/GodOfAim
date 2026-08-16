# src/wpreal/core/camera.py

import threading
import time
import dxcam
import numpy as np
from typing import Optional


class CameraCapture:

    def __init__(self, fps: int = 60):
        self.fps = fps
        self._running = False
        self._latest_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._camera = None
        self._capture_count = 0
        self._capture_time = time.time()
        self._capture_fps = 0

    def start(self):
        self._running = True
        self._camera = dxcam.create(output_color="BGR")
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def stop(self):
        self._running = False

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_fps(self) -> int:

        return self._capture_fps

    def _capture_loop(self):
        next_frame_time = time.perf_counter()
        frame_interval = 1.0 / self.fps

        while self._running:
            current_time = time.perf_counter()
            if current_time < next_frame_time:
                time.sleep(0.001)
                continue

            frame = self._camera.grab()
            if frame is not None:
                with self._lock:
                    self._latest_frame = frame

            self._capture_count += 1
            now = time.time()
            if now - self._capture_time >= 1.0:
                self._capture_fps = self._capture_count
                self._capture_count = 0
                self._capture_time = now

            next_frame_time += frame_interval
            if next_frame_time < time.perf_counter():
                next_frame_time = time.perf_counter() + frame_interval