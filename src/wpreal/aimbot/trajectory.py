# src/wpreal/aimbot/trajectory.py

import numpy as np
import onnxruntime as ort
from typing import List, Tuple, Optional


class TrajectoryGenerator:

    def __init__(self, model_path: Optional[str] = None, screen_width: int = 1920, screen_height: int = 1080):
        self.session = None
        self.screen_width = screen_width
        self.screen_height = screen_height

        if model_path:
            try:
                self.session = ort.InferenceSession(model_path)
                print(" Модель траекторий загружена")
            except Exception as e:
                print(f" Ошибка загрузки модели траекторий: {e}")
                print("Будет использовано линейное наведение")

    def generate(self, start: Tuple[int, int], end: Tuple[int, int]) -> List[Tuple[int, int]]:

        if self.session is None:
            return [start, end]

        # Нормализация
        norm_start = self._normalize(start)
        norm_end = self._normalize(end)

        input_data = np.array([norm_start, norm_end], dtype=np.float32)
        input_tensor = input_data.reshape(1, 2, 2)
        outputs = self.session.run(None, {"lstm_input": input_tensor})
        raw_trajectory = outputs[0][0]

        # Денормализация
        trajectory = [
            self._denormalize(p)
            for p in raw_trajectory
        ]

        if len(trajectory) > 0 and trajectory[-1] != end:
            trajectory.append(end)

        return trajectory

    def _normalize(self, point: Tuple[int, int]) -> List[float]:
        return [
            (point[0] / (self.screen_width / 2)) - 1,
            (point[1] / (self.screen_height / 2)) - 1
        ]

    def _denormalize(self, point: List[float]) -> Tuple[int, int]:

        x = int(((point[0] + 1) / 2) * self.screen_width)
        y = int(((point[1] + 1) / 2) * self.screen_height)
        return (x, y)