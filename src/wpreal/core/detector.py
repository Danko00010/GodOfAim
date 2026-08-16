import time
import cv2
import numpy as np
import onnxruntime as ort
from typing import List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


class YOLODetector:
    def __init__(self, model_path: str, confidence: float = 0.5, image_size: int = 640):
        self.session = ort.InferenceSession(model_path)
        self.confidence = confidence
        self.image_size = image_size
        self._yolo_count = 0
        self._yolo_time = time.time()
        self._yolo_fps = 0

        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

        if self.input_shape[2] != image_size or self.input_shape[3] != image_size:
            print(f"⚠️ Модель ожидает {self.input_shape[2]}x{self.input_shape[3]}, "
                  f"конфиг: {image_size}. Используем размер модели.")
            self.image_size = self.input_shape[2]

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None:
            return []

        try:
            h, w = frame.shape[:2]

            # BGR → RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb_frame, (self.image_size, self.image_size))
            input_tensor = resized.astype(np.float32) / 255.0
            input_tensor = np.transpose(input_tensor, (2, 0, 1))
            input_tensor = np.expand_dims(input_tensor, axis=0)

            outputs = self.session.run(None, {self.input_name: input_tensor})
            output = outputs[0]  # (1, 5, 8400)

            if not hasattr(self, '_logged_shape'):
                print(f"\n📊 Формат выхода: {output.shape}")
                print(f"   Первые 5 conf: {output[0, 4, :5]}")
                self._logged_shape = True

            detections = []
            dets = output

            if len(dets.shape) == 3 and dets.shape[1] == 5:
                for i in range(dets.shape[2]):
                    conf = dets[0, 4, i]
                    if conf > self.confidence:
                        # Модель выдаёт xywh (центр, ширина, высота) → конвертируем в xyxy
                        cx = dets[0, 0, i]
                        cy = dets[0, 1, i]
                        bw = dets[0, 2, i]
                        bh = dets[0, 3, i]

                        x1 = int((cx - bw / 2) * w / self.image_size)
                        y1 = int((cy - bh / 2) * h / self.image_size)
                        x2 = int((cx + bw / 2) * w / self.image_size)
                        y2 = int((cy + bh / 2) * h / self.image_size)

                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)

                        detections.append(Detection(
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            confidence=float(conf),
                            class_id=0
                        ))

            # Отладка раз в 3 сек
            if not hasattr(self, '_last_debug_time'):
                self._last_debug_time = 0
            current_time = time.time()
            if current_time - self._last_debug_time > 3.0:
                self._last_debug_time = current_time
                if detections:
                    print(f"✅ Найдено {len(detections)} объектов")
                    for d in detections[:2]:
                        print(f"   Бокс: ({d.x1},{d.y1})→({d.x2},{d.y2}), conf={d.confidence:.3f}")
                else:
                    max_conf = float(np.max(dets[0, 4, :]))
                    print(f"❌ Не найдено. Макс. уверенность: {max_conf:.4f} (порог: {self.confidence})")

            self._yolo_count += 1
            now = time.time()
            if now - self._yolo_time >= 1.0:
                self._yolo_fps = self._yolo_count
                self._yolo_count = 0
                self._yolo_time = now

            return detections

        except Exception as e:
            print(f"❌ Ошибка в detect: {e}")
            import traceback
            traceback.print_exc()
            return []

    def get_fps(self) -> int:
        return self._yolo_fps