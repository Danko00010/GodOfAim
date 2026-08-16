# src/wpreal/core/detector.py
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
        # Инициализируем ONNX Runtime сессию
        self.session = ort.InferenceSession(model_path)
        self.confidence = confidence
        self.image_size = image_size
        self._yolo_count = 0
        self._yolo_time = time.time()
        self._yolo_fps = 0

        # Получаем информацию о входе модели (формат тензора)
        self.input_name = self.session.get_inputs()[0].name
        # Часто модели ожидают вход в формате (batch, channels, height, width)
        self.input_shape = self.session.get_inputs()[0].shape

        # Проверяем, что размер совпадает с конфигом
        if self.input_shape[2] != image_size or self.input_shape[3] != image_size:
            print(f"ВНИМАНИЕ: Модель ожидает размер {self.input_shape[2]}x{self.input_shape[3]}, "
                  f"но в конфиге указан {image_size}. Будет использован размер модели.")

    # src/wpreal/core/detector.py
    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None:
            return []

        try:
            # Предобработка
            h, w = frame.shape[:2]
            resized_frame = cv2.resize(frame, (self.image_size, self.image_size))
            input_tensor = resized_frame.astype(np.float32) / 255.0
            input_tensor = np.transpose(input_tensor, (2, 0, 1))
            input_tensor = np.expand_dims(input_tensor, axis=0)

            # Инференс
            outputs = self.session.run(None, {self.input_name: input_tensor})

            # Логируем структуру выходов (только первый раз)
            if not hasattr(self, '_logged_shape'):
                print(f"\n📊 Структура выходов модели:")
                for i, out in enumerate(outputs):
                    print(f"  Выход {i}: форма {out.shape}, тип {out.dtype}")
                self._logged_shape = True

            # Постобработка
            detections = []
            output = outputs[0]

            # Пробуем разные форматы
            dets = output

            # Вариант 1: (1, 6, 8400) - YOLOv8 классический
            if len(dets.shape) == 3 and dets.shape[1] == 6:
                print(f"🔍 Формат 1: (1, 6, {dets.shape[2]})")
                for i in range(dets.shape[2]):
                    conf = dets[0, 4, i]
                    if conf > self.confidence:
                        x1 = int(dets[0, 0, i] * w / self.image_size)
                        y1 = int(dets[0, 1, i] * h / self.image_size)
                        x2 = int(dets[0, 2, i] * w / self.image_size)
                        y2 = int(dets[0, 3, i] * h / self.image_size)
                        class_id = int(dets[0, 5, i])
                        detections.append(Detection(
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            confidence=float(conf),
                            class_id=class_id
                        ))

            # Вариант 2: (1, 84, 8400) - YOLOv8 с 80 классами
            elif len(dets.shape) == 3 and dets.shape[1] == 84:
                print(f"🔍 Формат 2: (1, 84, {dets.shape[2]})")
                for i in range(dets.shape[2]):
                    conf = np.max(dets[0, 4:, i])
                    if conf > self.confidence:
                        class_id = np.argmax(dets[0, 4:, i])
                        x1 = int(dets[0, 0, i] * w / self.image_size)
                        y1 = int(dets[0, 1, i] * h / self.image_size)
                        x2 = int(dets[0, 2, i] * w / self.image_size)
                        y2 = int(dets[0, 3, i] * h / self.image_size)
                        detections.append(Detection(
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            confidence=float(conf),
                            class_id=int(class_id)
                        ))

            # Вариант 3: (8400, 6) - плоский массив
            elif len(dets.shape) == 2 and dets.shape[1] == 6:
                print(f"🔍 Формат 3: ({dets.shape[0]}, 6)")
                for det in dets:
                    if det[4] > self.confidence:
                        x1 = int(det[0] * w / self.image_size)
                        y1 = int(det[1] * h / self.image_size)
                        x2 = int(det[2] * w / self.image_size)
                        y2 = int(det[3] * h / self.image_size)
                        detections.append(Detection(
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            confidence=float(det[4]),
                            class_id=int(det[5])
                        ))
            else:
                # Если формат неизвестен, показываем структуру
                if not hasattr(self, '_logged_unknown'):
                    print(f"❓ Неизвестный формат: {dets.shape}")
                    print(f"   Первые 5 элементов: {dets.flatten()[:10]}")
                    self._logged_unknown = True

            # Фильтруем только людей (class_id 0 для COCO)
            # Если нужно только люди
            # detections = self.filter_by_class(detections, [0])

            # Отладочный вывод (раз в 10 секунд)
            if not hasattr(self, '_last_debug_time'):
                self._last_debug_time = 0
            current_time = time.time()
            if current_time - self._last_debug_time > 5.0:
                self._last_debug_time = current_time
                if detections:
                    print(f"✅ Найдено {len(detections)} объектов!")
                    for d in detections[:3]:  # Показываем первые 3
                        print(
                            f"   Бокс: ({d.x1},{d.y1}) -> ({d.x2},{d.y2}), уверенность: {d.confidence:.2f}, класс: {d.class_id}")
                else:
                    print(f"❌ Объекты не найдены (порог: {self.confidence})")
                    # Проверяем максимальную уверенность
                    if hasattr(self, '_last_output'):
                        max_conf = np.max(self._last_output[0][0, 4, :])
                        print(f"   Максимальная уверенность: {max_conf:.3f}")

            # Запоминаем последний вывод для отладки
            self._last_output = outputs

            # Подсчет FPS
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

    def filter_by_class(self, detections: List[Detection], class_ids: List[int]) -> List[Detection]:
        return [d for d in detections if d.class_id in class_ids]