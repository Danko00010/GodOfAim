# main.py
from src.wpreal.config import *  # Импортируем все переменные
from src.wpreal.core.camera import CameraCapture
from src.wpreal.core.detector import YOLODetector
from src.wpreal.core.mouse import ArduinoMouse
from src.wpreal.aimbot.trajectory import TrajectoryGenerator
from src.wpreal.aimbot.aimbot import Aimbot
from src.wpreal.gui.overlay import GUIOverlay
from src.wpreal.utils.arduino_initialization import connect_to_arduino
from src.wpreal.config import *
from src.wpreal.core.camera import CameraCapture
from src.wpreal.core.detector import YOLODetector  # Загружаем обновленный класс
from src.wpreal.core.mouse import ArduinoMouse
from src.wpreal.aimbot.trajectory import TrajectoryGenerator
from src.wpreal.aimbot.aimbot import Aimbot
from src.wpreal.gui.overlay import GUIOverlay
from src.wpreal.utils.arduino_initialization import connect_to_arduino

import threading
import keyboard
import time
from pynput.mouse import Listener, Button


class Wpreal:
    def __init__(self):
        self._init_components()
        self._setup_hotkeys()
        self._start_threads()
        self._print_info()
        self._update_loop()

    def _init_components(self):
        self.running = True
        self.camera = CameraCapture(fps=TARGET_FPS)  # Убрали CONFIG[]
        self.camera.start()
        self.detector = YOLODetector(
            'models/wf.onnx',  # Путь к вашей ONNX модели
            CONF,
            IMGSZ  # Убедитесь, что IMGSZ совпадает с размером, на котором обучена модель
        )
        self.detector = YOLODetector(
             'models/wf.onnx',  # Путь к вашей ONNX модели
            CONF,
            IMGSZ  # Убедитесь, что IMGSZ совпадает с размером, на котором обучена модель
        )

        ser = connect_to_arduino(ARDUINO_BAUD_RATE)  # Убрали CONFIG[]
        if ser:
            self.mouse = ArduinoMouse(ser)
            print("Arduino готов к работе!")
        else:
            print("Arduino НЕ ПОДКЛЮЧЕН! Выход")
            exit(1)

        self.trajectory = TrajectoryGenerator(
            TRAJECTORY_MODEL_PATH,  # Убрали CONFIG[]
            SCREEN_WIDTH,           # Убрали CONFIG[]
            SCREEN_HEIGHT           # Убрали CONFIG[]
        )

        self.aimbot = Aimbot(
            self.mouse,
            self.trajectory,
            SCREEN_WIDTH,   # Убрали CONFIG[]
            SCREEN_HEIGHT,  # Убрали CONFIG[]
            FOV_RADIUS      # Убрали CONFIG[]
        )

        self.gui = GUIOverlay(
            SCREEN_WIDTH,   # Убрали CONFIG[]
            SCREEN_HEIGHT   # Убрали CONFIG[]
        )

        self.mouse_listener = None
        self._last_update_time = time.time()

    def _setup_hotkeys(self):
        keyboard.add_hotkey('f', self.aimbot.activate)
        keyboard.add_hotkey('F', self.aimbot.activate)
        keyboard.add_hotkey('k', self.quit)
        keyboard.add_hotkey('K', self.quit)

    def _start_threads(self):
        threading.Thread(target=self._detection_loop, daemon=True).start()
        self.mouse_listener = Listener(on_click=self._on_mouse_click)
        self.mouse_listener.start()

    def _detection_loop(self):
        last_detection_time = 0

        while self.running:
            current_time = time.time()
            if current_time - last_detection_time < YOLO_MIN_INTERVAL:  # Убрали CONFIG[]
                time.sleep(SPIN_SLEEP)  # Убрали CONFIG[]
                continue

            frame = self.camera.get_frame()
            if frame is None:
                time.sleep(IDLE_SLEEP)  # Убрали CONFIG[]
                continue

            try:
                detections = self.detector.detect(frame)
                self.gui.update(detections)

                if self.aimbot.enabled and self.aimbot.active and detections:
                    target = self.aimbot.find_best_target(detections)
                    if target:
                        self.aimbot.aim_at(target)

                last_detection_time = current_time

            except Exception as e:
                print(f"Ошибка в detection_loop: {e}")
                time.sleep(IDLE_SLEEP)  # Убрали CONFIG[]

    def _on_mouse_click(self, x, y, button, pressed):
        if pressed and (button == Button.x1 or button == Button.x2):
            self.aimbot.activate()

    def _update_loop(self):
        if not self.running:
            return

        now = time.time()
        if now - self._last_update_time >= 1.0:
            self._last_update_time = now

            capture_fps = self.camera.get_fps()
            yolo_fps = self.detector.get_fps()
            gui_fps = self.gui.get_fps()

            print(f"\033[F\033[F\033[F", end="")
            print(f"\033[KЗахват: {capture_fps} FPS")
            print(f"\033[KYOLO: {yolo_fps} FPS")
            print(f"\033[KGUI: {gui_fps} FPS")

        if self.running:
            self.gui.root.after(UPDATE_INTERVAL_MS, self._update_loop)  # Убрали CONFIG[]

    def _print_info(self):
        print("=" * 50)
        print("Wpreal запущен!")
        print(f"Модель: {MODEL_PATH}")  # Убрали CONFIG[]
        print(f"Порог: {CONF}")         # Убрали CONFIG[]
        print(f"Размер: {IMGSZ}")       # Убрали CONFIG[]
        print(f"FOV: {FOV_RADIUS}px")   # Убрали CONFIG[]
        print("=" * 50)
        print(" F или боковая кнопка мыши для наведения")
        print(" K для выхода")
        print()
        print("Захват: 0 FPS")
        print("YOLO: 0 FPS")
        print("GUI: 0 FPS")

    def quit(self, event=None):
        print("\nЗавершение работы...")
        self.running = False
        self.camera.stop()
        self.gui.stop()

        if hasattr(self.mouse, 'ser') and self.mouse.ser:
            try:
                self.mouse.ser.close()
                print("Соединение с Arduino закрыто")
            except:
                pass

        if self.mouse_listener:
            self.mouse_listener.stop()

        self.gui.root.quit()
        self.gui.root.destroy()

    def run(self):
        try:
            self.gui.start()
        except KeyboardInterrupt:
            self.quit()
        finally:
            self.running = False
            print("\nWpreal остановлен")


if __name__ == "__main__":
    app = Wpreal()
    app.run()