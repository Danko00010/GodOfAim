# src/wpreal/core/mouse.py

from abc import ABC, abstractmethod
import serial
import ctypes
import time
from typing import Optional


class MouseController(ABC):

    @abstractmethod
    def move(self, dx: int, dy: int):
        pass

    @abstractmethod
    def click(self, button: str = "left"):
        pass


class ArduinoMouse(MouseController):

    def __init__(self, ser: serial.Serial = None):
        self.ser = ser
        if self.ser:
            print(f" Arduino готов к работе!")

    def move(self, dx: int, dy: int):
        if self.ser is None:
            return

        dx = max(-127, min(127, dx))
        dy = max(-127, min(127, dy))

        try:
            self.ser.write(f"{dx},{dy}\n".encode())
        except Exception as e:
            print(f"Ошибка отправки: {e}")

    def click(self, button: str = "left"):
        if self.ser is None:
            return
        try:
            self.ser.write(b"CLICK\n")
        except Exception:
            pass