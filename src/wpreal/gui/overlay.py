# src/wpreal/gui/overlay.py
import time
import tkinter as tk
from typing import List
from ..core.detector import Detection
from ..config import LABEL_TEXT, LABEL_FONT, BOX_OUTLINE, BOX_WIDTH


class GUIOverlay:

    def __init__(self, screen_width: int, screen_height: int):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.root = None
        self.canvas = None
        self.running = True
        self._gui_count = 0
        self._gui_time = time.time()
        self._gui_fps = 0

        self._init_gui()

    def _init_gui(self):

        self.root = tk.Tk()
        self.root.title("PUBG Overlay")

        self.root.attributes('-topmost', True)
        self.root.attributes('-fullscreen', True)
        self.root.attributes('-transparentcolor', 'black')
        self.root.configure(bg='black')
        self.root.overrideredirect(True)

        self.canvas = tk.Canvas(
            self.root,
            width=self.screen_width,
            height=self.screen_height,
            bg='black',
            highlightthickness=0
        )
        self.canvas.pack()

    def update(self, detections: List[Detection]):

        if not self.running:
            return

        self._gui_count += 1
        now = time.time()
        if now - self._gui_time >= 1.0:
            self._gui_fps = self._gui_count
            self._gui_count = 0
            self._gui_time = now

        self.canvas.delete("all")

        for det in detections:
            self.canvas.create_rectangle(
                det.x1, det.y1, det.x2, det.y2,
                outline=BOX_OUTLINE,
                width=BOX_WIDTH
            )
            self.canvas.create_text(
                det.x1, det.y1 - 10,
                text=LABEL_TEXT,
                fill=BOX_OUTLINE,
                anchor='sw',
                font=LABEL_FONT
            )

        self.root.update()

    def get_fps(self) -> int:
        return self._gui_fps

    def start(self):

        self.root.mainloop()

    def stop(self):

        self.running = False
        if self.root:
            self.root.quit()
            self.root.destroy()