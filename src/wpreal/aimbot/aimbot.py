# src/wpreal/aimbot/aimbot.py

import math
import time
from typing import List, Tuple, Optional
from ..core.detector import Detection
from ..core.mouse import MouseController
from .trajectory import TrajectoryGenerator


class Aimbot:

    def __init__(self, mouse: MouseController, trajectory: TrajectoryGenerator,
                 screen_width: int, screen_height: int, fov_radius: int = 300):
        self.mouse = mouse
        self.trajectory = trajectory
        self.screen_width = screen_width
        self.screen_height = screen_height

        self.enabled = True
        self.fov_radius = fov_radius
        self.smoothness = 0.3
        self.active = False

        # Screen center
        self.screen_center = (screen_width // 2, screen_height // 2)

    def activate(self):
        self.active = True
        print("Aimbot активирован!")

    def deactivate(self):
        self.active = False

    def find_best_target(self, detections: List[Detection]) -> Optional[Detection]:

        if not detections:
            return None

        best = None
        best_dist = float('inf')

        for det in detections:
            center = det.center
            dist = math.sqrt(
                (center[0] - self.screen_center[0]) ** 2 +
                (center[1] - self.screen_center[1]) ** 2
            )

            if dist <= self.fov_radius and dist < best_dist:
                best_dist = dist
                best = det

        return best

    def aim_at(self, target: Detection) -> bool:

        if not self.enabled or not self.active:
            return False

        target_center = target.center

        trajectory = self.trajectory.generate(self.screen_center, target_center)

        print(f"Траектория: {len(trajectory)} точек")
        print(f"Цель: {target_center}")

        for i in range(1, len(trajectory)):
            prev = trajectory[i - 1]
            curr = trajectory[i]

            dx = curr[0] - prev[0]
            dy = curr[1] - prev[1]

            self.mouse.move(dx, dy)
            time.sleep(0.001)

        self.active = False
        print(f"Наведение завершено!")
        return True