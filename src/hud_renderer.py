import math
from typing import Any

import cv2
import numpy as np

from src.gesture_recognizer import HandInfo

# MediaPipe 21-point hand skeleton edges
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

COLOR_CYAN = (255, 225, 40)
COLOR_ORANGE = (40, 180, 255)
COLOR_GREEN = (90, 240, 110)
COLOR_RED = (80, 80, 255)
COLOR_MAGENTA = (240, 110, 255)
COLOR_WHITE = (240, 245, 250)
COLOR_DARK = (20, 24, 30)


class HUDRenderer:
    """Draws a Jarvis-style sci-fi overlay on the webcam frame."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config

    def render(
        self,
        frame: np.ndarray,
        hands: list[HandInfo],
        fps: float,
        sleeping: bool,
        action_banner: str,
        hold_progress: tuple[tuple[float, float], float, str] | None = None,
        volume: float | None = None,
        two_hand_mode: str | None = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]

        # Subtle dark tint in sleep mode
        if sleeping:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (15, 15, 25), -1)
            frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

        # Draw active cursor bounding box
        box = self.cfg["tracking"]["active_box"]
        bx1, by1 = int(box["x_min"] * w), int(box["y_min"] * h)
        bx2, by2 = int(box["x_max"] * w), int(box["y_max"] * h)
        box_color = COLOR_RED if sleeping else (120, 180, 180)
        self._draw_corner_box(frame, bx1, by1, bx2, by2, box_color)

        # Draw hands
        left_hand: HandInfo | None = None
        right_hand: HandInfo | None = None
        for hand in hands:
            if hand.side == "Left":
                left_hand = hand
            else:
                right_hand = hand
            color = COLOR_CYAN if hand.side == "Right" else COLOR_ORANGE
            if sleeping:
                color = (130, 130, 140)
            self._draw_hand(frame, hand, color, w, h)

        # Two-hand energy bridge when both hands interact
        if two_hand_mode and left_hand and right_hand and not sleeping:
            lx, ly = int(left_hand.palm_center[0] * w), int(left_hand.palm_center[1] * h)
            rx, ry = int(right_hand.palm_center[0] * w), int(right_hand.palm_center[1] * h)
            cv2.line(frame, (lx, ly), (rx, ry), COLOR_MAGENTA, 3, cv2.LINE_AA)
            mx, my = (lx + rx) // 2, (ly + ry) // 2
            cv2.circle(frame, (mx, my), 18, COLOR_MAGENTA, 2, cv2.LINE_AA)
            cv2.putText(
                frame,
                two_hand_mode,
                (mx - 65, my - 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                COLOR_MAGENTA,
                2,
                cv2.LINE_AA,
            )

        # Hold progress ring (e.g. YouTube, Paint, Sleep toggle)
        if hold_progress is not None:
            (nx, ny), progress, label = hold_progress
            cx, cy = int(nx * w), int(ny * h)
            radius = 34
            cv2.circle(frame, (cx, cy), radius, (60, 60, 70), 4, cv2.LINE_AA)
            end_angle = int(360 * max(0.0, min(1.0, progress)))
            cv2.ellipse(
                frame,
                (cx, cy),
                (radius, radius),
                -90,
                0,
                end_angle,
                COLOR_GREEN,
                5,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (cx - 48, cy - radius - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLOR_GREEN,
                2,
                cv2.LINE_AA,
            )

        # Volume bar on left edge when adjusting volume
        if volume is not None and not sleeping:
            bar_x, bar_top, bar_bot = 26, 90, h - 90
            cv2.rectangle(frame, (bar_x, bar_top), (bar_x + 18, bar_bot), (40, 45, 55), -1)
            fill_y = int(bar_bot - volume * (bar_bot - bar_top))
            cv2.rectangle(frame, (bar_x, fill_y), (bar_x + 18, bar_bot), COLOR_ORANGE, -1)
            cv2.rectangle(frame, (bar_x, bar_top), (bar_x + 18, bar_bot), COLOR_WHITE, 1)
            cv2.putText(
                frame,
                f"VOL {int(volume * 100)}%",
                (bar_x - 8, bar_top - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                COLOR_ORANGE,
                2,
                cv2.LINE_AA,
            )

        # Top status bar
        bar_overlay = frame.copy()
        cv2.rectangle(bar_overlay, (0, 0), (w, 54), COLOR_DARK, -1)
        frame = cv2.addWeighted(bar_overlay, 0.72, frame, 0.28, 0)

        status_text = "SLEEPING (Hold FIST 1s to Wake)" if sleeping else "JARVIS ACTIVE"
        status_color = COLOR_RED if sleeping else COLOR_GREEN
        cv2.circle(frame, (22, 27), 8, status_color, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            status_text,
            (40, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2,
            cv2.LINE_AA,
        )

        if action_banner:
            cv2.putText(
                frame,
                action_banner,
                (w // 2 - 140, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                COLOR_CYAN,
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            f"FPS {int(fps)}",
            (w - 110, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )

        # Bottom quick legend
        legend_overlay = frame.copy()
        cv2.rectangle(legend_overlay, (0, h - 36), (w, h), COLOR_DARK, -1)
        frame = cv2.addWeighted(legend_overlay, 0.72, frame, 0.28, 0)
        legend = (
            "R: Point=Move | Pinch=Click/Draw | R-Pinch=RightClick | Peace=Scroll  ||  "
            "L: Palm=Play/Pause | Peace=YouTube | 3=Paint | L-Shape=Vol | Both Pinch=Resize | Both L=Zoom"
        )
        cv2.putText(
            frame,
            legend,
            (14, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )
        return frame

    def _draw_hand(
        self,
        frame: np.ndarray,
        hand: HandInfo,
        color: tuple[int, int, int],
        w: int,
        h: int,
    ) -> None:
        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts):
            r = 6 if idx in (4, 8, 12, 16, 20) else 3
            cv2.circle(frame, (px, py), r, COLOR_WHITE, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), r + 1, color, 1, cv2.LINE_AA)

        wx, wy = pts[0]
        label = f"{hand.side[0]}: {hand.gesture}"
        cv2.putText(
            frame,
            label,
            (max(10, wx - 40), min(h - 45, wy + 28)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_corner_box(
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: tuple[int, int, int],
        corner: int = 24,
    ) -> None:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        for (cx, cy, dx, dy) in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            cv2.line(frame, (cx, cy), (cx + dx * corner, cy), color, 3, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + dy * corner), color, 3, cv2.LINE_AA)

