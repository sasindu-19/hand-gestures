from pathlib import Path
import time
from typing import Any
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from src.gesture_recognizer import HandInfo, HandSide, classify_hand

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_model(model_path: str | Path = "models/hand_landmarker.task") -> Path:
    path = Path(model_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    """Real-time 2-hand 21-landmark detector powered by MediaPipe Tasks."""

    def __init__(self, config: dict[str, Any], model_path: str | Path = "models/hand_landmarker.task") -> None:
        self.cfg = config
        resolved_model = ensure_model(model_path)

        tracking_cfg = config["tracking"]
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=tracking_cfg["max_num_hands"],
            min_hand_detection_confidence=tracking_cfg["min_detection_confidence"],
            min_hand_presence_confidence=tracking_cfg["min_detection_confidence"],
            min_tracking_confidence=tracking_cfg["min_tracking_confidence"],
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_ns = time.monotonic_ns()
        self._last_ts_ms = -1
        self.flip_horizontal = bool(config["camera"].get("flip_horizontal", True))
        self.swap_handedness = bool(config["tracking"].get("swap_handedness", False))
        self._was_pinching: dict[HandSide, bool] = {"Left": False, "Right": False}

    def process(self, bgr_frame: np.ndarray) -> list[HandInfo]:
        # Downscale for low-latency CPU MediaPipe inference; landmarks are normalized [0..1]
        small = cv2.resize(bgr_frame, (480, 270), interpolation=cv2.INTER_LINEAR)
        rgb_frame = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        ts_ms = (time.monotonic_ns() - self._start_ns) // 1_000_000
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        hands: list[HandInfo] = []

        if not result.hand_landmarks:
            self._was_pinching = {"Left": False, "Right": False}
            return hands

        pinch_ratio = float(self.cfg["gestures"].get("pinch_ratio_threshold", 0.32))
        seen_sides: set[HandSide] = set()

        for idx, lm_list in enumerate(result.hand_landmarks):
            raw_side = "Right"
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                raw_side = result.handedness[idx][0].category_name or "Right"

            side: HandSide = "Left" if raw_side == "Left" else "Right"
            # Mirrored selfie frames invert MediaPipe Tasks anatomical Left/Right labels
            if self.flip_horizontal:
                side = "Right" if side == "Left" else "Left"
            if self.swap_handedness:
                side = "Right" if side == "Left" else "Left"

            seen_sides.add(side)
            landmarks = [(float(p.x), float(p.y), float(p.z)) for p in lm_list]
            hand_info = classify_hand(
                landmarks,
                side,
                pinch_ratio_threshold=pinch_ratio,
                was_pinching=self._was_pinching[side],
            )
            self._was_pinching[side] = hand_info.gesture == "PINCH"
            hands.append(hand_info)

        for s in ("Left", "Right"):
            if s not in seen_sides:
                self._was_pinching[s] = False

        return hands

    def close(self) -> None:
        self._landmarker.close()
