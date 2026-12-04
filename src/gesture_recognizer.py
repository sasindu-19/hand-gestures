from dataclasses import dataclass
import math
from typing import Literal

HandSide = Literal["Left", "Right"]

# MediaPipe 21 hand landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


@dataclass
class HandInfo:
    side: HandSide
    landmarks: list[tuple[float, float, float]]
    fingers_up: tuple[bool, bool, bool, bool, bool]  # thumb, index, middle, ring, pinky
    palm_size: float
    index_pinch_ratio: float
    middle_pinch_ratio: float
    gesture: str

    @property
    def index_tip(self) -> tuple[float, float]:
        return self.landmarks[INDEX_TIP][0], self.landmarks[INDEX_TIP][1]

    @property
    def pointer_tip(self) -> tuple[float, float]:
        """Return middle fingertip when pointing with middle finger, else index fingertip."""
        if self.fingers_up[2] and not self.fingers_up[1]:
            return self.landmarks[MIDDLE_TIP][0], self.landmarks[MIDDLE_TIP][1]
        return self.index_tip

    @property
    def thumb_tip(self) -> tuple[float, float]:
        return self.landmarks[THUMB_TIP][0], self.landmarks[THUMB_TIP][1]

    @property
    def palm_center(self) -> tuple[float, float]:
        wx, wy, _ = self.landmarks[WRIST]
        mx, my, _ = self.landmarks[MIDDLE_MCP]
        return (wx + mx) * 0.5, (wy + my) * 0.5


def _dist2d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _count_fingers_up(
    lm: list[tuple[float, float, float]],
    side: HandSide,
) -> tuple[bool, bool, bool, bool, bool]:
    """Determine which fingers are extended using landmark geometry."""
    # Thumb: compare tip-to-pinky_mcp vs ip-to-pinky_mcp for orientation-independent detection
    thumb_tip_dist = _dist2d(lm[THUMB_TIP], lm[PINKY_MCP])
    thumb_ip_dist = _dist2d(lm[THUMB_IP], lm[PINKY_MCP])
    thumb_up = thumb_tip_dist > thumb_ip_dist * 1.12

    # Other 4 fingers: tip higher (smaller y) than PIP joint, and farther from wrist
    index_up = lm[INDEX_TIP][1] < lm[INDEX_PIP][1] and _dist2d(lm[INDEX_TIP], lm[WRIST]) > _dist2d(lm[INDEX_PIP], lm[WRIST])
    middle_up = lm[MIDDLE_TIP][1] < lm[MIDDLE_PIP][1] and _dist2d(lm[MIDDLE_TIP], lm[WRIST]) > _dist2d(lm[MIDDLE_PIP], lm[WRIST])
    ring_up = lm[RING_TIP][1] < lm[RING_PIP][1] and _dist2d(lm[RING_TIP], lm[WRIST]) > _dist2d(lm[RING_PIP], lm[WRIST])
    pinky_up = lm[PINKY_TIP][1] < lm[PINKY_PIP][1] and _dist2d(lm[PINKY_TIP], lm[WRIST]) > _dist2d(lm[PINKY_PIP], lm[WRIST])

    return (thumb_up, index_up, middle_up, ring_up, pinky_up)


def classify_hand(
    lm: list[tuple[float, float, float]],
    side: HandSide,
    pinch_ratio_threshold: float = 0.32,
    was_pinching: bool = False,
) -> HandInfo:
    """Analyze 21 hand landmarks into finger states, pinch ratios, and named gesture."""
    palm_size = max(_dist2d(lm[WRIST], lm[MIDDLE_MCP]), 1e-4)
    index_pinch_ratio = _dist2d(lm[THUMB_TIP], lm[INDEX_TIP]) / palm_size
    middle_pinch_ratio = _dist2d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / palm_size
    fingers = _count_fingers_up(lm, side)
    thumb, index, middle, ring, pinky = fingers

    # Hysteresis prevents drag/draw flicker once pinched
    effective_pinch_thresh = (
        pinch_ratio_threshold + 0.09 if was_pinching else pinch_ratio_threshold
    )
    # Index tip must be above knuckle (not curled into palm) to start a pinch click
    index_not_tucked = lm[INDEX_TIP][1] < lm[INDEX_MCP][1]
    pinch_valid = index_pinch_ratio < effective_pinch_thresh and (was_pinching or index_not_tucked)

    # Strict middle-finger pinch: thumb & middle must touch while index stays open and away
    right_pinch_valid = (
        not was_pinching
        and middle_pinch_ratio < 0.24
        and index_pinch_ratio > 0.45
        and index
        and lm[MIDDLE_TIP][1] < lm[MIDDLE_MCP][1]
    )

    if right_pinch_valid:
        gesture = "RIGHT_PINCH"
    elif pinch_valid:
        gesture = "PINCH"
    elif not any(fingers):
        gesture = "FIST"
    elif index and middle and ring and pinky:
        gesture = "OPEN_PALM"
    elif thumb and index and not middle and not ring and not pinky:
        gesture = "L_SHAPE"
    elif index and not middle and not ring and not pinky:
        gesture = "POINT"
    elif middle and not index and not ring and not pinky:
        gesture = "POINT"
    elif index and middle and not ring and not pinky:
        gesture = "PEACE"
    elif index and middle and ring and not pinky:
        gesture = "THREE"
    elif thumb and pinky and not index and not middle and not ring:
        gesture = "SHAKA"
    else:
        gesture = "NEUTRAL"

    return HandInfo(
        side=side,
        landmarks=lm,
        fingers_up=fingers,
        palm_size=palm_size,
        index_pinch_ratio=index_pinch_ratio,
        middle_pinch_ratio=middle_pinch_ratio,
        gesture=gesture,
    )
