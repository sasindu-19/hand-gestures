import unittest

from src.gesture_recognizer import (
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    classify_hand,
)


def _base_open_palm() -> list[tuple[float, float, float]]:
    lm = [(0.5, 0.5, 0.0)] * 21
    lm[WRIST] = (0.5, 0.85, 0.0)
    lm[THUMB_CMC] = (0.44, 0.78, 0.0)
    lm[THUMB_MCP] = (0.40, 0.70, 0.0)
    lm[THUMB_IP] = (0.37, 0.62, 0.0)
    lm[THUMB_TIP] = (0.31, 0.55, 0.0)

    lm[INDEX_MCP] = (0.46, 0.65, 0.0)
    lm[INDEX_PIP] = (0.45, 0.52, 0.0)
    lm[INDEX_DIP] = (0.44, 0.43, 0.0)
    lm[INDEX_TIP] = (0.43, 0.35, 0.0)

    lm[MIDDLE_MCP] = (0.51, 0.63, 0.0)
    lm[MIDDLE_PIP] = (0.51, 0.49, 0.0)
    lm[MIDDLE_DIP] = (0.51, 0.40, 0.0)
    lm[MIDDLE_TIP] = (0.51, 0.32, 0.0)

    lm[RING_MCP] = (0.56, 0.65, 0.0)
    lm[RING_PIP] = (0.57, 0.52, 0.0)
    lm[RING_DIP] = (0.58, 0.43, 0.0)
    lm[RING_TIP] = (0.59, 0.36, 0.0)

    lm[PINKY_MCP] = (0.61, 0.68, 0.0)
    lm[PINKY_PIP] = (0.63, 0.58, 0.0)
    lm[PINKY_DIP] = (0.64, 0.51, 0.0)
    lm[PINKY_TIP] = (0.65, 0.44, 0.0)
    return lm


def _fold_finger(lm: list[tuple[float, float, float]], mcp: int, pip: int, dip: int, tip: int) -> None:
    mx, my, _ = lm[mcp]
    lm[pip] = (mx, my - 0.03, 0.0)
    lm[dip] = (mx, my + 0.02, 0.0)
    lm[tip] = (mx, my + 0.06, 0.0)


def _fold_thumb(lm: list[tuple[float, float, float]]) -> None:
    lm[THUMB_IP] = (0.53, 0.70, 0.0)
    lm[THUMB_TIP] = (0.56, 0.71, 0.0)


class TestGestureRecognizer(unittest.TestCase):
    def test_open_palm(self):
        hand = classify_hand(_base_open_palm(), "Left")
        self.assertEqual(hand.gesture, "OPEN_PALM")

    def test_four_fingers_open_palm(self):
        lm = _base_open_palm()
        _fold_thumb(lm)
        hand = classify_hand(lm, "Right")
        self.assertEqual(hand.gesture, "OPEN_PALM")

    def test_fist(self):
        lm = _base_open_palm()
        _fold_thumb(lm)
        _fold_finger(lm, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
        _fold_finger(lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
        _fold_finger(lm, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
        _fold_finger(lm, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)
        hand = classify_hand(lm, "Right")
        self.assertEqual(hand.gesture, "FIST")

    def test_point(self):
        lm = _base_open_palm()
        _fold_thumb(lm)
        _fold_finger(lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
        _fold_finger(lm, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
        _fold_finger(lm, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)
        hand = classify_hand(lm, "Right")
        self.assertEqual(hand.gesture, "POINT")
        self.assertEqual(hand.pointer_tip, hand.index_tip)

    def test_point_middle_finger_no_false_pinch(self):
        lm = _base_open_palm()
        _fold_finger(lm, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
        # Curled index tip resting very close to thumb tip must NOT falsely click
        lm[THUMB_TIP] = (lm[INDEX_TIP][0] - 0.01, lm[INDEX_TIP][1] - 0.01, 0.0)
        _fold_finger(lm, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
        _fold_finger(lm, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)
        hand = classify_hand(lm, "Right")
        self.assertEqual(hand.gesture, "POINT")
        self.assertEqual(hand.pointer_tip, (lm[MIDDLE_TIP][0], lm[MIDDLE_TIP][1]))

    def test_pinch(self):
        lm = _base_open_palm()
        lm[THUMB_TIP] = (0.44, 0.37, 0.0)
        hand = classify_hand(lm, "Right")
        self.assertEqual(hand.gesture, "PINCH")

    def test_peace(self):
        lm = _base_open_palm()
        _fold_thumb(lm)
        _fold_finger(lm, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
        _fold_finger(lm, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)
        hand = classify_hand(lm, "Left")
        self.assertEqual(hand.gesture, "PEACE")

    def test_three(self):
        lm = _base_open_palm()
        _fold_thumb(lm)
        _fold_finger(lm, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)
        hand = classify_hand(lm, "Left")
        self.assertEqual(hand.gesture, "THREE")

    def test_l_shape(self):
        lm = _base_open_palm()
        _fold_finger(lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
        _fold_finger(lm, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
        _fold_finger(lm, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)
        hand = classify_hand(lm, "Left")
        self.assertEqual(hand.gesture, "L_SHAPE")

    def test_right_pinch(self):
        lm = _base_open_palm()
        lm[THUMB_TIP] = (0.53, 0.33, 0.0)
        hand = classify_hand(lm, "Right")
        self.assertEqual(hand.gesture, "RIGHT_PINCH")

    def test_pinch_hysteresis(self):
        lm = _base_open_palm()
        # Ratio ~0.36: outside initial 0.32 threshold, but kept inside 0.41 hysteresis
        lm[THUMB_TIP] = (0.43, 0.43, 0.0)
        self.assertNotEqual(classify_hand(lm, "Right", was_pinching=False).gesture, "PINCH")
        self.assertEqual(classify_hand(lm, "Right", was_pinching=True).gesture, "PINCH")

    def test_shaka(self):
        lm = _base_open_palm()
        _fold_finger(lm, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
        _fold_finger(lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
        _fold_finger(lm, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
        hand = classify_hand(lm, "Left")
        self.assertEqual(hand.gesture, "SHAKA")


if __name__ == "__main__":
    unittest.main()
