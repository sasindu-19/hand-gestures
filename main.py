import math
import time
from typing import Any

import cv2

from src.config import load_config
from src.gesture_recognizer import HandInfo
from src.hand_tracker import HandTracker
from src.hud_renderer import HUDRenderer
from src.pc_controller import PCController


class HoldTimer:
    """Tracks how long a named gesture is held continuously, with cooldown."""

    def __init__(self) -> None:
        self.active_key: str | None = None
        self.started_at: float = 0.0
        self.cooldown_until: float = 0.0

    def update(self, key: str | None, duration: float, cooldown: float = 1.5) -> tuple[bool, float]:
        now = time.monotonic()
        if now < self.cooldown_until or key is None:
            self.active_key = None
            return False, 0.0

        if key != self.active_key:
            self.active_key = key
            self.started_at = now
            return False, 0.0

        elapsed = now - self.started_at
        progress = min(1.0, elapsed / max(duration, 1e-4))
        if elapsed >= duration:
            self.active_key = None
            self.cooldown_until = now + cooldown
            return True, 1.0
        return False, progress


def _pick_hands(hands: list[HandInfo]) -> tuple[HandInfo | None, HandInfo | None]:
    left = next((h for h in hands if h.side == "Left"), None)
    right = next((h for h in hands if h.side == "Right"), None)
    return left, right


def _hand_span(left: HandInfo, right: HandInfo) -> tuple[float, float, float]:
    lx, ly = left.palm_center
    rx, ry = right.palm_center
    dx = abs(rx - lx)
    dy = abs(ry - ly)
    return math.hypot(dx, dy), dx, dy


def run() -> None:
    cfg = load_config("config.json")
    cam_cfg = cfg["camera"]
    hud_cfg = cfg["hud"]
    gest_cfg = cfg["gestures"]

    cap = cv2.VideoCapture(cam_cfg["index"], cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    cap.set(cv2.CAP_PROP_FPS, cam_cfg.get("fps", 30))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {cam_cfg['index']}. "
            "Check camera permissions or change camera.index in config.json."
        )

    tracker = HandTracker(cfg)
    pc = PCController(cfg)
    hud = HUDRenderer(cfg)

    win_name = hud_cfg["window_name"]
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, hud_cfg["preview_width"], hud_cfg["preview_height"])
    topmost_applied = False

    sleeping = False
    banner = "READY"
    banner_until = time.monotonic() + 2.5

    sleep_timer = HoldTimer()
    action_timer = HoldTimer()
    right_action_timer = HoldTimer()
    prev_two_hand_dist: float | None = None
    prev_two_hand_dx: float | None = None
    prev_two_hand_dy: float | None = None
    show_vol_until = 0.0

    drag_started_at: float | None = None
    fist_frames = 0
    peace_frames = 0
    click_lock_sec = float(gest_cfg.get("click_lock_seconds", 0.18))

    prev_frame_t = time.monotonic()
    fps = 0.0

    def set_banner(text: str, duration: float = 1.6) -> None:
        nonlocal banner, banner_until
        banner = text
        banner_until = time.monotonic() + duration

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if cam_cfg["flip_horizontal"]:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = max(now - prev_frame_t, 1e-4)
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev_frame_t = now

            hands = tracker.process(frame)
            left, right = _pick_hands(hands)

            hold_progress: tuple[tuple[float, float], float, str] | None = None
            two_hand_mode: str | None = None

            # 1. Sleep / Wake toggle: Hold FIST on Left hand (Right FIST is used for Click/Draw)
            if left is not None and left.gesture == "FIST":
                triggered, prog = sleep_timer.update("L_FIST", gest_cfg["sleep_toggle_seconds"], cooldown=1.5)
                label = "WAKING..." if sleeping else "SLEEPING..."
                hold_progress = (left.palm_center, prog, label)
                if triggered:
                    sleeping = not sleeping
                    pc.release_all()
                    set_banner("SLEEP MODE ON" if sleeping else "JARVIS ACTIVE", 2.0)
            else:
                sleep_timer.update(None, gest_cfg["sleep_toggle_seconds"])

            if sleeping:
                pc.release_all()
                prev_two_hand_dist = None
                prev_two_hand_dx = None
                prev_two_hand_dy = None
                drag_started_at = None
                fist_frames = 0
                peace_frames = 0
                right_action_timer.update(None, 0.35)
            else:
                # 2. Two-hand interactions (priority over single-hand drag)
                if left and right and left.gesture == "PINCH" and right.gesture == "PINCH":
                    pc.release_all()
                    drag_started_at = None
                    fist_frames = 0
                    peace_frames = 0
                    right_action_timer.update(None, 0.35)
                    two_hand_mode = "2H WINDOW RESIZE"
                    dist, dx, dy = _hand_span(left, right)
                    if prev_two_hand_dx is not None and prev_two_hand_dy is not None:
                        ddx = dx - prev_two_hand_dx
                        ddy = dy - prev_two_hand_dy
                        if pc.resize_active_window(ddx, ddy, win_name):
                            set_banner("RESIZING WINDOW", 0.5)
                    prev_two_hand_dist = dist
                    prev_two_hand_dx = dx
                    prev_two_hand_dy = dy

                elif left and right and left.gesture == "L_SHAPE" and right.gesture == "L_SHAPE":
                    pc.release_all()
                    drag_started_at = None
                    fist_frames = 0
                    peace_frames = 0
                    right_action_timer.update(None, 0.35)
                    two_hand_mode = "2H ZOOM"
                    dist, dx, dy = _hand_span(left, right)
                    if prev_two_hand_dist is not None:
                        if pc.zoom_step(dist - prev_two_hand_dist):
                            set_banner("ZOOMING", 0.5)
                    prev_two_hand_dist = dist
                    prev_two_hand_dx = dx
                    prev_two_hand_dy = dy

                else:
                    prev_two_hand_dist = None
                    prev_two_hand_dx = None
                    prev_two_hand_dy = None

                    # 3. Right hand: OpenPalm=Move, Fist=Click/Draw, Peace=Scroll, Three=RightClick
                    if right is not None:
                        cx, cy = right.palm_center
                        if right.gesture != "FIST":
                            drag_started_at = None
                            fist_frames = 0
                        if right.gesture != "PEACE":
                            peace_frames = 0
                        if right.gesture != "THREE":
                            right_action_timer.update(None, 0.35)

                        if right.gesture == "OPEN_PALM":
                            pc.set_left_button(False)
                            pc.reset_scroll()
                            pc.move_cursor(cx, cy)
                        elif right.gesture == "FIST":
                            pc.reset_scroll()
                            fist_frames += 1
                            if fist_frames >= 2:
                                if drag_started_at is None:
                                    drag_started_at = now
                                # Hold cursor steady briefly on fist close so click lands accurately
                                if now - drag_started_at >= click_lock_sec:
                                    pc.move_cursor(cx, cy)
                                    set_banner("DRAG / DRAW", 0.3)
                                else:
                                    set_banner("CLICK", 0.25)
                                pc.set_left_button(True)
                        elif right.gesture == "PEACE":
                            pc.set_left_button(False)
                            peace_frames += 1
                            if peace_frames >= 4:
                                pc.scroll_from_y(cy)
                                set_banner("SCROLL", 0.3)
                            else:
                                pc.reset_scroll()
                        elif right.gesture == "THREE":
                            pc.set_left_button(False)
                            pc.reset_scroll()
                            triggered, prog = right_action_timer.update("R_CLICK", 0.35, cooldown=1.2)
                            hold_progress = (right.palm_center, prog, "RIGHT CLICK")
                            if triggered and pc.right_click(cooldown=0.8):
                                set_banner("RIGHT CLICK", 0.9)
                        else:
                            pc.set_left_button(False)
                            pc.reset_scroll()
                    else:
                        pc.set_left_button(False)
                        pc.reset_scroll()
                        pc.reset_cursor_filter()
                        drag_started_at = None
                        fist_frames = 0
                        peace_frames = 0
                        right_action_timer.update(None, 0.35)

                    # 4. Left hand: YouTube, Paint, Media & Volume
                    if left is not None:
                        if left.gesture == "L_SHAPE":
                            # Map thumb-to-index distance ratio to 0..100% volume
                            vol_level = (left.index_pinch_ratio - 0.35) / 1.15
                            vol = pc.set_volume(vol_level)
                            show_vol_until = now + 1.2
                            if vol is not None:
                                set_banner(f"VOLUME {int(vol * 100)}%", 0.4)
                            action_timer.update(None, gest_cfg["hold_action_seconds"])

                        elif left.gesture == "OPEN_PALM":
                            triggered, prog = action_timer.update("PLAY_PAUSE", 0.55, cooldown=1.4)
                            hold_progress = (left.palm_center, prog, "PLAY / PAUSE")
                            if triggered and pc.toggle_play_pause():
                                set_banner("MEDIA PLAY / PAUSE", 1.4)

                        elif left.gesture == "PEACE":
                            triggered, prog = action_timer.update("YOUTUBE", gest_cfg["hold_action_seconds"], cooldown=3.0)
                            hold_progress = (left.palm_center, prog, "OPEN YOUTUBE")
                            if triggered:
                                pc.open_youtube()
                                set_banner("OPENING YOUTUBE", 2.0)

                        elif left.gesture == "THREE":
                            triggered, prog = action_timer.update("PAINT", gest_cfg["hold_action_seconds"], cooldown=3.0)
                            hold_progress = (left.palm_center, prog, "OPEN PAINT")
                            if triggered:
                                pc.open_paint()
                                set_banner("OPENING MS PAINT", 2.0)

                        elif left.gesture == "SHAKA":
                            triggered, prog = action_timer.update("NEXT", gest_cfg["hold_action_seconds"], cooldown=1.5)
                            hold_progress = (left.palm_center, prog, "NEXT TRACK")
                            if triggered and pc.next_track():
                                set_banner("NEXT TRACK", 1.4)

                        else:
                            action_timer.update(None, gest_cfg["hold_action_seconds"])
                    else:
                        action_timer.update(None, gest_cfg["hold_action_seconds"])

            active_banner = banner if now <= banner_until else ""
            vol_display = pc.current_volume if now <= show_vol_until else None

            rendered = hud.render(
                frame=frame,
                hands=hands,
                fps=fps,
                sleeping=sleeping,
                action_banner=active_banner,
                hold_progress=hold_progress,
                volume=vol_display,
                two_hand_mode=two_hand_mode,
            )

            cv2.imshow(win_name, rendered)
            if not topmost_applied and hud_cfg.get("always_on_top", True):
                pc.set_window_topmost(win_name, True)
                topmost_applied = True

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key == ord("h"):
                tracker.swap_handedness = not tracker.swap_handedness
                set_banner(f"SWAP HANDS: {tracker.swap_handedness}", 1.5)
            elif key == ord("m"):
                cam_cfg["flip_horizontal"] = not cam_cfg["flip_horizontal"]
                tracker.flip_horizontal = cam_cfg["flip_horizontal"]
                set_banner(f"MIRROR: {cam_cfg['flip_horizontal']}", 1.5)
            elif key == ord("s"):
                sleeping = not sleeping
                pc.release_all()
                set_banner("SLEEP MODE ON" if sleeping else "JARVIS ACTIVE", 1.5)

    finally:
        pc.release_all()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
