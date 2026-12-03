import math
import subprocess
import time
import webbrowser
from typing import Any

import pyautogui
import win32api
import win32con
import win32gui

try:
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
except Exception:  # pragma: no cover - optional fallback if audio device unavailable
    AudioUtilities = None
    IAudioEndpointVolume = None
    CLSCTX_ALL = None

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False


class _OneEuro1D:
    """Adaptive low-pass filter: steady at low speed, responsive at high speed."""

    def __init__(self, min_cutoff: float = 0.9, beta: float = 0.015, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, now: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = now
            return x

        dt = max(now - self._t_prev, 1e-4)
        self._t_prev = now

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat


class PCController:
    """Translates smoothed hand coordinates and gestures into Windows OS actions."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.screen_w, self.screen_h = pyautogui.size()

        self._cursor_x = self.screen_w * 0.5
        self._cursor_y = self.screen_h * 0.5
        min_cutoff = float(config["tracking"].get("min_cutoff", 0.9))
        beta = float(config["tracking"].get("speed_beta", 0.015))
        self._filter_x = _OneEuro1D(min_cutoff=min_cutoff, beta=beta)
        self._filter_y = _OneEuro1D(min_cutoff=min_cutoff, beta=beta)

        self._left_down = False
        self._last_scroll_y: float | None = None

        self._last_right_click = 0.0
        self._last_play_pause = 0.0
        self._last_next_track = 0.0
        self._last_zoom_tick = 0.0

        self._volume_iface = self._init_volume()
        self.current_volume: float | None = self.get_volume()

    def _init_volume(self):
        if AudioUtilities is None:
            return None
        try:
            devices = AudioUtilities.GetSpeakers()
            if hasattr(devices, "EndpointVolume"):
                return devices.EndpointVolume
            if IAudioEndpointVolume is not None and CLSCTX_ALL is not None:
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                return interface.QueryInterface(IAudioEndpointVolume)
        except Exception:
            return None
        return None

    def get_volume(self) -> float | None:
        if self._volume_iface is None:
            return None
        try:
            return float(self._volume_iface.GetMasterVolumeLevelScalar())
        except Exception:
            return None

    def set_volume(self, level: float) -> float | None:
        clamped = max(0.0, min(1.0, level))
        if self._volume_iface is not None:
            try:
                self._volume_iface.SetMasterVolumeLevelScalar(clamped, None)
                self.current_volume = clamped
            except Exception:
                pass
        return self.current_volume

    def move_cursor(self, norm_x: float, norm_y: float) -> tuple[int, int]:
        """Map normalized webcam coordinates within active_box to One-Euro smoothed screen coords."""
        box = self.cfg["tracking"]["active_box"]
        x_min, x_max = box["x_min"], box["x_max"]
        y_min, y_max = box["y_min"], box["y_max"]

        rel_x = max(0.0, min(1.0, (norm_x - x_min) / max(x_max - x_min, 1e-4)))
        rel_y = max(0.0, min(1.0, (norm_y - y_min) / max(y_max - y_min, 1e-4)))

        raw_x = rel_x * (self.screen_w - 1)
        raw_y = rel_y * (self.screen_h - 1)

        now = time.monotonic()
        smooth_x = self._filter_x.filter(raw_x, now)
        smooth_y = self._filter_y.filter(raw_y, now)

        dx = smooth_x - self._cursor_x
        dy = smooth_y - self._cursor_y
        deadzone = float(self.cfg["tracking"].get("deadzone_px", 2.5))
        if (dx * dx + dy * dy) ** 0.5 < deadzone:
            return int(self._cursor_x), int(self._cursor_y)

        self._cursor_x = smooth_x
        self._cursor_y = smooth_y

        ix = max(0, min(self.screen_w - 1, int(self._cursor_x)))
        iy = max(0, min(self.screen_h - 1, int(self._cursor_y)))
        try:
            win32api.SetCursorPos((ix, iy))
        except Exception:
            pass
        return ix, iy

    def reset_cursor_filter(self) -> None:
        self._filter_x.reset()
        self._filter_y.reset()

    def set_left_button(self, pressed: bool) -> None:
        if pressed and not self._left_down:
            win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            self._left_down = True
        elif not pressed and self._left_down:
            win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            self._left_down = False

    def release_all(self) -> None:
        self.set_left_button(False)
        self._last_scroll_y = None

    def right_click(self, cooldown: float = 0.6) -> bool:
        now = time.monotonic()
        if now - self._last_right_click < cooldown:
            return False
        win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        self._last_right_click = now
        return True

    def scroll_from_y(self, norm_y: float) -> None:
        if self._last_scroll_y is None:
            self._last_scroll_y = norm_y
            return
        dy = norm_y - self._last_scroll_y
        self._last_scroll_y = norm_y
        if abs(dy) < 0.004:
            return
        speed = self.cfg["gestures"]["scroll_speed"]
        # Hand moves up (dy < 0) -> scroll down or up naturally
        ticks = int(-dy * speed * 120)
        if ticks != 0:
            win32api.mouse_event(win32con.MOUSEEVENTF_WHEEL, 0, 0, ticks, 0)

    def reset_scroll(self) -> None:
        self._last_scroll_y = None

    def toggle_play_pause(self, cooldown: float = 1.2) -> bool:
        now = time.monotonic()
        if now - self._last_play_pause < cooldown:
            return False
        win32api.keybd_event(win32con.VK_MEDIA_PLAY_PAUSE, 0, 0, 0)
        win32api.keybd_event(win32con.VK_MEDIA_PLAY_PAUSE, 0, win32con.KEYEVENTF_KEYUP, 0)
        self._last_play_pause = now
        return True

    def next_track(self, cooldown: float = 1.2) -> bool:
        now = time.monotonic()
        if now - self._last_next_track < cooldown:
            return False
        win32api.keybd_event(win32con.VK_MEDIA_NEXT_TRACK, 0, 0, 0)
        win32api.keybd_event(win32con.VK_MEDIA_NEXT_TRACK, 0, win32con.KEYEVENTF_KEYUP, 0)
        self._last_next_track = now
        return True

    def open_youtube(self) -> None:
        url = self.cfg["apps"]["youtube_autoplay_url"] or self.cfg["apps"]["youtube_url"]
        webbrowser.open(url, new=2)

    def open_paint(self) -> None:
        cmd = self.cfg["apps"]["paint_command"]
        subprocess.Popen([cmd], shell=False)

    def zoom_step(self, delta_norm: float) -> bool:
        """Send Ctrl + MouseWheel to zoom in/out the active window (Browser/Paint)."""
        now = time.monotonic()
        if now - self._last_zoom_tick < 0.08 or abs(delta_norm) < 0.008:
            return False
        sens = self.cfg["gestures"]["zoom_sensitivity"]
        wheel_delta = 120 if delta_norm > 0 else -120
        steps = max(1, min(3, int(abs(delta_norm) * sens / 10)))
        win32api.keybd_event(win32con.VK_CONTROL, 0, 0, 0)
        try:
            for _ in range(steps):
                win32api.mouse_event(win32con.MOUSEEVENTF_WHEEL, 0, 0, wheel_delta, 0)
        finally:
            win32api.keybd_event(win32con.VK_CONTROL, 0, win32con.KEYEVENTF_KEYUP, 0)
        self._last_zoom_tick = now
        return True

    def resize_active_window(self, delta_x_norm: float, delta_y_norm: float, hud_title: str) -> bool:
        """Resize the current foreground non-HUD window smoothly around its center."""
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return False
        title = win32gui.GetWindowText(hwnd)
        if not title or title == hud_title:
            return False

        # Restore if maximized so MoveWindow works
        placement = win32gui.GetWindowPlacement(hwnd)
        if placement[1] == win32con.SW_SHOWMAXIMIZED:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        cur_w = right - left
        cur_h = bottom - top
        cx = (left + right) // 2
        cy = (top + bottom) // 2

        dw = int(delta_x_norm * self.screen_w * 1.1)
        dh = int(delta_y_norm * self.screen_h * 1.1)
        if abs(dw) < 4 and abs(dh) < 4:
            return False

        new_w = max(360, min(self.screen_w, cur_w + dw))
        new_h = max(260, min(self.screen_h, cur_h + dh))
        new_left = max(0, min(self.screen_w - new_w, cx - new_w // 2))
        new_top = max(0, min(self.screen_h - new_h, cy - new_h // 2))

        win32gui.MoveWindow(hwnd, new_left, new_top, new_w, new_h, True)
        return True

    def set_window_topmost(self, window_title: str, topmost: bool = True) -> None:
        hwnd = win32gui.FindWindow(None, window_title)
        if not hwnd:
            return
        flag = win32con.HWND_TOPMOST if topmost else win32con.HWND_NOTOPMOST
        win32gui.SetWindowPos(
            hwnd,
            flag,
            0,
            0,
            0,
            0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE,
        )
