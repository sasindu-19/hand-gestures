import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "camera": {
        "index": 0,
        "width": 960,
        "height": 540,
        "fps": 30,
        "flip_horizontal": True,
    },
    "hud": {
        "window_name": "JARVIS Hand Control HUD",
        "preview_width": 480,
        "preview_height": 270,
        "always_on_top": True,
    },
    "tracking": {
        "max_num_hands": 2,
        "min_detection_confidence": 0.7,
        "min_tracking_confidence": 0.7,
        "active_box": {
            "x_min": 0.22,
            "x_max": 0.78,
            "y_min": 0.30,
            "y_max": 0.78,
        },
        "smoothing": 0.35,
        "min_cutoff": 1.8,
        "speed_beta": 0.04,
        "deadzone_px": 1.5,
        "swap_handedness": False,
    },
    "gestures": {
        "pinch_ratio_threshold": 0.32,
        "click_lock_seconds": 0.12,
        "hold_action_seconds": 0.7,
        "sleep_toggle_seconds": 1.0,
        "scroll_speed": 45,
        "zoom_sensitivity": 160,
    },
    "apps": {
        "youtube_url": "https://www.youtube.com/results?search_query=lofi+beats+to+relax+study+to",
        "youtube_autoplay_url": "https://www.youtube.com/watch?v=jfKfPfyJRdk",
        "paint_command": "mspaint",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path = "config.json") -> dict[str, Any]:
    """Load configuration from JSON, falling back to defaults for missing keys."""
    path = Path(config_path)
    if not path.exists():
        return dict(DEFAULT_CONFIG)
    with path.open("r", encoding="utf-8") as f:
        user_cfg = json.load(f)
    return _deep_merge(DEFAULT_CONFIG, user_cfg)
