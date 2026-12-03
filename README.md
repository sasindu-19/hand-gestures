# JARVIS Hand Control HUD

Control your Windows PC with **both hands** using your webcam, **MediaPipe**, and **OpenCV** — 100% free and offline.

## Features
- **Right Hand (Mouse & Paint):**
  - **Point (Index finger up):** Smooth cursor movement inside the HUD active box.
  - **Pinch (Thumb + Index):** Left click / **Hold Pinch to Drag & Draw** (perfect for MS Paint!).
  - **Right-Pinch (Thumb + Middle):** Right click.
  - **Peace (Index + Middle up):** Smooth vertical scroll.
- **Left Hand (YouTube, Paint & Media):**
  - **Open Palm (5 fingers):** Play / Pause current song or video.
  - **Peace (Hold 0.7s):** Open YouTube in your browser.
  - **Three Fingers (Hold 0.7s):** Open MS Paint (`mspaint`).
  - **L-Shape (Thumb + Index):** Real-time Windows Master Volume control (move thumb & index apart/closer).
  - **Shaka (Thumb + Pinky, Hold 0.7s):** Next Track.
- **Two-Hand Controls:**
  - **Both Hands Pinch & Move Apart/Together:** Resize active foreground window dynamically.
  - **Both Hands L-Shape & Move Apart/Together:** Zoom in/out (`Ctrl + MouseWheel`) inside Browser or Paint.
- **Safety Sleep / Wake:**
  - Hold a **Fist** on either hand for **1.0 second** to pause or resume all PC control.
- **Always-on-Top Mini HUD:**
  - Stays visible in the corner while you draw in Paint and play music on YouTube.

## Setup & Run
```powershell
.\.venv\Scripts\python.exe main.py
```
Press `Q` or `ESC` in the HUD window to quit.
Customize URLs, smoothing, sensitivity, and preview window size in `config.json`.


.\.venv\Scripts\python.exe main.py

