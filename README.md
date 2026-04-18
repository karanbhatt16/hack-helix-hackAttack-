# Real-Time Hand Gesture Tracking to 3D Hand Replication

This project captures webcam input, detects hand landmarks with MediaPipe, classifies basic gestures, and drives a real-time 3D hand rig in Panda3D.

## Features

- OpenCV webcam capture.
- MediaPipe Hands tracking (21 landmarks, up to 2 hands).
- Finger states (open/closed) and gesture classification:
  - `fist`
  - `open_hand`
  - `rock`
- Real-time 3D hand rendering with Panda3D.
- Finger bend mapping for:
  - thumb
  - index
  - middle
  - ring
  - pinky
- Real-time synchronization between camera and 3D render loop.
- Smoothing to reduce jitter:
  - landmark-level smoothing in `hand_tracking.py`
  - joint-angle smoothing in `3d_renderer.py`
- Modular project structure:
  - `hand_tracking.py`
  - `gesture_logic.py`
  - `3d_renderer.py`
  - `main.py`

## Project Structure

- `hand_tracking.py`: webcam capture + MediaPipe tracking + landmark smoothing.
- `gesture_logic.py`: joint bend extraction, finger state detection, and gesture logic.
- `3d_renderer.py`: Panda3D renderer and articulated hand rig.
- `main.py`: entrypoint that wires tracking, gesture analysis, and rendering.

## Install

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## MediaPipe Compatibility Notes

- This project supports both MediaPipe APIs:
  - classic `mp.solutions.hands`
  - newer tasks-only builds (`mediapipe>=0.10.33` on some Python versions, including Python 3.13)
- When running with tasks-only MediaPipe, the hand model file is required.
- On first run, `hand_tracking.py` auto-downloads the model to:
  - `assets/hand_landmarker.task`
- If you prefer a custom path, set the environment variable:

```bash
set MEDIAPIPE_HAND_TASK_PATH=C:\path\to\hand_landmarker.task
```

## Run

```bash
python main.py
```

### Useful Options

```bash
python main.py --camera-index 0 --max-hands 2 --debug-camera
```

```bash
python main.py --model assets/hand.glb
```

Arguments:

- `--camera-index`: webcam id (default `0`)
- `--max-hands`: max hands to track (default `2`)
- `--width`: capture width (default `1280`)
- `--height`: capture height (default `720`)
- `--landmark-smoothing`: EMA alpha in `[0..1]` (default `0.55`)
- `--debug-camera`: show annotated MediaPipe camera window
- `--model`: optional GLTF/GLB/OBJ shell model path

## Notes on 3D Model Support

- The renderer already includes a procedural hand rig, so it runs without external assets.
- If you pass `--model`, Panda3D will also load your GLTF/GLB/OBJ model as a visual shell attached to the tracked hand root.
- For production-quality rigging with a custom model, keep your model's finger bone naming consistent and extend `3d_renderer.py` with explicit bone mappings.

## Gesture Logic Summary

In `gesture_logic.py`:

- Bend angles are computed from landmark geometry using joint angles.
- Bend values are normalized into a `finger_curl` score in `[0..1]`.
- Finger state is `open` when curl is below a threshold.
- Gesture rules:
  - all fingers open -> `open_hand`
  - index/middle/ring/pinky closed -> `fist`
  - index + pinky open, middle + ring closed -> `rock`

## Troubleshooting

- If you see `AttributeError: module 'mediapipe' has no attribute 'solutions'`:
  - You are using a tasks-only MediaPipe build.
  - The current code handles this automatically. Re-run `python main.py` and allow the first-run model download.
  - If your network is restricted, manually download `hand_landmarker.task` and set `MEDIAPIPE_HAND_TASK_PATH`.

- If webcam does not open, try another index:

```bash
python main.py --camera-index 1
```

- If tracking is jittery, lower the smoothing alpha:

```bash
python main.py --landmark-smoothing 0.4
```

- If your machine is slow, lower camera resolution:

```bash
python main.py --width 960 --height 540
```
