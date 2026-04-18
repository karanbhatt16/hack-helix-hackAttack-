from __future__ import annotations

import argparse
import importlib
from typing import Any, Dict, List, Mapping

import numpy as np

from gesture_logic import analyze_landmarks, estimate_hand_pose
from hand_tracking import HandTracker, TrackedHand


# Python module names cannot be imported with a leading digit using the normal syntax.
_renderer_module = importlib.import_module("3d_renderer")
HandRenderer = _renderer_module.HandRenderer


def _infer_handedness_from_landmarks(
    landmarks: np.ndarray,
    fallback_handedness: str,
) -> str:
    """Infer left/right for mirrored webcam input from hand geometry.

    The camera frame is flipped in `hand_tracking.py` (`cv2.flip(frame, 1)`),
    so landmark x-coordinates are mirror/selfie oriented.
    """
    if landmarks.shape[0] <= 17:
        return fallback_handedness

    # Index MCP (5) minus Pinky MCP (17) points toward the thumb side in this setup.
    across_x = float(landmarks[5, 0] - landmarks[17, 0])
    if across_x > 0.01:
        return "Left"
    if across_x < -0.01:
        return "Right"

    return fallback_handedness


def _build_hand_payload(tracked_hands: List[TrackedHand]) -> List[Mapping[str, object]]:
    payload: List[Dict[str, object]] = []

    for hand in tracked_hands:
        analysis = analyze_landmarks(hand.landmarks)
        pose = estimate_hand_pose(hand.landmarks)
        resolved_handedness = _infer_handedness_from_landmarks(hand.landmarks, hand.handedness)

        payload.append(
            {
                "id": hand.id,
                "handedness": resolved_handedness,
                "raw_handedness": hand.handedness,
                "score": hand.score,
                "landmarks": hand.landmarks,
                "pose": pose,
                "joint_bends": analysis["joint_bends"],
                "finger_curls": analysis["finger_curls"],
                "finger_states": analysis["finger_states"],
                "gesture": analysis["gesture"],
            }
        )

    return payload


class TrackerBridge:
    """Bridge object used by the renderer to fetch fresh, analyzed hand data."""

    def __init__(self, tracker: HandTracker) -> None:
        self.tracker = tracker

    def get_hands(self) -> List[Mapping[str, object]]:
        tracked_hands = self.tracker.get_latest_hands()
        return _build_hand_payload(tracked_hands)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time hand gesture tracking + 3D hand replication.",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--max-hands", type=int, default=2, help="Maximum number of hands to track")
    parser.add_argument("--width", type=int, default=1280, help="Camera capture width")
    parser.add_argument("--height", type=int, default=720, help="Camera capture height")
    parser.add_argument(
        "--landmark-smoothing",
        type=float,
        default=0.55,
        help="Landmark EMA smoothing factor in [0..1]",
    )
    parser.add_argument(
        "--debug-camera",
        action="store_true",
        help="Show the MediaPipe debug camera window (ESC to close).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Optional path to a hand GLTF/GLB/OBJ shell model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    tracker = HandTracker(
        camera_index=args.camera_index,
        frame_width=args.width,
        frame_height=args.height,
        max_hands=args.max_hands,
        smoothing_alpha=args.landmark_smoothing,
        draw_debug=args.debug_camera,
    )

    try:
        tracker.start()
    except RuntimeError as exc:
        print(f"[Error] {exc}")
        return 1

    bridge = TrackerBridge(tracker)
    app = HandRenderer(
        hand_provider=bridge.get_hands,
        model_path=args.model or None,
    )

    try:
        app.run()
    finally:
        tracker.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
