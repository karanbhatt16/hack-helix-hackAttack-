from __future__ import annotations

from typing import Dict, Mapping

import numpy as np


FINGER_CHAIN = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

MAX_BEND_DEGREES = {
    "thumb": {"mcp": 65.0, "pip": 75.0, "dip": 50.0},
    "index": {"mcp": 80.0, "pip": 105.0, "dip": 90.0},
    "middle": {"mcp": 80.0, "pip": 110.0, "dip": 95.0},
    "ring": {"mcp": 80.0, "pip": 110.0, "dip": 95.0},
    "pinky": {"mcp": 85.0, "pip": 115.0, "dip": 100.0},
}


def _angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees."""
    ba = a - b
    bc = c - b

    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-6:
        return 180.0

    cosine = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _normalize_vector(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    return (v / norm).astype(np.float32)


def extract_joint_bends(landmarks: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Convert MediaPipe landmark geometry into finger bend angles."""
    wrist = landmarks[0]
    bends: Dict[str, Dict[str, float]] = {}

    for finger, chain in FINGER_CHAIN.items():
        a, b, c, d = (landmarks[idx] for idx in chain)

        if finger == "thumb":
            mcp_bend = np.clip(
                180.0 - _angle_degrees(wrist, b, c),
                0.0,
                MAX_BEND_DEGREES[finger]["mcp"],
            )
            pip_bend = np.clip(
                180.0 - _angle_degrees(b, c, d),
                0.0,
                MAX_BEND_DEGREES[finger]["pip"],
            )
            dip_bend = np.clip(
                pip_bend * 0.65,
                0.0,
                MAX_BEND_DEGREES[finger]["dip"],
            )
        else:
            mcp_bend = np.clip(
                180.0 - _angle_degrees(wrist, a, b),
                0.0,
                MAX_BEND_DEGREES[finger]["mcp"],
            )
            pip_bend = np.clip(
                180.0 - _angle_degrees(a, b, c),
                0.0,
                MAX_BEND_DEGREES[finger]["pip"],
            )
            dip_bend = np.clip(
                180.0 - _angle_degrees(b, c, d),
                0.0,
                MAX_BEND_DEGREES[finger]["dip"],
            )

        bends[finger] = {
            "mcp": float(mcp_bend),
            "pip": float(pip_bend),
            "dip": float(dip_bend),
        }

    return bends


def extract_finger_curls(joint_bends: Mapping[str, Mapping[str, float]]) -> Dict[str, float]:
    """Build a normalized curl score [0..1] from joint bend angles."""
    curls: Dict[str, float] = {}

    for finger, bends in joint_bends.items():
        max_bends = MAX_BEND_DEGREES[finger]

        mcp = float(np.clip(bends["mcp"] / max_bends["mcp"], 0.0, 1.0))
        pip = float(np.clip(bends["pip"] / max_bends["pip"], 0.0, 1.0))
        dip = float(np.clip(bends["dip"] / max_bends["dip"], 0.0, 1.0))

        curls[finger] = float(np.clip(0.35 * mcp + 0.45 * pip + 0.20 * dip, 0.0, 1.0))

    return curls


def finger_states_from_curls(
    curls: Mapping[str, float],
    open_threshold: float = 0.45,
) -> Dict[str, bool]:
    """Return True for open fingers and False for closed fingers."""
    states: Dict[str, bool] = {}

    for finger, curl in curls.items():
        threshold = open_threshold + (0.05 if finger == "thumb" else 0.0)
        states[finger] = float(curl) < threshold

    return states


def detect_basic_gesture(finger_states: Mapping[str, bool]) -> str:
    """Classify a simple high-level gesture from per-finger open/closed states."""
    thumb = bool(finger_states.get("thumb", False))
    index = bool(finger_states.get("index", False))
    middle = bool(finger_states.get("middle", False))
    ring = bool(finger_states.get("ring", False))
    pinky = bool(finger_states.get("pinky", False))

    if thumb and index and middle and ring and pinky:
        return "open_hand"

    if not index and not middle and not ring and not pinky:
        return "fist"

    if index and pinky and not middle and not ring:
        return "rock"

    return "unknown"


def estimate_hand_pose(landmarks: np.ndarray) -> Dict[str, np.ndarray]:
    """Estimate a compact hand pose frame from landmarks for 3D placement."""
    wrist = landmarks[0]
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    pinky_mcp = landmarks[17]

    palm_center = (wrist + index_mcp + middle_mcp + pinky_mcp) / 4.0
    across = _normalize_vector(index_mcp - pinky_mcp)
    forward = _normalize_vector(middle_mcp - wrist)

    normal = np.cross(across, forward)
    normal = _normalize_vector(normal)

    return {
        "palm_center": palm_center.astype(np.float32),
        "across": across.astype(np.float32),
        "forward": forward.astype(np.float32),
        "normal": normal.astype(np.float32),
    }


def analyze_landmarks(landmarks: np.ndarray) -> Dict[str, object]:
    """Compute all gesture and joint values needed by the renderer."""
    joint_bends = extract_joint_bends(landmarks)
    finger_curls = extract_finger_curls(joint_bends)
    finger_states = finger_states_from_curls(finger_curls)
    gesture = detect_basic_gesture(finger_states)

    return {
        "joint_bends": joint_bends,
        "finger_curls": finger_curls,
        "finger_states": finger_states,
        "gesture": gesture,
    }
