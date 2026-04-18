from __future__ import annotations

import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np


TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


@dataclass
class TrackedHand:
    """Container for a tracked hand in normalized image coordinates."""

    id: str
    handedness: str
    score: float
    landmarks: np.ndarray  # Shape: (21, 3), values are normalized to the camera frame.


class HandTracker:
    """Capture webcam frames and track up to two hands using MediaPipe Hands."""

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 1280,
        frame_height: int = 720,
        max_hands: int = 2,
        smoothing_alpha: float = 0.55,
        draw_debug: bool = False,
    ) -> None:
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.max_hands = max_hands
        self.smoothing_alpha = float(np.clip(smoothing_alpha, 0.05, 1.0))
        self.draw_debug = draw_debug

        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._latest_hands: List[TrackedHand] = []
        self._latest_frame: Optional[np.ndarray] = None
        self._smoothed_by_id: Dict[str, np.ndarray] = {}

        self._api_mode = "solutions" if hasattr(mp, "solutions") else "tasks"

        self._mp_hands: Optional[Any] = None
        self._mp_draw: Optional[Any] = None
        self._mp_styles: Optional[Any] = None
        self._hands: Optional[Any] = None

        self._tasks_vision: Optional[Any] = None
        self._tasks_landmarker: Optional[Any] = None

        self._init_mediapipe_backend()

    def _init_mediapipe_backend(self) -> None:
        if self._api_mode == "solutions":
            self._mp_hands = mp.solutions.hands
            self._mp_draw = mp.solutions.drawing_utils
            self._mp_styles = mp.solutions.drawing_styles
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                model_complexity=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            return

        from mediapipe.tasks import python as mp_tasks_python
        from mediapipe.tasks.python import vision as mp_tasks_vision

        self._tasks_vision = mp_tasks_vision
        model_path = self._resolve_task_model_path()

        options = mp_tasks_vision.HandLandmarkerOptions(
            base_options=mp_tasks_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_tasks_vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._tasks_landmarker = mp_tasks_vision.HandLandmarker.create_from_options(options)

    def _resolve_task_model_path(self) -> Path:
        env_model_path = os.environ.get("MEDIAPIPE_HAND_TASK_PATH", "").strip()
        if env_model_path:
            custom_path = Path(env_model_path).expanduser()
            if custom_path.exists():
                return custom_path
            raise RuntimeError(
                "MEDIAPIPE_HAND_TASK_PATH is set but file was not found: "
                f"{custom_path}"
            )

        default_path = Path(__file__).resolve().parent / "assets" / "hand_landmarker.task"
        if default_path.exists():
            return default_path

        default_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[HandTracker] Downloading hand landmarker model to: {default_path}")

        try:
            urllib.request.urlretrieve(TASK_MODEL_URL, default_path)
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(
                "MediaPipe tasks API requires a hand landmarker model (.task). "
                "Automatic download failed. Either check internet access or set "
                "MEDIAPIPE_HAND_TASK_PATH to a local hand_landmarker.task file."
            ) from exc

        return default_path

    def start(self) -> None:
        """Start webcam capture and MediaPipe processing in a worker thread."""
        if self._running:
            return

        self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.camera_index)

        if not self._cap.isOpened():
            raise RuntimeError(f"Unable to open webcam at index {self.camera_index}.")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="HandTrackerLoop")
        self._thread.start()

    def stop(self) -> None:
        """Stop processing and release resources."""
        self._running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        if self.draw_debug:
            cv2.destroyWindow("Hand Tracking Debug")

        if self._hands is not None:
            self._hands.close()
            self._hands = None

        if self._tasks_landmarker is not None:
            self._tasks_landmarker.close()
            self._tasks_landmarker = None

    def get_latest_hands(self) -> List[TrackedHand]:
        """Return a thread-safe copy of the latest tracked hands."""
        with self._lock:
            return [
                TrackedHand(
                    id=hand.id,
                    handedness=hand.handedness,
                    score=hand.score,
                    landmarks=hand.landmarks.copy(),
                )
                for hand in self._latest_hands
            ]

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Return a copy of the latest frame (annotated if debug mode is enabled)."""
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _capture_loop(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if self._api_mode == "solutions":
                tracked_hands = self._process_with_solutions(frame, rgb_frame)
            else:
                tracked_hands = self._process_with_tasks(frame, rgb_frame)

            # Drop stale entries so smoothing state is only kept for currently visible hands.
            active_ids = {hand.id for hand in tracked_hands}
            for stale_id in list(self._smoothed_by_id):
                if stale_id not in active_ids:
                    del self._smoothed_by_id[stale_id]

            with self._lock:
                self._latest_hands = tracked_hands
                self._latest_frame = frame

            if self.draw_debug:
                cv2.imshow("Hand Tracking Debug", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    self._running = False

    def _process_with_solutions(self, frame: np.ndarray, rgb_frame: np.ndarray) -> List[TrackedHand]:
        if self._hands is None:
            return []

        rgb_frame.flags.writeable = False
        results = self._hands.process(rgb_frame)

        tracked_hands: List[TrackedHand] = []
        label_counts: Dict[str, int] = {}

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                handedness = "Unknown"
                score = 0.0

                if results.multi_handedness and idx < len(results.multi_handedness):
                    classification = results.multi_handedness[idx].classification[0]
                    handedness = str(classification.label)
                    score = float(classification.score)

                hand_id = self._build_hand_id(handedness, label_counts)
                landmarks = np.array(
                    [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark],
                    dtype=np.float32,
                )
                landmarks = self._smooth_landmarks(hand_id, landmarks)

                tracked_hands.append(
                    TrackedHand(
                        id=hand_id,
                        handedness=handedness,
                        score=score,
                        landmarks=landmarks,
                    )
                )

                if self.draw_debug:
                    self._draw_debug_overlay_solution(frame, hand_landmarks, handedness, score)

        return tracked_hands

    def _process_with_tasks(self, frame: np.ndarray, rgb_frame: np.ndarray) -> List[TrackedHand]:
        if self._tasks_landmarker is None:
            return []

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.monotonic() * 1000)
        results = self._tasks_landmarker.detect_for_video(mp_image, timestamp_ms)

        tracked_hands: List[TrackedHand] = []
        label_counts: Dict[str, int] = {}

        for idx, raw_landmarks in enumerate(results.hand_landmarks):
            landmarks = self._landmarks_from_sequence(raw_landmarks)

            handedness = "Unknown"
            score = 0.0
            if idx < len(results.handedness) and results.handedness[idx]:
                category = results.handedness[idx][0]
                handedness = str(
                    getattr(category, "category_name", "")
                    or getattr(category, "display_name", "")
                    or "Unknown"
                )
                score = float(getattr(category, "score", 0.0))

            hand_id = self._build_hand_id(handedness, label_counts)
            landmarks = self._smooth_landmarks(hand_id, landmarks)

            tracked_hands.append(
                TrackedHand(
                    id=hand_id,
                    handedness=handedness,
                    score=score,
                    landmarks=landmarks,
                )
            )

            if self.draw_debug:
                self._draw_debug_overlay_points(frame, landmarks, handedness, score)

        return tracked_hands

    def _build_hand_id(self, handedness: str, label_counts: Dict[str, int]) -> str:
        label_counts[handedness] = label_counts.get(handedness, 0) + 1
        return f"{handedness}_{label_counts[handedness] - 1}"

    def _landmarks_from_sequence(self, landmarks: Sequence[Any]) -> np.ndarray:
        return np.array(
            [
                (
                    float(getattr(lm, "x", 0.0)),
                    float(getattr(lm, "y", 0.0)),
                    float(getattr(lm, "z", 0.0)),
                )
                for lm in landmarks
            ],
            dtype=np.float32,
        )

    def _smooth_landmarks(self, hand_id: str, landmarks: np.ndarray) -> np.ndarray:
        prev = self._smoothed_by_id.get(hand_id)
        if prev is None:
            smoothed = landmarks
        else:
            smoothed = self.smoothing_alpha * landmarks + (1.0 - self.smoothing_alpha) * prev

        self._smoothed_by_id[hand_id] = smoothed
        return smoothed

    def _draw_debug_overlay_solution(
        self,
        frame: np.ndarray,
        hand_landmarks: Any,
        handedness: str,
        score: float,
    ) -> None:
        if self._mp_draw is None or self._mp_hands is None or self._mp_styles is None:
            return

        self._mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
            self._mp_styles.get_default_hand_landmarks_style(),
            self._mp_styles.get_default_hand_connections_style(),
        )

        anchor = hand_landmarks.landmark[0]
        x_px = int(anchor.x * frame.shape[1])
        y_px = int(anchor.y * frame.shape[0])

        cv2.putText(
            frame,
            f"{handedness} ({score:.2f})",
            (x_px + 12, y_px - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def _draw_debug_overlay_points(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        handedness: str,
        score: float,
    ) -> None:
        frame_h, frame_w = frame.shape[:2]

        points: List[Tuple[int, int]] = []
        for lm in landmarks:
            x_px = int(np.clip(lm[0] * frame_w, 0, frame_w - 1))
            y_px = int(np.clip(lm[1] * frame_h, 0, frame_h - 1))
            points.append((x_px, y_px))

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(frame, points[start_idx], points[end_idx], (80, 190, 255), 2, cv2.LINE_AA)

        for x_px, y_px in points:
            cv2.circle(frame, (x_px, y_px), 4, (255, 255, 255), -1, cv2.LINE_AA)

        anchor_x, anchor_y = points[0]
        cv2.putText(
            frame,
            f"{handedness} ({score:.2f})",
            (anchor_x + 12, anchor_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
