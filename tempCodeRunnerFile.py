
import argparse
import importlib
from typing import Any, Dict, List, Mapping

from gesture_logic import analyze_landmarks, estimate_hand_pose
from hand_tracking import HandTracker, TrackedHand


# Python module names cannot be imported with a leading digit using the normal syntax.
_renderer_module = importlib.import_module("3d_renderer")
HandRenderer = _renderer_module.HandRenderer


