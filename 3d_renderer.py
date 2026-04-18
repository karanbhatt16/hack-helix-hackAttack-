from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from direct.task import Task
from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    NodePath,
    TextNode,
    TransparencyAttrib,
    Vec3,
    Vec4,
    loadPrcFileData,
)


loadPrcFileData("", "window-title Real-Time Hand Gesture 3D Replica")
loadPrcFileData("", "win-size 1280 720")
loadPrcFileData("", "show-frame-rate-meter 1")


@dataclass
class FingerNodes:
    mcp: NodePath
    pip: NodePath
    dip: NodePath


class HandRig:
    """Procedural hand rig with three bend joints per finger."""

    FINGER_CONFIG = {
        "thumb": {
            "base_pos": (-0.33, -0.12, 0.0),
            "base_hpr": (35.0, 5.0, -28.0),
            "lengths": (0.20, 0.16, 0.12),
            "width": 0.10,
        },
        "index": {
            "base_pos": (-0.18, 0.30, 0.04),
            "base_hpr": (0.0, 0.0, 0.0),
            "lengths": (0.28, 0.20, 0.16),
            "width": 0.09,
        },
        "middle": {
            "base_pos": (0.0, 0.35, 0.05),
            "base_hpr": (0.0, 0.0, 0.0),
            "lengths": (0.31, 0.22, 0.18),
            "width": 0.095,
        },
        "ring": {
            "base_pos": (0.17, 0.30, 0.04),
            "base_hpr": (0.0, 0.0, 0.0),
            "lengths": (0.29, 0.20, 0.16),
            "width": 0.088,
        },
        "pinky": {
            "base_pos": (0.31, 0.22, 0.02),
            "base_hpr": (0.0, 0.0, 0.0),
            "lengths": (0.23, 0.17, 0.13),
            "width": 0.08,
        },
    }

    def __init__(
        self,
        renderer: ShowBase,
        name: str,
        color: Vec4,
        model_path: Optional[str] = None,
        mirror_geometry: bool = False,
        thumb_axis_sign: float = -1.0,
        palm_facing_sign: float = 1.0,
        vertical_mirror: bool = False,
    ) -> None:
        self.renderer = renderer
        self.name = name
        self.color = color
        self.mirror_geometry = mirror_geometry
        self.thumb_axis_sign = 1.0 if thumb_axis_sign >= 0.0 else -1.0
        self.palm_facing_sign = 1.0 if palm_facing_sign >= 0.0 else -1.0
        self.vertical_mirror = vertical_mirror

        self.root = renderer.render.attachNewNode(f"{name}_root")
        self.root.hide()
        self._pose_target = renderer.render.attachNewNode(f"{name}_pose_target")

        self._unit_box = self._load_unit_box()
        self._build_palm()

        self.fingers: Dict[str, FingerNodes] = {}
        self._current_angles: Dict[str, Dict[str, float]] = {}
        self._build_fingers()

        self._shell_model: Optional[NodePath] = None
        if model_path:
            self._try_load_shell_model(model_path)

    def _load_unit_box(self) -> NodePath:
        for candidate in ("models/box", "models/misc/rgbCube"):
            try:
                return self.renderer.loader.loadModel(candidate)
            except Exception:
                continue

        raise RuntimeError("Unable to load Panda3D unit box model.")

    def _spawn_box(self, parent: NodePath, size: Vec3, pos: Vec3, color: Vec4) -> NodePath:
        node = self._unit_box.copyTo(parent)
        node.setScale(size)
        node.setPos(pos)
        node.setColor(color)
        node.setTwoSided(True)
        return node

    def _build_palm(self) -> None:
        self._spawn_box(
            self.root,
            Vec3(0.62, 0.78, 0.18),
            Vec3(0.0, 0.0, 0.0),
            self.color,
        )

    def _build_fingers(self) -> None:
        for finger, config in self.FINGER_CONFIG.items():
            base = self.root.attachNewNode(f"{self.name}_{finger}_base")
            base_x, base_y, base_z = config["base_pos"]
            base_h, base_p, base_r = config["base_hpr"]

            if self.mirror_geometry:
                # Mirror finger bases across the YZ plane to create opposite-hand chirality.
                base_x = -base_x
                base_h = -base_h
                base_r = -base_r

            base.setPos(base_x, base_y, base_z)
            base.setHpr(base_h, base_p, base_r)

            lengths = config["lengths"]
            width = config["width"]

            mcp = base.attachNewNode(f"{self.name}_{finger}_mcp")
            self._spawn_box(
                mcp,
                Vec3(width, lengths[0], width * 0.9),
                Vec3(0.0, lengths[0] * 0.5, 0.0),
                self.color,
            )

            pip = mcp.attachNewNode(f"{self.name}_{finger}_pip")
            pip.setPos(0.0, lengths[0], 0.0)
            self._spawn_box(
                pip,
                Vec3(width * 0.92, lengths[1], width * 0.82),
                Vec3(0.0, lengths[1] * 0.5, 0.0),
                self.color,
            )

            dip = pip.attachNewNode(f"{self.name}_{finger}_dip")
            dip.setPos(0.0, lengths[1], 0.0)
            self._spawn_box(
                dip,
                Vec3(width * 0.82, lengths[2], width * 0.74),
                Vec3(0.0, lengths[2] * 0.5, 0.0),
                self.color,
            )

            self.fingers[finger] = FingerNodes(mcp=mcp, pip=pip, dip=dip)
            self._current_angles[finger] = {"mcp": 0.0, "pip": 0.0, "dip": 0.0}

    def _try_load_shell_model(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            print(f"[Renderer] Optional model not found: {model_path}")
            return

        try:
            shell = self.renderer.loader.loadModel(model_path)
        except Exception as exc:
            print(f"[Renderer] Could not load optional model '{model_path}': {exc}")
            return

        shell.reparentTo(self.root)
        shell.setScale(0.7)
        shell.setPos(0.0, 0.02, -0.04)
        shell.setColorScale(1.0, 1.0, 1.0, 0.35)
        shell.setTransparency(TransparencyAttrib.MAlpha)
        shell.setTwoSided(True)
        self._shell_model = shell

    def show(self) -> None:
        self.root.show()

    def hide(self) -> None:
        self.root.hide()

    def update(self, hand_data: Mapping[str, object], angle_smoothing: float = 0.35) -> None:
        landmarks = hand_data.get("landmarks")
        pose = hand_data.get("pose")

        if isinstance(landmarks, np.ndarray) and isinstance(pose, Mapping):
            self._update_root_pose(landmarks, pose)

        joint_bends = hand_data.get("joint_bends")
        if isinstance(joint_bends, Mapping):
            for finger, nodes in self.fingers.items():
                if finger not in joint_bends:
                    continue
                bends = joint_bends[finger]
                if not isinstance(bends, Mapping):
                    continue

                self._apply_smoothed_angle(finger, "mcp", nodes.mcp, float(bends.get("mcp", 0.0)), angle_smoothing)
                self._apply_smoothed_angle(finger, "pip", nodes.pip, float(bends.get("pip", 0.0)), angle_smoothing)
                self._apply_smoothed_angle(finger, "dip", nodes.dip, float(bends.get("dip", 0.0)), angle_smoothing)

    def _apply_smoothed_angle(
        self,
        finger: str,
        joint_name: str,
        node: NodePath,
        target_angle: float,
        alpha: float,
    ) -> None:
        current_angle = self._current_angles[finger][joint_name]
        smoothed = current_angle + (target_angle - current_angle) * alpha
        self._current_angles[finger][joint_name] = smoothed

        # Positive bend values fold fingers toward the palm.
        node.setP(-smoothed)

    @staticmethod
    def _normalize_np(v: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return (v / norm).astype(np.float32)

    @staticmethod
    def _mp_to_world_vector(v: np.ndarray) -> np.ndarray:
        # MediaPipe uses image-centric coordinates (x right, y down, z depth).
        # Panda3D uses x right, y forward, z up.
        return np.array([v[0], v[2], -v[1]], dtype=np.float32)

    @staticmethod
    def _lerp_angle_deg(current: float, target: float, alpha: float) -> float:
        delta = (target - current + 180.0) % 360.0 - 180.0
        return current + delta * alpha

    def _apply_vertical_mirror(self, v: np.ndarray) -> np.ndarray:
        if not self.vertical_mirror:
            return v
        mirrored = v.copy()
        mirrored[2] = -mirrored[2]
        return mirrored

    def _update_root_pose(self, landmarks: np.ndarray, pose: Mapping[str, object]) -> None:
        palm_center = np.array(pose.get("palm_center", landmarks[0]), dtype=np.float32)
        forward = np.array(pose.get("forward", [0.0, 1.0, 0.0]), dtype=np.float32)
        across = np.array(pose.get("across", [1.0, 0.0, 0.0]), dtype=np.float32)
        normal = np.array(pose.get("normal", [0.0, 0.0, 1.0]), dtype=np.float32)

        target_pos = Vec3(
            float((palm_center[0] - 0.5) * 4.2),
            float(-1.1 + palm_center[2] * 9.0),
            float((0.5 - palm_center[1]) * 3.2),
        )

        current_pos = self.root.getPos()
        new_pos = current_pos + (target_pos - current_pos) * 0.25
        self.root.setPos(new_pos)

        world_forward = self._normalize_np(self._apply_vertical_mirror(self._mp_to_world_vector(forward)))
        world_x_axis = self._normalize_np(self._apply_vertical_mirror(self._mp_to_world_vector(across)))

        # Align the local negative X (thumb side in this rig) with the detected thumb side.
        thumb_anchor = landmarks[1] if landmarks.shape[0] > 1 else landmarks[0]
        side_midpoint = 0.5 * (landmarks[5] + landmarks[17]) if landmarks.shape[0] > 17 else landmarks[0]
        thumb_side = self._normalize_np(self._apply_vertical_mirror(self._mp_to_world_vector(thumb_anchor - side_midpoint)))
        expected_thumb_axis = world_x_axis * self.thumb_axis_sign
        if float(np.linalg.norm(thumb_side)) > 1e-6 and float(np.dot(expected_thumb_axis, thumb_side)) < 0.0:
            world_x_axis = -world_x_axis

        world_normal_hint = self._normalize_np(self._apply_vertical_mirror(self._mp_to_world_vector(normal)))

        if float(np.linalg.norm(world_forward)) < 1e-6:
            world_forward = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if float(np.linalg.norm(world_x_axis)) < 1e-6:
            world_x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        world_z_axis = self._normalize_np(np.cross(world_x_axis, world_forward))
        if float(np.linalg.norm(world_z_axis)) < 1e-6:
            world_z_axis = world_normal_hint

        if float(np.dot(world_z_axis, world_normal_hint)) * self.palm_facing_sign < 0.0:
            world_z_axis = -world_z_axis

        world_x_axis = self._normalize_np(np.cross(world_forward, world_z_axis))
        world_z_axis = self._normalize_np(np.cross(world_x_axis, world_forward))

        forward_vec = Vec3(
            float(world_forward[0]),
            float(world_forward[1]),
            float(world_forward[2]),
        )
        up_vec = Vec3(float(world_z_axis[0]), float(world_z_axis[1]), float(world_z_axis[2]))

        self._pose_target.setPos(new_pos)
        self._pose_target.lookAt(new_pos + forward_vec, up_vec)
        target_hpr = self._pose_target.getHpr()
        current_hpr = self.root.getHpr()

        smoothed_hpr = Vec3(
            self._lerp_angle_deg(float(current_hpr.x), float(target_hpr.x), 0.25),
            self._lerp_angle_deg(float(current_hpr.y), float(target_hpr.y), 0.25),
            self._lerp_angle_deg(float(current_hpr.z), float(target_hpr.z), 0.25),
        )
        self.root.setHpr(smoothed_hpr)


class HandRenderer(ShowBase):
    """Panda3D app that displays one rig per detected hand."""

    def __init__(
        self,
        hand_provider: Callable[[], List[Mapping[str, object]]],
        model_path: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.hand_provider = hand_provider

        self.disableMouse()
        self.setBackgroundColor(0.02, 0.02, 0.04, 1.0)
        self.cam.setPos(0.0, -8.2, 2.4)
        self.cam.lookAt(0.0, 0.2, 0.3)

        self._setup_lights()

        self.left_rig = HandRig(
            renderer=self,
            name="Left",
            color=Vec4(0.66, 0.82, 0.96, 1.0),
            model_path=model_path,
            mirror_geometry=False,
            thumb_axis_sign=1.0,
            palm_facing_sign=-1.0,
            vertical_mirror=False,
        )
        self.right_rig = HandRig(
            renderer=self,
            name="Right",
            color=Vec4(0.95, 0.70, 0.62, 1.0),
            model_path=model_path,
            mirror_geometry=True,
            thumb_axis_sign=1.0,
            palm_facing_sign=1.0,
            vertical_mirror=False,
        )

        self.status_text = OnscreenText(
            text="Initializing webcam...",
            pos=(-1.32, 0.92),
            align=TextNode.ALeft,
            fg=(0.95, 0.95, 0.95, 1.0),
            scale=0.05,
            mayChange=True,
        )

        self.accept("escape", self.userExit)
        self.taskMgr.add(self._update_scene_task, "UpdateSceneTask")

    def _setup_lights(self) -> None:
        ambient = AmbientLight("ambient")
        ambient.setColor((0.25, 0.25, 0.30, 1.0))
        ambient_node = self.render.attachNewNode(ambient)
        self.render.setLight(ambient_node)

        key = DirectionalLight("key")
        key.setColor((0.90, 0.90, 0.82, 1.0))
        key_node = self.render.attachNewNode(key)
        key_node.setHpr(-18, -38, 0)
        self.render.setLight(key_node)

        fill = DirectionalLight("fill")
        fill.setColor((0.45, 0.50, 0.65, 1.0))
        fill_node = self.render.attachNewNode(fill)
        fill_node.setHpr(135, -10, 0)
        self.render.setLight(fill_node)

    def _update_scene_task(self, task: Task) -> Task:
        hands = self.hand_provider()

        left_visible = False
        right_visible = False
        status_lines: List[str] = []

        for hand in hands[:2]:
            handedness = str(hand.get("handedness", "Unknown"))
            gesture = str(hand.get("gesture", "unknown"))

            if handedness == "Left":
                self.left_rig.show()
                self.left_rig.update(hand)
                left_visible = True
                status_lines.append(f"Left:  {gesture}")
            elif handedness == "Right":
                self.right_rig.show()
                self.right_rig.update(hand)
                right_visible = True
                status_lines.append(f"Right: {gesture}")
            else:
                # Fallback assignment when handedness classification is uncertain.
                if not left_visible:
                    self.left_rig.show()
                    self.left_rig.update(hand)
                    left_visible = True
                    status_lines.append(f"Hand A: {gesture}")
                elif not right_visible:
                    self.right_rig.show()
                    self.right_rig.update(hand)
                    right_visible = True
                    status_lines.append(f"Hand B: {gesture}")

        if not left_visible:
            self.left_rig.hide()
        if not right_visible:
            self.right_rig.hide()

        if status_lines:
            self.status_text.setText("Detected gestures\n" + "\n".join(status_lines))
        else:
            self.status_text.setText("Show one or two hands to the webcam")

        return Task.cont
