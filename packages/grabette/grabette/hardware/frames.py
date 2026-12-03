"""URDF frame extraction for per-episode metadata.

Reads a URDF, extracts the fixed-joint origins for the frames a downstream
consumer typically wants (camera, dcam_left, dcam_right, gripper_center,
thumb_tip), and composes the transform that expresses the primary RPi camera
pose in the depth camera's left-eye frame (the SLAM output frame).

Consumer contract for the per-episode `frames.json` (format 2; model names
come from grabette.names; <s> = r on a right hand, l on a left one):

    {
      "format":                2,
      "urdf_source":           "grabette_right/robot.urdf"   (or grabette_left),
      "side":                  "<s>",
      "parent_link":           "<s>_grip",
      "frames_in_parent":      { "<s>_camera": [[4x4]], "<s>_dcam_left": [[4x4]], ... },
      "T_camera_in_dcam_left": [[4x4]],
      "note":                  "..."
    }

All 4x4 matrices are row-major homogeneous transforms in the URDF unit
convention (meters, radians). `frames_in_parent[X]` is the pose of frame X
expressed in the root link `parent_link`, i.e. p_parent = T @ p_X.

Format 1 (episodes recorded before the side prefixes) stored unprefixed
names; `read_frames_payload()` reads both formats into format 2.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from grabette import names

FORMAT = 2

# The frames surfaced in the per-episode payload (functional names; the
# payload keys are the side-prefixed model names). All hang off the root link.
_FRAMES_OF_INTEREST = ("camera", "dcam_left", "dcam_right", "gripper_center", "thumb_tip")


def _rpy_to_rotation(rpy: tuple[float, float, float]) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw -> 3x3 rotation matrix.

    URDF convention (fixed / extrinsic axes): first roll around X, then pitch
    around Y, then yaw around Z. Equivalent compound rotation is Rz*Ry*Rx.
    """
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=np.float64)


def _pose_to_matrix(xyz: tuple[float, float, float],
                    rpy: tuple[float, float, float]) -> np.ndarray:
    """(xyz, rpy) URDF origin -> 4x4 homogeneous transform."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rpy_to_rotation(rpy)
    T[:3, 3] = xyz
    return T


def _read_urdf_joint_origins(
    urdf_path: Path,
) -> dict[str, tuple[str, tuple[float, float, float], tuple[float, float, float]]]:
    """Parse a URDF and return {joint_name: (parent_link, xyz, rpy)} for every
    joint that has an <origin> child. Missing attributes default to zeros per
    URDF spec."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    out: dict[str, tuple] = {}
    for joint in root.findall("joint"):
        name = joint.get("name")
        origin = joint.find("origin")
        if name is None or origin is None:
            continue
        xyz = tuple(float(x) for x in origin.get("xyz", "0 0 0").split())
        rpy = tuple(float(x) for x in origin.get("rpy", "0 0 0").split())
        out[name] = (joint.find("parent").get("link"), xyz, rpy)
    return out


def _invert(T: np.ndarray) -> np.ndarray:
    """Rigid-transform inverse: R^T and -R^T @ t."""
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def build_frames_payload(urdf_path: Path, hand: str) -> dict:
    """Read the URDF of a `hand` ('right'/'left') Grabette and produce the
    JSON-serializable per-episode frames payload (format 2).

    The frames we surface all hang off the root link `<side>_grip`, so
    `frames_in_parent[X]` directly equals `T_X_in_grip`. `T_camera_in_dcam_left`
    is precomposed as a convenience for consumers who want the primary camera
    pose in the SLAM output frame (the stream dcam_left.mp4 is recorded by the
    `<side>_dcam_left` eye):

        T_camera_in_dcam_left = inv(T_dcam_left_in_grip) @ T_camera_in_grip
    """
    side = names.side_of(hand)
    parent = names.root_link(side)
    origins = _read_urdf_joint_origins(urdf_path)

    frames_in_parent: dict[str, list[list[float]]] = {}
    matrices: dict[str, np.ndarray] = {}
    for base in _FRAMES_OF_INTEREST:
        joint_name = names.frame_joint(side, base)
        if joint_name not in origins:
            continue
        joint_parent, xyz, rpy = origins[joint_name]
        if joint_parent != parent:
            raise ValueError(f"{joint_name} hangs off {joint_parent!r}, expected {parent!r}")
        M = _pose_to_matrix(xyz, rpy)
        matrices[base] = M
        frames_in_parent[names.frame(side, base)] = M.tolist()
    if not frames_in_parent:
        # Wrong hand for this URDF (or a pre-prefix model): fail loudly, the
        # caller logs it, rather than writing an empty payload.
        raise ValueError(f"{urdf_path} has none of the {side}_ frames {_FRAMES_OF_INTEREST}")

    T_camera_in_dcam_left: list[list[float]] | None = None
    if "camera" in matrices and "dcam_left" in matrices:
        T_camera_in_dcam_left = (_invert(matrices["dcam_left"]) @ matrices["camera"]).tolist()

    return {
        "format": FORMAT,
        "urdf_source": str(urdf_path.name if urdf_path.parent.name == ""
                           else Path(urdf_path.parent.name) / urdf_path.name),
        "side": side,
        "parent_link": parent,
        "frames_in_parent": frames_in_parent,
        "T_camera_in_dcam_left": T_camera_in_dcam_left,
        "note": (
            "4x4 row-major homogeneous transforms, meters + radians. "
            "frames_in_parent[X] = T_X_in_parent (pose of frame X in the root "
            "link parent_link). T_camera_in_dcam_left = "
            "inv(T_dcam_left_in_parent) @ T_camera_in_parent, with dcam_left the "
            "depth camera's own left eye (the one recording dcam_left.mp4) — "
            "provided as a convenience so SLAM poses (produced in that frame) "
            "can be re-expressed in the primary RPi camera frame without URDF "
            "parsing."
        ),
    }


def read_frames_payload(payload: dict) -> dict:
    """Any frames.json payload (format 1 or 2) -> format 2.

    Format 1 (before the side prefixes) stored unprefixed keys in
    "frames_in_grip_r" (also for left hands) and `oak_l`/`oak_r` or
    `dcam_left`/`dcam_right` for the depth camera's eyes; the side is read from
    `urdf_source` (`grabette_left/...` -> 'l', else 'r'). Values are returned
    UNCHANGED: they are what the URDF in use at capture time said (an OAK-era
    `oak_l` is the OAK-D's left eye position even when an Orbbec recorded the
    episode; a format-1 right-hand dcam_left is the pre-2026-12-03 label, 18 mm
    off the camera's own left eye). `source_format` tells which one was read.
    """
    if payload.get("format") == FORMAT:
        return {**payload, "source_format": FORMAT}
    side = names.side_of("left" if str(payload.get("urdf_source", "")).startswith("grabette_left")
                         else "right")
    frames_in_parent = {
        names.frame(side, names.LEGACY_FRAME_KEYS[k]): v
        for k, v in payload[names.LEGACY_FRAMES_KEY].items()
        if k in names.LEGACY_FRAME_KEYS
    }
    return {
        "format": FORMAT,
        "source_format": 1,
        "urdf_source": payload.get("urdf_source"),
        "side": side,
        "parent_link": names.root_link(side),
        "frames_in_parent": frames_in_parent,
        "T_camera_in_dcam_left": payload.get(names.LEGACY_T_CAMERA_KEY),
        "note": payload.get("note"),
    }
