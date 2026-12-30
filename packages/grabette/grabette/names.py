"""THE registry of Grabette model names (URDF links/joints, MJCF bodies/sites).

Convention (2026-12-03 export, same as the OpenArm registry in grabette-policy
`openarm_gripette_model/names.py`): every link, frame and joint of the handheld
Grabette carries its side prefix, `r_` or `l_`. A right Grabette is the model
`urdf/grabette_right/` (root link `r_grip`), a left one `urdf/grabette_left/`
(root link `l_grip`). Code never spells a model name literally: it asks this
module (tests/test_names.py enforces it).

NOT model names, so not here and never prefixed:
  - the model directories `grabette_right` / `grabette_left` (metadata.json
    "urdf" keeps naming them);
  - the depth-camera STREAM files and keys (`dcam_left.mp4`,
    `dcam_left_timestamps.json`, metadata key `dcam`, legacy `oakd_*`);
  - the angle sensor names `proximal` / `distal` (AngleSample fields,
    angle_data.json value order).

dcam_left / dcam_right are the Orbbec's OWN left/right eyes, with the axes of
the saved image (OpenCV: x right, y down, z forward). A right Grabette carries
the camera upside down and rotates its images 180 deg in capture
(`orbbec_rotate_180`); its eyes are swapped compared with an upright mount,
and the model follows the eyes: the stream `dcam_left.mp4` is recorded by
`<side>_dcam_left` on both hands (the eye on the inner side, |x| = 49.8 mm in the
grip link; the other eye is 18 mm further out). Their depth along the optical
axis is measured, not CAD: dcam frames moved 4.790 mm back along the optical
axis by hand (2026-12-10 rig calibration of a right and a left Grabette; D1's
13.240 mm of 2026-12-07 was 8.45 mm too deep); re-apply with grabette-policy
`robots/openarm/openarm_gripette_model/dcam_depth.py` after an Onshape
re-export, or move into Onshape (the models are the onshape_exports
2026-12-10-dcam-depth copy).

Finger joints: both `<side>_proximal` and `<side>_distal` have range
[0, pi/2] and close the gripper with POSITIVE angles, the same convention as
the recorded angles (metadata "angle_convention": "positive_closing"), so a
recorded angle IS the model joint angle (no sign flip anywhere).
"""

SIDES = ("r", "l")
# settings.hand / metadata.json "hand" -> side prefix.
HAND_TO_SIDE = {"right": "r", "left": "l"}

# Frames (URDF dummy links attached by a fixed joint `<frame>_frame`, MJCF
# sites). All hang off the root link except finger_tip (on the distal link).
_FRAMES = ("camera", "gripper_base", "gripper_center", "thumb_tip",
           "finger_tip", "dcam_left", "dcam_right", "aruco")
# Actuated finger joints (MJCF hinge joints of the same name).
_JOINTS = ("proximal", "distal")
# Bodies with geometry, root first.
_LINKS = ("grip", "proximal_bend", "distal")


def side_of(hand: str) -> str:
    """'right' / 'left' (settings.hand, metadata "hand") -> 'r' / 'l'."""
    if hand not in HAND_TO_SIDE:
        raise ValueError(f"hand must be one of {tuple(HAND_TO_SIDE)}, got {hand!r}")
    return HAND_TO_SIDE[hand]


def _p(side: str, base: str) -> str:
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    return f"{side}_{base}"


def frame(side: str, base: str) -> str:
    """One frame by its functional name, e.g. frame("r", "dcam_left")."""
    if base not in _FRAMES:
        raise ValueError(f"unknown frame {base!r}; known: {_FRAMES}")
    return _p(side, base)


def frame_joint(side: str, base: str) -> str:
    """The URDF fixed joint attaching a frame: `<side>_<frame>_frame`."""
    return f"{frame(side, base)}_frame"


def frames(side: str) -> tuple[str, ...]:
    return tuple(_p(side, b) for b in _FRAMES)


def frame_joints(side: str) -> tuple[str, ...]:
    return tuple(f"{f}_frame" for f in frames(side))


def joints(side: str) -> tuple[str, ...]:
    """The two finger joints: (proximal, distal)."""
    return tuple(_p(side, b) for b in _JOINTS)


def links(side: str) -> tuple[str, ...]:
    """Bodies with geometry, root first."""
    return tuple(_p(side, b) for b in _LINKS)


def root_link(side: str) -> str:
    """The URDF root link / MJCF free-floating body."""
    return _p(side, "grip")


# ── Old names, for READING old recordings only ─────────────────────────────
# frames.json written before the side prefixes (format 1) stored unprefixed
# frame names inside "frames_in_grip_r" (also for left hands: the parent link
# was hard-coded), plus the OAK-era `oak_l`/`oak_r` and T_camera_in_oak_l.
# Format-1 key -> frame base name, ONLY for frames whose meaning did not
# change (map through frame(side, base)). The depth-camera keys are NOT mapped:
# format-1 `oak_l`/`oak_r` are the OAK-D CAD eyes even in Orbbec episodes
# (12.9 mm from the Orbbec's r_dcam_left), so they are kept verbatim under
# LEGACY_OAK_KEY and never presented as dcam frames.
LEGACY_FRAME_KEYS = {
    "camera": "camera",
    "gripper_center": "gripper_center",
    "thumb_tip": "thumb_tip",
}
LEGACY_FRAMES_KEY = "frames_in_grip_r"
LEGACY_T_CAMERA_KEY = "T_camera_in_oak_l"
LEGACY_OAK_KEY = "legacy_oak"
# Pre-prefix model names (aruco-cube-frame and OAK-era exports). Listed so the
# guard test catches a leftover literal; no runtime code needs them.
RETIRED_NAMES = (
    "grip_r", "grip_l", "proximal_bend_r", "proximal_bend_l", "distal_r", "distal_l",
    "oak_l", "oak_r", "oak_l_frame", "oak_r_frame",
    *(f"{b}_frame" for b in _FRAMES),
)
