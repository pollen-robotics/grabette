"""frames.json: the payload written at capture stop (format 2, side-prefixed
names) and the reader that also accepts old recordings (format 1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from grabette import names
from grabette.hardware.frames import build_frames_payload, read_frames_payload

PKG = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
SURFACED = ("camera", "dcam_left", "dcam_right", "gripper_center", "thumb_tip")


def _payload(hand):
    return build_frames_payload(PKG / "urdf" / f"grabette_{hand}" / "robot.urdf", hand)


@pytest.mark.parametrize("hand,side", tuple(names.HAND_TO_SIDE.items()))
def test_payload_uses_the_side_prefixed_names(hand, side):
    p = _payload(hand)
    assert p["format"] == 2 and p["side"] == side
    assert p["urdf_source"] == f"grabette_{hand}/robot.urdf"
    assert p["parent_link"] == names.root_link(side)
    assert set(p["frames_in_parent"]) == {names.frame(side, b) for b in SURFACED}
    F = {k: np.array(v) for k, v in p["frames_in_parent"].items()}
    T_dl, T_cam = F[names.frame(side, "dcam_left")], F[names.frame(side, "camera")]
    np.testing.assert_allclose(np.array(p["T_camera_in_dcam_left"]),
                               np.linalg.inv(T_dl) @ T_cam, atol=1e-12)
    json.dumps(p)  # serializable


def test_dcam_frames_are_the_cameras_own_eyes():
    """dcam_left is the inner eye on both hands (the right camera is upside
    down), 18 mm baseline, and the left model mirrors the right in x."""
    x = {}
    for hand, side in names.HAND_TO_SIDE.items():
        F = _payload(hand)["frames_in_parent"]
        for eye in ("dcam_left", "dcam_right"):
            x[side, eye] = F[names.frame(side, eye)][0][3]
    assert x["r", "dcam_left"] == pytest.approx(-0.0498486, abs=1e-6)
    assert x["r", "dcam_right"] == pytest.approx(-0.0678486, abs=1e-6)
    for eye in ("dcam_left", "dcam_right"):
        assert x["l", eye] == pytest.approx(-x["r", eye], abs=1e-6)
    assert abs(x["r", "dcam_right"] - x["r", "dcam_left"]) == pytest.approx(0.018, abs=1e-6)


def test_payload_rejects_the_wrong_hand():
    """A right URDF read as a left hand has none of the l_ frames: it raises
    (rpi.py logs it and writes no frames.json) instead of writing junk."""
    with pytest.raises(ValueError, match="none of the l_ frames"):
        build_frames_payload(PKG / "urdf" / "grabette_right" / "robot.urdf", "left")


@pytest.mark.parametrize("hand", ["right", "left"])
def test_read_format2_is_identity(hand):
    p = _payload(hand)
    r = read_frames_payload(json.loads(json.dumps(p)))
    assert r.pop("source_format") == 2
    assert r == json.loads(json.dumps(p))


def test_read_format1_recording():
    """A real format-1 frames.json (Orbbec episode 20260909_172417, right hand,
    written from the OAK-era URDF): camera / gripper_center / thumb_tip map to
    the new names; the OAK-D eyes are NOT presented as dcam frames (they are
    12.9 mm from the Orbbec's left eye): dcam keys are None and the OAK
    entries are kept verbatim under legacy_oak."""
    raw = (DATA / "frames_format1_right_oak.json").read_text()
    old = json.loads(raw)
    r = read_frames_payload(json.loads(raw))
    assert r["source_format"] == 1 and r["format"] == 2 and r["side"] == "r"
    assert r["parent_link"] == names.root_link("r")
    assert r["urdf_source"] == "grabette_right/robot.urdf"
    o = old[names.LEGACY_FRAMES_KEY]
    F = r["frames_in_parent"]
    for k in ("camera", "gripper_center", "thumb_tip"):
        assert F[names.frame("r", k)] == o[k]
    assert F[names.frame("r", "dcam_left")] is None and F[names.frame("r", "dcam_right")] is None
    assert r["T_camera_in_dcam_left"] is None
    # Legacy values preserved bit for bit (same floats after a JSON round trip).
    leg = r[names.LEGACY_OAK_KEY]
    assert json.dumps(leg[names.LEGACY_FRAMES_KEY], sort_keys=True) == json.dumps(
        {"oak_l": o["oak_l"], "oak_r": o["oak_r"]}, sort_keys=True)
    assert json.dumps(leg[names.LEGACY_T_CAMERA_KEY]) == json.dumps(old[names.LEGACY_T_CAMERA_KEY])


def test_read_format1_left_hand_takes_the_side_from_urdf_source():
    """Format 1 hard-coded parent_link "grip_r" even for left hands: the side
    comes from urdf_source."""
    old = json.loads((DATA / "frames_format1_right_oak.json").read_text())
    old["urdf_source"] = "grabette_left/robot.urdf"
    r = read_frames_payload(old)
    assert r["side"] == "l" and r["parent_link"] == names.root_link("l")
    assert set(r["frames_in_parent"]) == {names.frame("l", b) for b in SURFACED}


def test_read_format1_without_urdf_source_needs_the_hand():
    """No silent right-hand default: the side comes from metadata.json "hand"
    (hand=), else it raises; a disagreement also raises."""
    old = json.loads((DATA / "frames_format1_right_oak.json").read_text())
    del old["urdf_source"]
    with pytest.raises(ValueError, match="hand="):
        read_frames_payload(old)
    assert read_frames_payload(old, hand="left")["side"] == "l"
    old["urdf_source"] = "robot.urdf"  # bare, no hand in it
    assert read_frames_payload(old, hand="right")["side"] == "r"
    old["urdf_source"] = "grabette_right/robot.urdf"
    with pytest.raises(ValueError, match="disagrees"):
        read_frames_payload(old, hand="left")


def test_read_unknown_format_raises():
    p = _payload("right")
    p["format"] = 3
    with pytest.raises(ValueError, match="unsupported frames.json format 3"):
        read_frames_payload(p)


def test_old_metadata_urdf_name_still_resolves():
    """metadata.json "urdf" of old episodes ("grabette_right") names a model
    directory that still exists; its hand gives the right root link."""
    meta = {"hand": "right", "urdf": "grabette_right"}  # as in 20260909_172417
    path = PKG / "urdf" / meta["urdf"] / "robot.urdf"
    p = build_frames_payload(path, meta["hand"])
    assert p["parent_link"] == names.root_link(names.side_of(meta["hand"]))
    assert p["T_camera_in_dcam_left"] is not None
