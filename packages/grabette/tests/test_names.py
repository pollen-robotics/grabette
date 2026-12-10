"""Guards for the Grabette model-name registry (grabette/names.py).

1. The registry IS the models: every committed URDF/MJCF (full and viewer
   copies) holds exactly the registry's names, nothing else.
2. MJCF: a single free joint, on the root body (an Onshape export can carry a
   stray empty free body, e.g. camera_flex_l; it must not ship).
3. Finger convention: both joints range [0, pi/2] and close with positive
   angles (the recorded angle convention, so no sign flip anywhere).
4. No code spells a model name: quoted literals of registry names or of the
   retired pre-prefix names only appear in names.py. Bare base names
   ("dcam_left", "proximal", ...) are NOT guarded: they double as stream and
   angle-sensor names. A bare base name used as a model name would slip
   through (e.g. viewer.html driving 'proximal' without SIDE_PREFIX).
"""
from __future__ import annotations

import importlib.util
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from grabette import names

PKG = Path(__file__).resolve().parents[1]
URDF = PKG / "urdf"
HANDS = tuple(names.HAND_TO_SIDE.items())  # (("right", "r"), ("left", "l"))


def _urdf(path: Path):
    root = ET.parse(path).getroot()
    links = {lk.get("name") for lk in root.findall("link")}
    joints = {j.get("name"): j for j in root.findall("joint")}
    children = {j.find("child").get("link") for j in joints.values()}
    return links, joints, links - children


@pytest.mark.parametrize("hand,side", HANDS)
@pytest.mark.parametrize("variant", ["", "_viewer"])
def test_urdf_names_are_exactly_the_registry(hand, side, variant):
    links, joints, roots = _urdf(URDF / f"grabette_{hand}{variant}" / "robot.urdf")
    assert links == set(names.links(side)) | set(names.frames(side))
    assert set(joints) == set(names.joints(side)) | set(names.frame_joints(side))
    assert roots == {names.root_link(side)}
    # viewer.html reads the side prefix off the root link with this pattern.
    assert re.fullmatch(r"([rl])_grip", names.root_link(side)).group(1) == side
    for base in ("camera", "gripper_base", "gripper_center", "thumb_tip",
                 "dcam_left", "dcam_right", "aruco"):
        j = joints[names.frame_joint(side, base)]
        assert j.find("parent").get("link") == names.root_link(side)
        assert j.find("child").get("link") == names.frame(side, base)
    tip = joints[names.frame_joint(side, "finger_tip")]
    assert tip.find("parent").get("link") == names.links(side)[-1]


@pytest.mark.parametrize("hand,side", HANDS)
def test_finger_joints_close_with_positive_angles(hand, side):
    _, joints, _ = _urdf(URDF / f"grabette_{hand}" / "robot.urdf")
    for j in names.joints(side):
        lim = joints[j].find("limit")
        assert joints[j].get("type") == "revolute"
        assert (float(lim.get("lower")), float(lim.get("upper"))) == pytest.approx((0, math.pi / 2), abs=1e-4)
    spec = importlib.util.spec_from_file_location("model_snapshot", PKG / "tests/reference/model_snapshot.py")
    snap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snap)

    def gap(q):
        fk = snap.urdf_fk(URDF / f"grabette_{hand}" / "robot.urdf", q)
        a, b = (fk[t][:3, 3] for t in (names.frame(side, "thumb_tip"), names.frame(side, "finger_tip")))
        return float(((a - b) ** 2).sum() ** 0.5)
    assert gap((0.0, 0.0)) == pytest.approx(0.15281, abs=1e-4)  # fully open
    assert gap((0.5, 0.0)) < gap((0.0, 0.0))
    assert gap((0.0, 0.5)) < gap((0.0, 0.0))


@pytest.mark.parametrize("hand,side", HANDS)
def test_mjcf_names_are_exactly_the_registry(hand, side):
    root = ET.parse(URDF / f"grabette_{hand}" / "robot.xml").getroot()
    bodies = [b.get("name") for b in root.iter("body")]
    assert sorted(bodies) == sorted(names.links(side))
    assert {s.get("name") for s in root.iter("site")} == set(names.frames(side))
    # (<default> classes also hold unnamed <joint> elements: look in the tree only)
    assert {j.get("name") for j in root.find("worldbody").iter("joint")} == set(names.joints(side))
    # Exactly one free joint, on the root body.
    free = [b.get("name") for b in root.iter("body") if b.find("freejoint") is not None]
    assert free == [names.root_link(side)]
    assert {a.get("joint") for a in root.find("actuator").iter("position")} == set(names.joints(side))


def _model_names() -> set[str]:
    out = set(names.RETIRED_NAMES)
    for s in names.SIDES:
        out |= {*names.links(s), *names.frames(s), *names.frame_joints(s), *names.joints(s)}
    return out


# Files allowed to spell model names. names.py is the registry itself.
ALLOWLIST = {PKG / "grabette" / "names.py"}


def test_no_model_name_literals_outside_the_registry():
    pattern = re.compile(r"""["'](%s)["']""" % "|".join(sorted(map(re.escape, _model_names()))))
    files = [*(PKG / "grabette").rglob("*.py"), *(PKG / "scripts").rglob("*.py"),
             PKG / "main.py", PKG / "grabette" / "app" / "viewer.html"]
    hits = []
    for f in files:
        if f in ALLOWLIST:
            continue
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{f.relative_to(PKG)}:{n}: {line.strip()}")
    assert not hits, "model names must come from grabette.names:\n" + "\n".join(hits)


def test_registry_basics():
    assert names.side_of("right") == "r" and names.side_of("left") == "l"
    assert names.frame_joint("l", "dcam_left") == "l_dcam_left_frame"
    with pytest.raises(ValueError):
        names.side_of("r")
    with pytest.raises(ValueError):
        names.frame("r", "oak_l")


@pytest.mark.parametrize("hand,side", HANDS)
@pytest.mark.parametrize("variant", ["", "_viewer"])
def test_dcam_frames_are_at_the_measured_depth(hand, side, variant):
    """#42 D1, corrected 2026-12-10: the dcam eyes were moved 4.790 mm back along
    their own optical axis (grabette-policy dcam_depth.py), once: each eye frame
    carries exactly one `dcam_depth.py:` marker, in the URDF and the MJCF, and
    sits 4.790 mm behind its 2026-12-03 CAD position along the grip's -y (the
    eyes look along the grip's +y). A raw Onshape re-export fails here."""
    d = URDF / f"grabette_{hand}{variant}"
    files = [d / "robot.urdf"] + ([d / "robot.xml"] if not variant else [])
    for f in files:
        assert f.read_text().count("dcam_depth.py:") == 2, f
    _, joints, _ = _urdf(d / "robot.urdf")
    for base in ("dcam_left", "dcam_right"):
        y = float(joints[names.frame_joint(side, base)].find("origin").get("xyz").split()[1])
        assert y == pytest.approx(-0.0238721 - 0.004790, abs=1e-9)
