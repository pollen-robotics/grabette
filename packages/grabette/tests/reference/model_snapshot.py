"""Snapshot of the Grabette models, name-agnostic, for before/after comparisons.

Records, for each hand (grabette_right, grabette_left):
  - every URDF link pose in the root link, at a few finger angles (URDF FK);
  - every MJCF body/site pose in the root body, at the same angles (MuJoCo FK);
  - the thumb_tip <-> finger_tip gap per angle (tells which sign closes);
  - the frames.json payload `hardware/frames.py` writes for that URDF.

Finger joints are found by role (name ends with "proximal" / "distal"), so the
script reads both the old unprefixed models and the side-prefixed ones.

Usage (any python with numpy + mujoco; frames.py is loaded by file path):
    python tests/reference/model_snapshot.py <packages/grabette dir> <out.json>
"""
from __future__ import annotations

import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# (proximal, distal) finger angles, radians, in each model's OWN joint convention.
Q = [(0.0, 0.0), (0.5, 0.3), (1.2, 1.0), (0.3, 1.5)]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _role(name: str) -> str | None:
    for r in ("proximal", "distal"):
        if name.endswith(r):
            return r
    return None


def urdf_fk(urdf: Path, q) -> dict:
    root = ET.parse(urdf).getroot()
    joints = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        T = np.eye(4)
        T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        ax = j.find("axis")
        joints[j.find("child").get("link")] = (
            j.find("parent").get("link"), T, j.get("type"), j.get("name"),
            [float(v) for v in ax.get("xyz").split()] if ax is not None else None)
    angle = {"proximal": q[0], "distal": q[1]}
    out = {}
    for link in [lk.get("name") for lk in root.findall("link")]:
        T, cur = np.eye(4), link
        while cur in joints:
            parent, Tj, typ, jname, axis = joints[cur]
            M = Tj.copy()
            if typ == "revolute":
                R = np.eye(4)
                R[:3, :3] = _axis_angle(axis, angle[_role(jname)])
                M = M @ R
            T = M @ T
            cur = parent
        out[link] = T
    return out


def mjcf_fk(xml: Path, q) -> dict:
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    for i in range(m.njnt):
        r = _role(m.joint(i).name)
        if r is not None:
            d.qpos[m.jnt_qposadr[i]] = {"proximal": q[0], "distal": q[1]}[r]
    mujoco.mj_kinematics(m, d)
    root = 1  # first body under the world: the free-floating grip

    def T(pos, mat):
        M = np.eye(4)
        M[:3, :3] = np.asarray(mat).reshape(3, 3)
        M[:3, 3] = pos
        return M
    Troot_inv = np.linalg.inv(T(d.xpos[root], d.xmat[root]))
    out = {}
    for i in range(1, m.nbody):
        out["body:" + m.body(i).name] = Troot_inv @ T(d.xpos[i], d.xmat[i])
    for i in range(m.nsite):
        out["site:" + m.site(i).name] = Troot_inv @ T(d.site_xpos[i], d.site_xmat[i])
    out["_meta"] = {"nbody": int(m.nbody), "njnt": int(m.njnt), "nsite": int(m.nsite),
                    "free_joints": [m.joint(i).name for i in range(m.njnt)
                                    if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE],
                    "joint_ranges": {m.joint(i).name: m.jnt_range[i].tolist()
                                     for i in range(m.njnt) if _role(m.joint(i).name)},
                    "body_mass": {m.body(i).name: float(m.body_mass[i]) for i in range(1, m.nbody)}}
    return out


def _tip_gap(poses: dict) -> float:
    tips = {k: v for k, v in poses.items() if k.endswith(("thumb_tip", "finger_tip"))}
    (_, a), (_, b) = sorted(tips.items())
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]))


def _ser(d: dict) -> dict:
    return {k: (np.round(v, 9).tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def main() -> None:
    pkg, out = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(pkg))  # frames.py imports grabette.names (since the side prefixes)
    spec = importlib.util.spec_from_file_location("frames", pkg / "grabette/hardware/frames.py")
    frames = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frames)
    snap = {}
    for hand in ("right", "left"):
        d = pkg / "urdf" / f"grabette_{hand}"
        h = {"urdf": {}, "mjcf": {}, "gap_urdf": {}, "gap_mjcf": {}}
        for q in Q:
            key = f"{q[0]},{q[1]}"
            u = urdf_fk(d / "robot.urdf", q)
            mj = mjcf_fk(d / "robot.xml", q)
            h["mjcf_meta"] = mj.pop("_meta")
            h["urdf"][key], h["mjcf"][key] = _ser(u), _ser(mj)
            h["gap_urdf"][key] = _tip_gap(u)
            h["gap_mjcf"][key] = _tip_gap({k: v for k, v in mj.items() if k.startswith("site:")})
        try:  # build_frames_payload(urdf, hand) since the side prefixes
            h["frames_payload"] = frames.build_frames_payload(d / "robot.urdf", hand)
        except TypeError:  # older frames.py: build_frames_payload(urdf)
            h["frames_payload"] = frames.build_frames_payload(d / "robot.urdf")
        snap[hand] = h
    out.write_text(json.dumps(snap, indent=1, sort_keys=True))
    for hand, h in snap.items():
        print(hand, "tip gap (URDF) per q:", {k: round(v * 1e3, 2) for k, v in h["gap_urdf"].items()},
              "free joints:", h["mjcf_meta"]["free_joints"])


if __name__ == "__main__":
    main()
