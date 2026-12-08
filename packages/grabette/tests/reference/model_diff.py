"""Gate: compare model_snapshot_before.json (aruco-cube-frame models) with
model_snapshot_after.json (2026-12-03 side-prefixed export); every difference
must be an EXPECTED one, else exit 1.

Old -> new names (per side s): grip_<s> -> s_grip, proximal_bend_<s> ->
s_proximal_bend, distal_<s> -> s_distal, frame X -> s_X. Expected differences:
  - right hand: dcam_left/dcam_right swapped (the camera's own eyes), i.e. old
    dcam_left == new r_dcam_right and old dcam_right == new r_dcam_left, so
    old dcam_left vs new r_dcam_left moves by the 18 mm baseline along x;
  - frames.json payload: format 2 keys (read old ones via read_frames_payload);
    the aruco-cube-frame payload had no depth-camera frame (it still asked for
    oak_l), the new one has <s>_dcam_left/right and T_camera_in_dcam_left;
  - free joint renamed <s>_grip_freejoint; grip inertia rounding (1e-12).

Usage: python tests/reference/model_diff.py <packages/grabette dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOL_MM, TOL_DEG = 1e-6, 1e-6


def new_name(old: str, side: str, hand: str) -> str:
    kind, _, n = old.rpartition(":")
    pre = kind + ":" if kind else ""
    links = {f"grip_{side}": f"{side}_grip", f"proximal_bend_{side}": f"{side}_proximal_bend",
             f"distal_{side}": f"{side}_distal"}
    if n in links:
        return pre + links[n]
    if hand == "right" and n in ("dcam_left", "dcam_right"):  # the eye swap
        n = {"dcam_left": "dcam_right", "dcam_right": "dcam_left"}[n]
    return f"{pre}{side}_{n}"


def dpose(a, b):
    a, b = np.asarray(a), np.asarray(b)
    dt = np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1e3
    # atan2 form: arccos of the trace loses half the digits near 0 (the
    # snapshots are rounded to 1e-9).
    R = a[:3, :3].T @ b[:3, :3]
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return dt, np.degrees(np.arctan2(s, (np.trace(R) - 1) / 2))


def main() -> int:
    pkg = Path(sys.argv[1])
    ref = pkg / "tests" / "reference"
    before = json.loads((ref / "model_snapshot_before.json").read_text())
    after = json.loads((ref / "model_snapshot_after.json").read_text())
    sys.path.insert(0, str(pkg))
    from grabette.hardware.frames import read_frames_payload

    bad = []
    for hand, side in (("right", "r"), ("left", "l")):
        b, a = before[hand], after[hand]
        for model in ("urdf", "mjcf"):
            worst = (0.0, 0.0, "")
            for q, poses in b[model].items():
                mapped = {new_name(k, side, hand): v for k, v in poses.items()}
                if set(mapped) != set(a[model][q]):
                    bad.append(f"{hand} {model} q={q}: name sets differ "
                               f"{sorted(set(mapped) ^ set(a[model][q]))}")
                    continue
                for k, v in mapped.items():
                    dt, dr = dpose(v, a[model][q][k])
                    if dt > worst[0] or dr > worst[1]:
                        worst = (max(dt, worst[0]), max(dr, worst[1]), k)
                    if dt > TOL_MM or dr > TOL_DEG:
                        bad.append(f"{hand} {model} q={q} {k}: {dt:.6f} mm {dr:.6f} deg")
            print(f"{hand} {model}: every frame/body, 4 finger angles, after the name map"
                  f"{' + eye swap' if hand == 'right' else ''}: max {worst[0]:.2e} mm / {worst[1]:.2e} deg")
            if hand == "right":  # the swap itself, as a raw same-label comparison
                pre = "site:" if model == "mjcf" else ""
                for q in b[model]:
                    dt, dr = dpose(b[model][q][pre + "dcam_left"], a[model][q][pre + "r_dcam_left"])
                    print(f"  right {model} q={q}: old dcam_left -> new r_dcam_left (same label): "
                          f"{dt:.3f} mm, {dr:.3f} deg = the eye swap")
        for key in ("gap_urdf", "gap_mjcf"):
            d = max(abs(b[key][q] - a[key][q]) for q in b[key]) * 1e3
            print(f"{hand} {key} (thumb_tip-finger_tip, positive q closes): max diff {d:.2e} mm")
            if d > TOL_MM:
                bad.append(f"{hand} {key}: {d} mm")
        mb, ma = b["mjcf_meta"], a["mjcf_meta"]
        for k in ("nbody", "njnt", "nsite"):
            if mb[k] != ma[k]:
                bad.append(f"{hand} mjcf {k}: {mb[k]} -> {ma[k]}")
        rng = {new_name(k, side, hand): v for k, v in mb["joint_ranges"].items()}
        if rng != ma["joint_ranges"]:
            bad.append(f"{hand} joint ranges {rng} -> {ma['joint_ranges']}")
        mass = max(abs(v - ma["body_mass"][new_name(k, side, hand)]) for k, v in mb["body_mass"].items())
        print(f"{hand} mjcf: free joints {mb['free_joints']} -> {ma['free_joints']}, "
              f"ranges same, max body mass diff {mass:.1e} kg")
        if mass > 1e-9:
            bad.append(f"{hand} mass diff {mass}")
        # frames.json: old payload read through the format-1 reader vs the new one.
        old = read_frames_payload(b["frames_payload"])
        new = a["frames_payload"]
        # (format-1 dcam entries are None by design: OAK frames stay under legacy_oak)
        common = {k for k, v in old["frames_in_parent"].items() if v is not None} & set(new["frames_in_parent"])
        for k in common:
            dt, dr = dpose(old["frames_in_parent"][k], new["frames_in_parent"][k])
            if dt > TOL_MM or dr > TOL_DEG:
                bad.append(f"{hand} frames.json {k}: {dt} mm {dr} deg")
        print(f"{hand} frames.json: old keys {sorted(b['frames_payload'].get('frames_in_grip_r', {}))} "
              f"T_camera_in_oak_l={'set' if b['frames_payload'].get('T_camera_in_oak_l') else None}; "
              f"new keys {sorted(new['frames_in_parent'])}; common frames identical: "
              f"{sorted(common)}; added {sorted(set(new['frames_in_parent']) - common)}")
    if bad:
        print("UNEXPLAINED DIFFERENCES:\n  " + "\n  ".join(bad))
        return 1
    print("PASS: every difference is the name map, the right-hand eye swap, or the frames.json format")
    return 0


if __name__ == "__main__":
    sys.exit(main())
