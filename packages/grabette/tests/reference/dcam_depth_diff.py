"""Gate for the dcam depth move (#42 D1, corrected 2026-12-10): compare
model_snapshot_after.json (2026-12-03 export) with model_snapshot_dcam_4p79.json
(2026-12-10-dcam-depth export). Exit 1 on any unexpected difference.
(model_snapshot_d1.json is the record of D1, 2026-12-07-dcam-depth, 13.240 mm.)

Expected, and nothing else: every `<s>_dcam_left` / `<s>_dcam_right` frame (URDF
link, MJCF site) of both hands, at every finger angle, moves by EXACTLY
-4.790 mm along its own z (old^-1 . new = Trans(0, 0, -0.004790), no
rotation); in the frames.json payload the same two frames move the same way
and T_camera_in_dcam_left = Trans(0, 0, +0.004790) . old. The rest (other
frames, bodies, tip gaps, masses, ranges, names) is identical.

Usage: python tests/reference/dcam_depth_diff.py <packages/grabette dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DEPTH = 0.004790
TOL = 2e-9       # snapshots are rounded to 1e-9


def _trans(z):
    T = np.eye(4)
    T[2, 3] = z
    return T


def _is_dcam(name: str) -> bool:
    return name.rsplit(":", 1)[-1].endswith(("_dcam_left", "_dcam_right"))


def main() -> int:
    ref = Path(sys.argv[1]) / "tests" / "reference"
    a = json.loads((ref / "model_snapshot_after.json").read_text())
    b = json.loads((ref / "model_snapshot_dcam_4p79.json").read_text())
    bad, moved = [], 0
    for hand in ("right", "left"):
        A, B = a[hand], b[hand]
        for k in ("gap_urdf", "gap_mjcf", "mjcf_meta"):
            if A[k] != B[k]:
                bad.append(f"{hand} {k} differs")
        for kind in ("urdf", "mjcf"):
            for q in A[kind]:
                if set(A[kind][q]) != set(B[kind][q]):
                    bad.append(f"{hand} {kind} {q}: names differ")
                for n, Ta in A[kind][q].items():
                    Ta, Tb = np.array(Ta), np.array(B[kind][q][n])
                    want = Ta @ _trans(-DEPTH) if _is_dcam(n) else Ta
                    err = np.abs(Tb - want).max()
                    if err > TOL:
                        bad.append(f"{hand} {kind} {q} {n}: {err:.2e}")
                    moved += _is_dcam(n)
        pa, pb = A["frames_payload"], B["frames_payload"]
        if {k: v for k, v in pa.items() if k not in ("frames_in_parent", "T_camera_in_dcam_left")} != \
           {k: v for k, v in pb.items() if k not in ("frames_in_parent", "T_camera_in_dcam_left")}:
            bad.append(f"{hand} payload metadata differs")
        for n, Ta in pa["frames_in_parent"].items():
            Ta, Tb = np.array(Ta), np.array(pb["frames_in_parent"][n])
            want = Ta @ _trans(-DEPTH) if _is_dcam(n) else Ta
            if np.abs(Tb - want).max() > TOL:
                bad.append(f"{hand} payload {n}")
        want = _trans(DEPTH) @ np.array(pa["T_camera_in_dcam_left"])
        if np.abs(np.array(pb["T_camera_in_dcam_left"]) - want).max() > TOL:
            bad.append(f"{hand} payload T_camera_in_dcam_left")
    print(f"dcam poses moved by exactly -{DEPTH * 1e3:.3f} mm along own z: {moved} "
          f"(2 hands x 2 eyes x 4 q x URDF+MJCF); everything else identical")
    for x in bad:
        print("UNEXPECTED:", x)
    print("PASS" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
