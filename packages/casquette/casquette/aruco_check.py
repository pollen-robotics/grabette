"""ArUco tracking check: does the casquette see the grabettes' cubes?

The bimanual post-processing places the two grabettes in one frame (and fills
their SLAM gaps) from the ArUco cubes the casquette films. When the casquette is
badly framed (cap too high, camera tilted up, a hand working outside the field
of view), the cubes are rarely seen and the whole dataset is only found to be
unusable for that once it has been built. This check lets the operator rehearse
the task for a few seconds WITHOUT recording, and tells them, per cube, whether
it is seen often enough.

It runs between takes, on the live camera (never during a capture). Detection
runs in a child process (`python -m casquette.aruco_check`) for two reasons:

  * memory — the daemon does not import OpenCV otherwise, and on the 512 MB Pi
    Zero 2W a few tens of MB more resident memory is what tipped the device into
    swap and wedged the CSI camera (see casquette.fleet.auth). The child exits at
    the end of the check and gives its memory back;
  * the GIL — a long detection in the daemon would hold the GIL against
    picamera2's buffer-recycling thread (the same camera wedge).

The daemon only grabs frames and streams them (one channel, uint8) to the
child, which answers with the cubes it saw. The cube / id scheme mirrors
grabette-postprocess's aruco_cube.cube_board: DICT_4X4_50, cube b owns ids
5b..5b+4, left = block 0, right = block 1; and the same minimum marker size as
the offline tracker (25 px at full resolution), so "seen" here means "usable"
there.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import struct
import sys
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional, Protocol

logger = logging.getLogger(__name__)

# --- cube scheme (mirror of grabette_postprocess.aruco_cube.cube_board) -------
DICT_NAME = "DICT_4X4_50"
BLOCK_SIZE = 5
CUBES = {"L": 0, "R": 1}          # cube key -> id block
MIN_SIDE_PX = 25.0                # offline tracker's min_side_px (full resolution)

# --- verdict thresholds -------------------------------------------------------
# Calibrated on glannuzel/open-grey-bottle-casquette-raw (detection at ~5 Hz,
# same filter as above). Session of 2026-11-25, well framed: worst usable takes
# are L 0.59 / 2.6 s and R 0.42 / 4.8 s (seen ratio / longest gap), and the two
# takes whose left cube was lost (L 0.10 and 0.00) fail. Session of 2026-11-26,
# badly framed: the left cube is never seen in 49 of 50 takes; all 50 fail.
MIN_SEEN_RATIO = 0.35             # share of analysed frames where the cube is seen
MAX_GAP_S = 6.0                   # longest stretch without seeing the cube

# --- check timing -------------------------------------------------------------
DEFAULT_DURATION_S = 20.0
MIN_DURATION_S = 5.0
MAX_DURATION_S = 60.0
# Detection runs, uncounted, while the operator gets in position: until go()
# (the fleet page's countdown ends) or at most warmup_s, should no go ever come.
MAX_WARMUP_S = 30.0
MAX_RATE_HZ = 5.0                 # cap; on a Pi Zero 2W detection is the real pace
# The child imports OpenCV before its first answer (seconds on a Pi Zero 2W).
FIRST_ANSWER_TIMEOUT_S = 30.0
ANSWER_TIMEOUT_S = 5.0
# A check that analysed fewer frames than this has no verdict.
MIN_FRAMES = 10


def cube_of(marker_id: int) -> Optional[str]:
    """Which cube ("L"/"R") a marker id belongs to, or None for any other id."""
    block = int(marker_id) // BLOCK_SIZE
    for key, b in CUBES.items():
        if b == block:
            return key
    return None


def side_px(corners) -> float:
    """Mean side length (px) of a marker's 4 corners."""
    pts = [(float(x), float(y)) for x, y in corners]
    total = 0.0
    for i in range(4):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % 4]
        total += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    return total / 4.0


class CubeDetector:
    """OpenCV ArUco detection reduced to "which cubes are in this frame".

    Imports cv2 on construction: build it in the child process only (see module
    docstring). No corner refinement — only presence is needed here.
    """

    def __init__(self, min_side_px: float = MIN_SIDE_PX) -> None:
        import cv2

        self._detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME)),
            cv2.aruco.DetectorParameters(),
        )
        self.min_side_px = min_side_px

    def detect(self, gray) -> set[str]:
        corners, ids, _ = self._detector.detectMarkers(gray)
        seen: set[str] = set()
        if ids is None:
            return seen
        for c, mid in zip(corners, ids.flatten()):
            cube = cube_of(int(mid))
            if cube is not None and side_px(c.reshape(4, 2)) >= self.min_side_px:
                seen.add(cube)
        return seen


# --- statistics ---------------------------------------------------------------

@dataclass
class _CubeStats:
    seen_frames: int = 0
    seen_seconds: set = field(default_factory=set)   # whole seconds with a sighting
    first_t: Optional[float] = None   # time of the first frame, for gaps from the start
    last_seen_t: Optional[float] = None
    longest_gap_s: float = 0.0


@dataclass
class CheckStats:
    """Per-cube visibility over a check. Times are seconds from the check start."""

    frames: int = 0
    start_t: Optional[float] = None
    last_t: Optional[float] = None
    cubes: dict[str, _CubeStats] = field(
        default_factory=lambda: {k: _CubeStats() for k in CUBES})

    def add(self, t: float, seen: set[str]) -> None:
        if self.start_t is None:
            self.start_t = t
        self.frames += 1
        self.last_t = t
        for key, s in self.cubes.items():
            if key in seen:
                ref = s.last_seen_t if s.last_seen_t is not None else self.start_t
                s.longest_gap_s = max(s.longest_gap_s, t - ref)
                s.seen_frames += 1
                s.seen_seconds.add(int(t))
                s.last_seen_t = t

    def _gap(self, s: _CubeStats) -> float:
        """Longest gap so far, the still-open one (since last sighting) included."""
        if self.last_t is None:
            return 0.0
        ref = s.last_seen_t if s.last_seen_t is not None else self.start_t
        return max(s.longest_gap_s, self.last_t - ref)

    @property
    def duration_s(self) -> float:
        if self.start_t is None or self.last_t is None:
            return 0.0
        return self.last_t - self.start_t

    def summary(self) -> dict:
        """JSON-able result. verdict: "ok" | "bad" | "inconclusive"."""
        cubes = {}
        n_seconds = int(self.last_t) + 1 if self.last_t is not None else 0
        for key, s in self.cubes.items():
            ratio = s.seen_frames / self.frames if self.frames else 0.0
            gap = self._gap(s)
            cubes[key] = {
                "seen_ratio": round(ratio, 3),
                "longest_gap_s": round(gap, 2),
                "ok": ratio >= MIN_SEEN_RATIO and gap <= MAX_GAP_S,
                # One char per second of the check: "1" seen in it, "0" not.
                "timeline": "".join("1" if i in s.seen_seconds else "0" for i in range(n_seconds)),
            }
        if self.frames < MIN_FRAMES:
            verdict = "inconclusive"
        else:
            verdict = "ok" if all(c["ok"] for c in cubes.values()) else "bad"
        return {
            "verdict": verdict,
            "frames": self.frames,
            "duration_s": round(self.duration_s, 2),
            "cubes": cubes,
            "thresholds": {"min_seen_ratio": MIN_SEEN_RATIO, "max_gap_s": MAX_GAP_S},
        }

    def progress(self) -> dict:
        """Compact live state for the heartbeat: per cube [seen ratio, s since seen],
        and the verdict thresholds ("th": [min seen ratio, max gap s])."""
        out: dict = {"n": self.frames, "t": round(self.duration_s, 1),
                     "th": [MIN_SEEN_RATIO, MAX_GAP_S]}
        for key, s in self.cubes.items():
            ratio = s.seen_frames / self.frames if self.frames else 0.0
            if s.last_seen_t is None or self.last_t is None:
                ago = None
            else:
                ago = round(self.last_t - s.last_seen_t, 1)
            out[key] = [round(ratio, 2), ago]
        return out


# --- child process protocol ---------------------------------------------------
# stdin, per frame: struct "<II" (height, width) then height*width uint8 bytes.
# stdout: one line per frame, the cubes seen comma-separated ("L,R", "R", "").
# EOF on stdin ends the child.
_HEADER = struct.Struct("<II")


def _child_main() -> None:
    detector = CubeDetector()
    import numpy as np

    stdin, stdout = sys.stdin.buffer, sys.stdout
    while True:
        head = stdin.read(_HEADER.size)
        if len(head) < _HEADER.size:
            return
        h, w = _HEADER.unpack(head)
        buf = stdin.read(h * w)
        if len(buf) < h * w:
            return
        seen = detector.detect(np.frombuffer(buf, np.uint8).reshape(h, w))
        stdout.write(",".join(sorted(seen)) + "\n")
        stdout.flush()


class Detector(Protocol):
    async def detect(self, gray) -> set[str]: ...
    async def close(self) -> None: ...


class ChildDetector:
    """Async client of the detection child process."""

    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self._proc = proc
        self._answered = False

    @classmethod
    async def start(cls) -> "ChildDetector":
        proc = await asyncio.create_subprocess_exec(
            # -P: don't put the service's working directory first on sys.path,
            # so a stray cv2.py / numpy.py there can never shadow the real one.
            sys.executable, "-P", "-m", "casquette.aruco_check",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        return cls(proc)

    async def detect(self, gray) -> set[str]:
        h, w = gray.shape
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(_HEADER.pack(h, w))
        self._proc.stdin.write(gray.tobytes())
        await self._proc.stdin.drain()
        timeout = ANSWER_TIMEOUT_S if self._answered else FIRST_ANSWER_TIMEOUT_S
        line = await asyncio.wait_for(self._proc.stdout.readline(), timeout)
        if not line:
            raise RuntimeError(f"ArUco detector exited (code {self._proc.returncode})")
        self._answered = True
        return {c for c in line.decode().strip().split(",") if c}

    async def close(self) -> None:
        proc = self._proc
        if proc.returncode is not None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            await asyncio.wait_for(proc.wait(), 5.0)
        except (asyncio.TimeoutError, OSError):
            proc.kill()
            await proc.wait()


# --- the check ----------------------------------------------------------------

class ArucoCheck:
    """One check run. `progress()` is safe to call from the heartbeat at any time."""

    def __init__(self) -> None:
        self.stats = CheckStats()
        self._stop = asyncio.Event()
        self._go = asyncio.Event()
        self._loading = False   # until the detector's first answer
        self._warmup_left: Optional[float] = None
        self._warm_seen: dict[str, float] = {}
        self._warm_now = 0.0

    def stop(self) -> None:
        self._stop.set()

    def go(self) -> None:
        """End the warm-up: count from the next frame."""
        self._go.set()

    def progress(self) -> dict:
        if self._loading:
            return {"running": True, "loading": True}
        if self._warmup_left is not None:
            seen = {k: ([0.0, round(self._warm_now - self._warm_seen[k], 1)]
                        if k in self._warm_seen else [0.0, None]) for k in CUBES}
            return {"running": True, "warmup": round(self._warmup_left, 1), "n": 0, "t": 0.0,
                    "th": [MIN_SEEN_RATIO, MAX_GAP_S], **seen}
        return {"running": True, **self.stats.progress()}

    async def run(
        self,
        grab_frame: Callable[[], object],
        duration_s: float = DEFAULT_DURATION_S,
        detector_factory: Optional[Callable[[], Awaitable[Detector]]] = None,
        max_rate_hz: float = MAX_RATE_HZ,
        warmup_s: float = 0.0,
    ) -> dict:
        """Analyse frames for `duration_s` (from the first analysed frame) or until
        stop(). `grab_frame` returns a 2-D uint8 array, or None when the camera is
        unavailable (e.g. a capture started) — that ends the check early.
        The first `warmup_s` (from the first analysed frame) are not counted."""
        duration_s, warmup_s = float(duration_s), float(warmup_s)
        # NaN slips through min/max (max(nan, 5) is nan) and `t >= nan` is never
        # true: the check would never end. inf is clamped like any large value.
        if math.isnan(duration_s) or math.isnan(warmup_s):
            raise ValueError("duration_s and warmup_s must be numbers")
        duration_s = min(max(duration_s, MIN_DURATION_S), MAX_DURATION_S)
        warmup_s = min(max(warmup_s, 0.0), MAX_WARMUP_S)
        warm_t0: Optional[float] = None
        self._loading = True
        period = 1.0 / max_rate_hz
        detector = await (detector_factory or ChildDetector.start)()
        stopped_by = "duration"
        t0: Optional[float] = None
        try:
            while not self._stop.is_set():
                tick = time.monotonic()
                gray = await asyncio.to_thread(grab_frame)
                if gray is None:
                    stopped_by = "camera_unavailable"
                    break
                t_frame = time.monotonic()
                seen = await self._detect_or_stop(detector, gray)
                if seen is None:
                    stopped_by = "stopped"
                    break
                self._loading = False
                if warmup_s > 0 and t0 is None:
                    warm_t0 = warm_t0 if warm_t0 is not None else t_frame
                    if t_frame - warm_t0 < warmup_s and not self._go.is_set():
                        self._warm_now = t_frame
                        for k in seen:
                            self._warm_seen[k] = t_frame
                        self._warmup_left = warmup_s - (t_frame - warm_t0)
                        await self._pace(tick, period)
                        continue
                    self._warmup_left = None
                if t0 is None:
                    t0 = t_frame
                self.stats.add(t_frame - t0, seen)
                if t_frame - t0 >= duration_s:
                    break
                await self._pace(tick, period)
            else:
                stopped_by = "stopped"
        finally:
            self._loading = False
            self._warmup_left = None
            await detector.close()
        result = self.stats.summary()
        result["stopped_by"] = stopped_by
        logger.info("ArUco check: %s", json.dumps(result))
        return result

    async def _detect_or_stop(self, detector: Detector, gray) -> Optional[set[str]]:
        """detector.detect(gray), or None as soon as stop() is called — notably
        while the child is still importing OpenCV (up to FIRST_ANSWER_TIMEOUT_S),
        where waiting for its answer would ignore the stop for that long. The
        detector is closed right after a stop, so an abandoned exchange is never
        resumed."""
        detect = asyncio.ensure_future(detector.detect(gray))
        stop = asyncio.ensure_future(self._stop.wait())
        try:
            await asyncio.wait({detect, stop}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop.cancel()
        if detect.done():
            return detect.result()
        detect.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await detect
        return None

    async def _pace(self, tick: float, period: float) -> None:
        wait = period - (time.monotonic() - tick)
        if wait > 0:
            try:
                await asyncio.wait_for(self._stop.wait(), wait)
            except asyncio.TimeoutError:
                pass


if __name__ == "__main__":
    _child_main()
