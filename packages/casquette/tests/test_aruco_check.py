"""ArUco tracking check: rehearse the task without recording, and learn whether
the casquette sees both grabette cubes often enough.

What went wrong: the casquette was framed so that it never saw the left cube, and
that was only discovered once the dataset was built — every take of the session
was unusable for the bimanual merge.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from aiohttp import web

import casquette.app.main as main_mod
import casquette.aruco_check as ac
import casquette.fleet.relay_client as relay_mod
from casquette.app.main import _handle_relay_command
from casquette.backend.mock import MockBackend


# --- cube scheme and statistics -------------------------------------------------

def test_marker_ids_map_to_the_cubes_of_the_postprocess():
    assert [ac.cube_of(i) for i in (0, 4, 5, 9, 10, 49)] == ["L", "L", "R", "R", None, None]


def test_side_px_is_the_mean_side_length():
    assert ac.side_px([(0, 0), (30, 0), (30, 30), (0, 30)]) == pytest.approx(30.0)


def _stats(seq, dt=0.2):
    st = ac.CheckStats()
    for i, seen in enumerate(seq):
        st.add(i * dt, set(seen))
    return st


def test_a_well_framed_rehearsal_is_ok():
    s = _stats(["LR", "L", "LR", "R"] * 10).summary()
    assert s["verdict"] == "ok"
    assert s["cubes"]["L"]["seen_ratio"] == 0.75 and s["cubes"]["R"]["seen_ratio"] == 0.75


def test_a_cube_never_seen_fails_with_the_whole_check_as_its_gap():
    s = _stats(["R"] * 40).summary()
    assert s["verdict"] == "bad"
    assert s["cubes"]["L"] == {"seen_ratio": 0.0, "longest_gap_s": 7.8, "ok": False,
                               "timeline": "00000000"}
    assert s["cubes"]["R"]["ok"]


def test_a_cube_seen_often_but_lost_for_a_long_stretch_fails():
    # seen 60 % of the time, but missing for the 8 s in the middle
    seq = ["LR"] * 30 + ["R"] * 40 + ["LR"] * 30
    s = _stats(seq).summary()
    assert s["cubes"]["L"]["seen_ratio"] == 0.6
    assert s["cubes"]["L"]["longest_gap_s"] == pytest.approx(8.2, abs=0.01)
    assert s["verdict"] == "bad"


def test_the_gap_still_open_at_the_end_counts():
    s = _stats(["LR"] * 20 + ["R"] * 35).summary()
    assert s["cubes"]["L"]["longest_gap_s"] == pytest.approx(7.0, abs=0.01)
    assert not s["cubes"]["L"]["ok"]


def test_the_timeline_says_which_seconds_the_cube_was_seen():
    # 0.2 s frames: L seen during 0-1.8 s, lost 2-4.8 s, seen again from 5 s
    s = _stats(["LR"] * 10 + ["R"] * 15 + ["LR"] * 10).summary()
    assert s["cubes"]["L"]["timeline"] == "1100011"
    assert s["cubes"]["R"]["timeline"] == "1111111"


def test_too_few_frames_gives_no_verdict():
    assert _stats(["LR"] * 3).summary()["verdict"] == "inconclusive"


def test_progress_gives_ratio_and_seconds_since_seen():
    p = _stats(["LR", "R", "R"]).progress()
    assert p["n"] == 3 and p["L"] == [0.33, 0.4] and p["R"] == [1.0, 0.0]
    assert ac.CheckStats().progress()["L"] == [0.0, None]


# --- detection, in the child process --------------------------------------------

def _scene(markers: dict[int, int]) -> np.ndarray:
    """A white image holding the given markers {id: side px} side by side."""
    import cv2
    adict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ac.DICT_NAME))
    img = np.full((400, 600), 255, np.uint8)
    x = 40
    for mid, side in markers.items():
        img[100:100 + side, x:x + side] = cv2.aruco.generateImageMarker(adict, mid, side)
        x += side + 60
    return img


async def test_the_child_process_reports_the_cubes_in_view_large_enough():
    det = await ac.ChildDetector.start()
    try:
        assert await det.detect(_scene({2: 120, 7: 120})) == {"L", "R"}
        assert await det.detect(_scene({6: 120, 20: 120})) == {"R"}   # 20: not a cube
        assert await det.detect(_scene({0: 18})) == set()              # below MIN_SIDE_PX
        assert await det.detect(np.full((400, 600), 255, np.uint8)) == set()
    finally:
        await det.close()
    assert det._proc.returncode == 0


# --- one check run ----------------------------------------------------------------

class _FakeDetector:
    """Detects from the frame itself: frame value 1 = L, 2 = R, 3 = both."""

    def __init__(self):
        self.closed = False

    async def detect(self, gray):
        v = int(gray[0, 0])
        return {k for k, bit in (("L", 1), ("R", 2)) if v & bit}

    async def close(self):
        self.closed = True


@pytest.fixture
def fast_check(monkeypatch):
    """Short checks, and the fake detector in place of the child process."""
    monkeypatch.setattr(ac, "MIN_DURATION_S", 0.0)
    monkeypatch.setattr(ac, "MIN_FRAMES", 3)
    dets: list[_FakeDetector] = []

    async def start():
        dets.append(_FakeDetector())
        return dets[-1]

    monkeypatch.setattr(ac.ChildDetector, "start", staticmethod(start))
    return dets


def _frame(v):
    return np.full((4, 4), v, np.uint8)


async def test_a_check_runs_for_its_duration_and_closes_the_detector(fast_check):
    res = await ac.ArucoCheck().run(lambda: _frame(3), duration_s=0.3, max_rate_hz=50)
    assert res["verdict"] == "ok" and res["stopped_by"] == "duration"
    assert res["duration_s"] >= 0.3 and res["frames"] >= 3
    assert fast_check[0].closed


async def test_progress_says_loading_until_the_detector_answers(monkeypatch):
    gate = asyncio.Event()

    class Slow(_FakeDetector):
        async def detect(self, gray):
            await gate.wait()
            return await super().detect(gray)

    async def start():
        return Slow()

    monkeypatch.setattr(ac, "MIN_DURATION_S", 0.0)
    monkeypatch.setattr(ac.ChildDetector, "start", staticmethod(start))
    check = ac.ArucoCheck()
    run = asyncio.create_task(check.run(lambda: _frame(1), duration_s=0.1,
                                        max_rate_hz=50, warmup_s=0.1))
    await asyncio.sleep(0.05)
    assert check.progress() == {"running": True, "loading": True}
    gate.set()
    await run
    assert "loading" not in check.progress()


async def test_stop_works_while_the_detector_is_still_loading(monkeypatch):
    """The child can take FIRST_ANSWER_TIMEOUT_S to import OpenCV: a stop then
    must not wait for its first answer."""
    dets = []

    class Never(_FakeDetector):
        async def detect(self, gray):
            await asyncio.Event().wait()   # never answers

    async def start():
        dets.append(Never())
        return dets[-1]

    monkeypatch.setattr(ac.ChildDetector, "start", staticmethod(start))
    check = ac.ArucoCheck()
    run = asyncio.create_task(check.run(lambda: _frame(1), duration_s=30))
    await asyncio.sleep(0.05)
    assert check.progress() == {"running": True, "loading": True}
    check.stop()
    res = await asyncio.wait_for(run, 1)
    assert res["stopped_by"] == "stopped" and res["frames"] == 0
    assert dets[0].closed


@pytest.mark.parametrize("args", [{"duration_s": "nan"}, {"warmup_s": float("nan")}])
async def test_a_nan_duration_is_refused(daemon, fast_check, args):
    """NaN slips through the min/max clamp and would make a check that never ends."""
    res = await _handle_relay_command({"id": "c", "type": "aruco_check", "args": args})
    assert res["status"] == "error" and "invalid arguments" in res["message"]
    with pytest.raises(ValueError):
        await ac.ArucoCheck().run(lambda: _frame(1), **{k: float(v) for k, v in args.items()})


async def test_the_warmup_shows_what_is_seen_but_is_not_counted(fast_check):
    frames = iter([_frame(1)] * 1000)   # L only, always
    check = ac.ArucoCheck()
    run = asyncio.create_task(check.run(lambda: next(frames), duration_s=0.3,
                                        max_rate_hz=50, warmup_s=0.3))
    p = None
    for _ in range(100):
        p = check.progress()
        if p.get("warmup") is not None and p["L"][1] is not None:
            break
        await asyncio.sleep(0.01)
    assert p["warmup"] > 0 and p["n"] == 0
    assert p["L"][1] is not None and p["R"][1] is None
    res = await run
    assert "warmup" not in check.progress()
    assert res["duration_s"] < 0.45 and res["cubes"]["L"]["seen_ratio"] == 1.0


async def test_a_check_ends_when_the_camera_becomes_unavailable(fast_check):
    frames = iter([_frame(1)] * 5 + [None])
    res = await ac.ArucoCheck().run(lambda: next(frames), duration_s=10, max_rate_hz=100)
    assert res["stopped_by"] == "camera_unavailable" and res["frames"] == 5
    assert res["cubes"]["R"]["seen_ratio"] == 0.0
    assert fast_check[0].closed


# --- the fleet commands -------------------------------------------------------------

async def test_the_aruco_check_command_returns_the_verdict(daemon, fast_check, monkeypatch):
    monkeypatch.setattr(MockBackend, "get_frame_gray", lambda self: _frame(2))
    res = await _handle_relay_command(
        {"id": "c1", "type": "aruco_check", "args": {"duration_s": 0.3}})
    assert res["status"] == "ok"
    assert res["result"]["verdict"] == "bad"
    assert res["result"]["cubes"]["L"]["seen_ratio"] == 0.0
    assert main_mod.aruco_check_progress() is None   # cleared once done


async def test_progress_is_live_and_stop_ends_the_check_early(daemon, fast_check, monkeypatch):
    monkeypatch.setattr(MockBackend, "get_frame_gray", lambda self: _frame(3))
    run = asyncio.create_task(_handle_relay_command(
        {"id": "c1", "type": "aruco_check", "args": {"duration_s": 30}}))
    for _ in range(100):
        p = main_mod.aruco_check_progress()
        if p and p["n"] >= 2:
            break
        await asyncio.sleep(0.02)
    assert p["running"] and p["L"][0] == 1.0

    again = await _handle_relay_command({"id": "c2", "type": "aruco_check", "args": {}})
    assert again["status"] == "error" and "already running" in again["message"]

    assert await _handle_relay_command({"id": "c3", "type": "aruco_check_stop"}) == \
        {"status": "ok", "running": True}
    res = await asyncio.wait_for(run, 3)
    assert res["status"] == "ok" and res["result"]["stopped_by"] == "stopped"
    assert await _handle_relay_command({"id": "c4", "type": "aruco_check_stop"}) == \
        {"status": "ok", "running": False}


async def test_no_check_during_a_recording(daemon, tm, fast_check):
    ep_dir = tm.episode_dir("x")
    ep_dir.mkdir(parents=True)
    await daemon.backend.start_capture(ep_dir)
    try:
        res = await _handle_relay_command({"id": "c1", "type": "aruco_check", "args": {}})
    finally:
        await daemon.backend.stop_capture()
    assert res == {"status": "error", "message": "recording in progress"}
    assert fast_check == []


async def test_a_camera_that_gives_no_frame_is_an_error(daemon, fast_check, monkeypatch):
    monkeypatch.setattr(MockBackend, "get_frame_gray", lambda self: None)
    res = await _handle_relay_command({"id": "c1", "type": "aruco_check", "args": {}})
    assert res["status"] == "error" and "camera unavailable" in res["message"]


# --- the relay ---------------------------------------------------------------------

def test_stop_and_go_are_fast_path_commands():
    assert {"aruco_check_stop", "aruco_check_go"} <= relay_mod._FAST_PATH_TYPES


async def test_go_ends_the_warmup(daemon, fast_check, monkeypatch):
    monkeypatch.setattr(MockBackend, "get_frame_gray", lambda self: _frame(3))
    run = asyncio.create_task(_handle_relay_command(
        {"id": "c1", "type": "aruco_check", "args": {"duration_s": 0.3, "warmup_s": 30}}))
    for _ in range(100):
        p = main_mod.aruco_check_progress()
        if p and p.get("warmup") is not None:
            break
        await asyncio.sleep(0.02)
    assert p["warmup"] > 25
    assert await _handle_relay_command({"id": "c2", "type": "aruco_check_go"}) == \
        {"status": "ok", "running": True}
    res = await asyncio.wait_for(run, 3)
    assert res["status"] == "ok" and res["result"]["stopped_by"] == "duration"
    assert await _handle_relay_command({"id": "c3", "type": "aruco_check_go"}) == \
        {"status": "ok", "running": False}


async def test_the_heartbeat_carries_the_live_progress(monkeypatch):
    monkeypatch.setattr(relay_mod, "_HEARTBEAT_INTERVAL_S", 30.0)   # idle beats: never
    monkeypatch.setattr(relay_mod, "_HEARTBEAT_LIVE_INTERVAL_S", 0.05)
    beats: list[dict] = []
    got_beat = asyncio.Event()

    async def register(request):
        return web.json_response({"status": "ok"})

    async def poll(request):
        await asyncio.sleep(0.05)
        return web.json_response({"commands": []})

    async def heartbeat(request):
        beats.append(dict(request.query))
        got_beat.set()
        return web.json_response({"status": "ok"})

    app = web.Application()
    app.router.add_post("/api/devices/register", register)
    app.router.add_get("/api/devices/poll", poll)
    app.router.add_post("/api/devices/heartbeat", heartbeat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    progress = {"running": True, "n": 4, "t": 0.6, "L": [0.5, 0.2], "R": [1.0, 0.0]}
    client = relay_mod.RelayClient(
        f"http://127.0.0.1:{port}", lambda: "tok", "casquette-1",
        aruco_check_provider=lambda: progress,
    )

    async def handler(cmd):
        return {"status": "ok"}

    task = asyncio.create_task(client.run(handler))
    try:
        await asyncio.wait_for(got_beat.wait(), timeout=3)
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await runner.cleanup()
    assert json.loads(beats[0]["aruco_check"]) == progress
