"""Pre-recording faults on the casquette, at grabette's level of detail.

  * a missing camera is a named fault (the service stays up), not a daemon that
    silently fails to start while the fleet sees a healthy device;
  * a part that recorded nothing over a real take blocks the next start until a
    probe proves it works again (camera: a frame; IMU: FIFO samples);
  * the fault reaches the dashboard (daemon status) and the fleet even when the
    daemon itself is not running.
"""

from __future__ import annotations

import types

import pytest

import casquette.backend.rpi as rpi_mod
import casquette.hardware.camera as cam_mod
import casquette.hardware.imu as imu_mod
from casquette.backend.rpi import RpiBackend
from casquette.daemon import Daemon, DaemonState
from casquette.hardware.sync import SyncManager


class FakeCamera:
    """VideoCapture stand-in: `opens` / `frames` say how the hardware behaves."""
    opens = True
    frames = True

    def __init__(self, sync, **kw):
        self._picam2 = object()

    def init_camera(self):
        if not FakeCamera.opens:
            raise RuntimeError("Camera __init__ sequence did not complete")

    def probe_frame(self, timeout_s=2.0):
        return FakeCamera.frames

    def close(self):
        self._picam2 = None


class FakeImu:
    sensor = "fake"
    fifo_samples = 5  # what a capture yields
    sample_count = (0, 0)

    def read_live(self):
        return (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)

    def start_capture(self): pass

    def stop(self):
        return types.SimpleNamespace(accel=[{"cts": i} for i in range(FakeImu.fifo_samples)])


@pytest.fixture
def backend(monkeypatch):
    FakeCamera.opens, FakeCamera.frames, FakeImu.fifo_samples = True, True, 5
    monkeypatch.setattr(cam_mod, "VideoCapture", FakeCamera)
    monkeypatch.setattr(imu_mod, "detect_imu_capture", lambda *a: FakeImu())
    monkeypatch.setattr(rpi_mod, "_IMU_PROBE_S", 0.0)
    b = RpiBackend()
    b._sync = SyncManager()
    b._running = True
    b._open_camera()
    b._imu = b._detect_imu()
    return b


def _after_take(b, duration_s, frames, imu_samples):
    """What stop_capture does after writing the files: judge, reopen, re-probe."""
    b._judge_take(duration_s, frames, imu_samples)
    b._open_camera()
    b._imu = b._detect_imu()
    if rpi_mod._F_IMU_OUTPUT in b._hw_faults and b._probe_imu_capture():
        b._hw_faults.pop(rpi_mod._F_IMU_OUTPUT, None)


def test_healthy(backend):
    assert backend.hardware_error == ""


def test_missing_camera_is_a_named_fault_not_a_crash(backend):
    FakeCamera.opens = False
    backend._open_camera()  # used to raise out of start()
    assert backend._camera is None
    assert "camera not detected" in backend.hardware_error
    assert "__init__ sequence" in backend.hardware_error


def test_camera_that_opens_but_gives_no_frame(backend):
    FakeCamera.frames = False
    backend._open_camera()
    assert "opens but delivers no frames" in backend.hardware_error


async def test_start_refused_without_camera(backend, tmp_path):
    FakeCamera.opens = False
    backend._open_camera()
    with pytest.raises(RuntimeError, match="camera not detected"):
        await backend.start_capture(tmp_path)


def test_all_faults_are_listed_in_order(backend):
    FakeCamera.opens = False
    backend._open_camera()
    backend._imu = None
    msg = backend.hardware_error
    assert msg.index("camera") < msg.index("IMU not detected")
    assert len(msg.split(" / ")) == 2


def test_zero_frames_cleared_when_the_reopened_camera_delivers(backend):
    _after_take(backend, 10.0, frames=0, imu_samples=2000)
    assert backend.hardware_error == ""  # the reopen's frame probe is the proof


def test_zero_frames_and_still_no_frame_blocks(backend):
    FakeCamera.frames = False
    _after_take(backend, 10.0, frames=0, imu_samples=2000)
    msg = backend.hardware_error
    assert "0 frames in 10.0 s" in msg and "delivers no frames" in msg


def test_zero_imu_samples_blocks_until_a_probe_records(backend):
    FakeImu.fifo_samples = 0
    _after_take(backend, 8.0, frames=300, imu_samples=0)
    assert "the IMU recorded nothing" in backend.hardware_error
    assert "0 samples in 8.0 s" in backend.hardware_error
    # A later probe that records samples lifts it (e.g. after the next reopen).
    FakeImu.fifo_samples = 5
    _after_take(backend, 0.0, frames=0, imu_samples=0)  # too short to judge
    assert backend.hardware_error == ""


def test_zero_imu_samples_cleared_at_once_if_the_probe_records(backend):
    _after_take(backend, 8.0, frames=300, imu_samples=0)
    assert backend.hardware_error == ""


def test_a_too_short_take_is_not_judged(backend):
    FakeImu.fifo_samples = 0
    _after_take(backend, 0.4, frames=0, imu_samples=0)
    assert backend.hardware_error == ""


def test_daemon_status_carries_the_fault(backend):
    FakeCamera.opens = False
    backend._open_camera()
    d = Daemon(backend)
    d.state = DaemonState.RUNNING
    assert "camera not detected" in d.status["hardware_error"]
