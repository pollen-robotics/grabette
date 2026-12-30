"""RpiBackend.stop_capture and the video's timestamp check."""

from __future__ import annotations

import json
import types

import pytest

import casquette.backend.rpi as rpi_mod
import casquette.hardware.camera as cam_mod
import casquette.hardware.imu as imu_mod
from casquette.backend.rpi import RpiBackend
from casquette.hardware.sync import SyncManager


class FakeCamera:
    valid = True
    finalized: list = []

    def __init__(self, sync, **kw):
        self.kw = kw
        self._picam2 = object()
        self.timestamp_alignment = {}

    def init_camera(self): pass

    def probe_frame(self, timeout_s=2.0):
        return True

    def close(self): pass

    def start_recording(self, path):
        self.path = path

    def stop(self):
        self.timestamp_alignment = {"valid": FakeCamera.valid, "written_count": 3,
                                    "errors": [] if FakeCamera.valid else ["boom"]}
        self.valid = FakeCamera.valid
        return [10.0, 30.0, 50.0]

    def finalize(self, metadata_path):
        FakeCamera.finalized.append(json.loads(metadata_path.read_text()))


class FakeImu:
    sensor = "fake"

    def read_live(self):
        return (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)

    def start_capture(self): pass

    def stop(self):
        return types.SimpleNamespace(accel=[{"cts": i * 5.0, "value": [0, 0, 9.8]} for i in range(10)],
                                     gyro=[{"cts": i * 5.0, "value": [0, 0, 0]} for i in range(10)])


@pytest.fixture
def backend(monkeypatch):
    FakeCamera.valid, FakeCamera.finalized = True, []
    monkeypatch.setattr(cam_mod, "VideoCapture", FakeCamera)
    monkeypatch.setattr(imu_mod, "detect_imu_capture", lambda *a: FakeImu())
    b = RpiBackend()
    b._sync = SyncManager()
    b._running = True
    b._open_camera()
    b._imu = b._detect_imu()
    return b


async def _take(backend, tmp_path):
    await backend.start_capture(tmp_path)
    status = await backend.stop_capture()
    return status, json.loads((tmp_path / "metadata.json").read_text())


async def test_a_valid_take_carries_its_alignment(backend, tmp_path):
    status, meta = await _take(backend, tmp_path)
    assert status.valid is True
    assert meta["video_timestamp_alignment"]["valid"] is True
    assert "valid" not in meta
    assert json.loads((tmp_path / "frame_timestamps.json").read_text()) == [10.0, 30.0, 50.0]


async def test_an_invalid_take_is_saved_and_marked_not_a_camera_fault(backend, tmp_path):
    FakeCamera.valid = False
    status, meta = await _take(backend, tmp_path)
    assert status.valid is False
    assert meta["valid"] is False
    assert meta["video_timestamp_alignment"]["errors"] == ["boom"]
    assert backend.hardware_error == ""


async def test_the_mux_starts_after_metadata_is_written(backend, tmp_path):
    _, meta = await _take(backend, tmp_path)
    assert FakeCamera.finalized == [meta]


def test_the_buffer_count_setting_reaches_the_camera(backend, monkeypatch):
    monkeypatch.setattr(rpi_mod.settings, "camera_buffer_count", 6)
    backend._open_camera()
    assert backend._camera.kw["buffer_count"] == 6
