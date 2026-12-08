"""Free-space gate: below min_free_disk_gb the casquette refuses to record, the
fault reaches the fleet (hardware_error) and the start command fails at once."""

from __future__ import annotations

import pytest

import casquette.disk as disk
from casquette.app.main import _handle_relay_command
from casquette.config import settings


@pytest.fixture
def free_gb(monkeypatch):
    """Set the faked free space on the card, in GB; threshold back to 2 GB."""
    monkeypatch.setattr(settings, "min_free_disk_gb", 2.0)
    state = {"gb": 10.0}
    monkeypatch.setattr(disk, "free_bytes", lambda path: int(state["gb"] * disk.GB))

    def set_gb(gb: float) -> None:
        state["gb"] = gb
    return set_gb


def test_disk_space_message():
    assert disk.disk_space_message(None, 2.0) == ""
    assert disk.disk_space_message(3 * disk.GB, 2.0) == ""
    assert "1.5 GB free, 2 GB needed" in disk.disk_space_message(int(1.5 * disk.GB), 2.0)


def test_free_bytes_measures_nearest_existing_parent(tmp_path):
    assert disk.free_bytes(tmp_path / "not" / "yet") == disk.free_bytes(tmp_path)


async def test_start_refused_below_threshold(daemon, tm, free_gb):
    free_gb(1.2)
    daemon.backend._disk_checked_at = None
    assert "SD card almost full" in daemon.backend.hardware_error
    r = await _handle_relay_command(
        {"type": "start_capture", "id": "c1", "args": {"task_name": "pick"}})
    assert r["status"] == "error"
    assert "SD card almost full" in r["message"]
    assert not daemon.backend.is_capturing


async def test_backend_start_rechecks_space(daemon, tm, tmp_path, free_gb):
    # The fleet's check passed (cached), then the card filled before T0.
    assert daemon.backend.hardware_error == ""
    free_gb(0.5)
    with pytest.raises(RuntimeError, match="SD card almost full"):
        await daemon.backend.start_capture(tmp_path / "ep")
    assert not daemon.backend.is_capturing


async def test_records_above_threshold_and_clears_once_freed(daemon, tm, free_gb):
    free_gb(1.0)
    daemon.backend._disk_checked_at = None
    assert daemon.backend.hardware_error
    free_gb(5.0)
    daemon.backend._disk_checked_at = None
    assert daemon.backend.hardware_error == ""
    r = await _handle_relay_command(
        {"type": "start_capture", "id": "c2", "args": {"task_name": "pick"}})
    assert r["status"] == "ok"
    # Crossing the threshold mid-take is not reported (the take still saves).
    free_gb(0.1)
    daemon.backend._disk_checked_at = None
    assert daemon.backend.disk_space_error == ""
    await _handle_relay_command({"type": "stop_capture", "id": "c3"})
