"""The dashboard's switch to USB webcam mode: hidden and refused without
`make install-webcam`, guarded like a shutdown, and dispatching exactly the
command the sudoers grant names. sudo is faked; the real router runs."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from casquette.app.main import create_app
from casquette.app.routers import system


@pytest.fixture
def client(tm):
    # No `with`: the lifespan (daemon, relay) does not run.
    return TestClient(create_app())


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """A casquette-mode script in place, sudo granting it, dispatch recorded."""
    script = tmp_path / "casquette-mode"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    monkeypatch.setattr(system, "_WEBCAM_MODE_SCRIPT", str(script))
    calls = []

    async def granted(cmd):
        return True

    async def dispatch(cmd, delay_s):
        calls.append(cmd)
    monkeypatch.setattr(system, "_sudo_without_password", granted)
    monkeypatch.setattr(system, "_sudo_after", dispatch)
    return calls


def test_not_installed_hides_the_switch_and_refuses(client, monkeypatch, tmp_path):
    monkeypatch.setattr(system, "_WEBCAM_MODE_SCRIPT", str(tmp_path / "absent"))
    assert client.get("/api/system/info").json()["webcam_mode_available"] is False
    assert client.post("/api/system/webcam-mode").status_code == 404


def test_switch_dispatches_the_exact_sudoers_command(client, installed):
    assert client.get("/api/system/info").json()["webcam_mode_available"] is True
    r = client.post("/api/system/webcam-mode")
    assert r.status_code == 200
    # Must match the sudoers line word for word, or NOPASSWD fails.
    assert installed == [("/usr/local/bin/casquette-mode", "webcam")]


def test_switch_refused_while_a_take_is_pending_or_saving(client, tm, installed, monkeypatch):
    from casquette.hardware.camera import VideoCapture

    tm.create_episode(None, episode_id="20261120_100000")   # capture running
    assert client.post("/api/system/webcam-mode").status_code == 409
    tm.discard_pending_episode()
    monkeypatch.setattr(VideoCapture, "mux_in_progress", classmethod(lambda cls: True))
    assert client.post("/api/system/webcam-mode").status_code == 409
    assert installed == []
