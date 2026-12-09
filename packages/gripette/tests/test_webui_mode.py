"""The dashboard's server / USB-webcam mode switch. gripette-mode is faked by a
tiny script; the sudo dispatch is faked; the real webui code runs."""

import pytest

from gripette import webui


@pytest.fixture
def mode_script(tmp_path, monkeypatch):
    """Point webui at a fake gripette-mode that prints `mode`."""
    def make(mode):
        script = tmp_path / "gripette-mode"
        script.write_text(f"#!/bin/sh\necho {mode}\n")
        script.chmod(0o755)
        monkeypatch.setattr(webui, "MODE_SCRIPT", str(script))
    return make


def test_no_script_means_no_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(webui, "MODE_SCRIPT", str(tmp_path / "absent"))
    assert webui.current_mode() is None


def test_mode_is_read_from_the_script(mode_script):
    mode_script("webcam")
    assert webui.current_mode() == "webcam"


def test_webcam_mode_status_does_not_touch_grpc(mode_script, monkeypatch):
    mode_script("webcam")

    def boom():
        raise AssertionError("gRPC probed in webcam mode")
    monkeypatch.setattr(webui, "stub", boom)
    s = webui.full_status()
    assert s["mode"] == "webcam"
    assert not s["grpc"]["ok"] and not s["camera"]["ok"] and not s["motors"]["ok"]


def _post(path):
    """Run Handler.do_POST on `path` without a socket; return (code, sent)."""
    h = webui.Handler.__new__(webui.Handler)
    h.path = path
    sent = {}
    h._send_json = lambda code, obj: sent.update(code=code, body=obj)
    h.do_POST()
    return sent["code"], sent["body"]


@pytest.fixture
def dispatched(monkeypatch):
    calls = []
    monkeypatch.setattr(webui, "_sudo_action",
                        lambda cmd, delay_s: (calls.append(cmd), (200, {"status": "dispatched"}))[1])
    return calls


def test_switch_dispatches_the_exact_sudoers_command(mode_script, dispatched):
    mode_script("server")
    assert _post("/api/mode/webcam")[0] == 200
    # Must match the sudoers line word for word, or NOPASSWD fails.
    assert dispatched == [("/usr/local/bin/gripette-mode", "webcam")]


def test_unknown_mode_is_404(mode_script, dispatched):
    mode_script("server")
    assert _post("/api/mode/root")[0] == 404
    assert dispatched == []


def test_no_switch_without_gripette_mode(monkeypatch, tmp_path, dispatched):
    monkeypatch.setattr(webui, "MODE_SCRIPT", str(tmp_path / "absent"))
    assert _post("/api/mode/webcam")[0] == 404
    assert dispatched == []
