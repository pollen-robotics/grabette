"""The background staging uploader (grabette/staging.py).

What matters most: an upload must never run beside a recording (it cost 11-16 %
of RGB frames when it did), so the child is frozen the moment the device has to
record and resumed after. Then: only new, complete episodes are staged, each
once, and a failing or wedged upload is retried later rather than retried hot
or left running forever.

The child processes here are tiny Python scripts standing in for the real
upload, so these tests need neither the network nor a Hub token.
"""
import os
import sys
import time
from pathlib import Path

import pytest

from grabette import staging
from grabette.staging import StagingUploader


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(staging, "_SCAN_PERIOD_S", 0.0)


def make_episode(root: Path, eid: str, saved_at: float | None = None) -> Path:
    ep = root / eid
    ep.mkdir(parents=True)
    (ep / "raw_video.mp4").write_bytes(b"x" * 1000)
    meta = ep / "metadata.json"
    meta.write_text("{}")
    if saved_at is not None:
        os.utime(meta, (saved_at, saved_at))
    return ep


def child(script: str):
    """A child_cmd running `script` with argv[1] = the episode folder."""
    return lambda ep, device_id: [sys.executable, "-c", script, str(ep)]


OK = child("pass")
FAIL = child("import sys; sys.exit(3)")
# Appends a tick to <episode>/ticks every 20 ms, until <episode>/done exists.
TICKER = child(
    "import sys, time, pathlib\n"
    "ep = pathlib.Path(sys.argv[1])\n"
    "while not (ep / 'done').exists():\n"
    "    with open(ep / 'ticks', 'a') as f: f.write('.')\n"
    "    time.sleep(0.02)\n")


def uploader(tmp_path, child_cmd=OK, pause=lambda: False, complete=lambda ep: True,
             enabled_at=None):
    state = tmp_path / "state.json"
    if enabled_at is not None:
        state.write_text(f'{{"enabled_at": {enabled_at}, "staged": []}}')
    return StagingUploader(tmp_path / "episodes", "dev-1", should_pause=pause,
                           is_complete=complete, state_file=state, child_cmd=child_cmd)


def run_until(up, cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        up.step()
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def ticks(ep: Path) -> int:
    try:
        return len((ep / "ticks").read_text())
    except FileNotFoundError:
        return 0


# --- what gets staged ---------------------------------------------------------

def test_a_new_complete_episode_is_staged(tmp_path):
    (tmp_path / "episodes").mkdir()
    up = uploader(tmp_path, enabled_at=time.time() - 60)
    make_episode(tmp_path / "episodes", "20261214_120000")
    run_until(up, lambda: "20261214_120000" in up.staged)


def test_episodes_saved_before_the_feature_was_enabled_are_left_alone(tmp_path):
    # The backlog on an existing card can be tens of GB: never staged.
    (tmp_path / "episodes").mkdir()
    now = time.time()
    make_episode(tmp_path / "episodes", "old", saved_at=now - 3600)
    make_episode(tmp_path / "episodes", "new", saved_at=now)
    up = uploader(tmp_path, enabled_at=now - 60)
    run_until(up, lambda: "new" in up.staged)
    for _ in range(20):
        up.step()
    assert up.staged == {"new"}


def test_the_first_enable_sets_the_cutoff_and_keeps_it(tmp_path):
    (tmp_path / "episodes").mkdir()
    make_episode(tmp_path / "episodes", "old", saved_at=time.time() - 3600)
    first = uploader(tmp_path)
    for _ in range(20):
        first.step()
    assert not first.staged
    # Restarting must not move the cutoff forward and re-hide later episodes,
    # nor back and expose the backlog.
    again = uploader(tmp_path)
    assert again._enabled_at == first._enabled_at


def test_an_incomplete_episode_is_not_staged(tmp_path):
    (tmp_path / "episodes").mkdir()
    make_episode(tmp_path / "episodes", "partial")
    up = uploader(tmp_path, complete=lambda ep: False, enabled_at=time.time() - 60)
    for _ in range(20):
        up.step()
    assert up.current is None and not up.staged


def test_a_staged_episode_is_not_uploaded_again_after_a_restart(tmp_path):
    (tmp_path / "episodes").mkdir()
    make_episode(tmp_path / "episodes", "ep")
    up = uploader(tmp_path, enabled_at=time.time() - 60)
    run_until(up, lambda: "ep" in up.staged)
    again = uploader(tmp_path, child_cmd=FAIL)
    for _ in range(20):
        again.step()
    assert again.current is None and again.staged == {"ep"}


# --- never beside a recording -----------------------------------------------

def test_nothing_starts_while_paused(tmp_path):
    (tmp_path / "episodes").mkdir()
    make_episode(tmp_path / "episodes", "ep")
    up = uploader(tmp_path, pause=lambda: True, enabled_at=time.time() - 60)
    for _ in range(20):
        up.step()
    assert up.current is None and not up.staged


def test_a_recording_freezes_the_upload_and_the_end_resumes_it(tmp_path):
    (tmp_path / "episodes").mkdir()
    ep = make_episode(tmp_path / "episodes", "ep")
    recording = {"on": False}
    up = uploader(tmp_path, child_cmd=TICKER, pause=lambda: recording["on"],
                  enabled_at=time.time() - 60)
    run_until(up, lambda: ticks(ep) > 3)

    recording["on"] = True
    up.step()
    assert up.frozen
    time.sleep(0.1)   # let a tick already in flight land
    frozen_at = ticks(ep)
    time.sleep(0.3)
    assert ticks(ep) == frozen_at, "a frozen upload must not make progress"

    recording["on"] = False
    up.step()
    assert not up.frozen
    run_until(up, lambda: ticks(ep) > frozen_at + 3)
    (ep / "done").touch()
    run_until(up, lambda: "ep" in up.staged)


def test_a_failing_pause_probe_counts_as_recording(tmp_path):
    # When in doubt, never overlap a recording.
    (tmp_path / "episodes").mkdir()
    make_episode(tmp_path / "episodes", "ep")

    def broken():
        raise RuntimeError("probe broke")

    up = uploader(tmp_path, pause=broken, enabled_at=time.time() - 60)
    for _ in range(20):
        up.step()
    assert up.current is None


# --- failures --------------------------------------------------------------------

def test_a_failed_upload_is_retried_later_not_immediately(tmp_path):
    (tmp_path / "episodes").mkdir()
    make_episode(tmp_path / "episodes", "ep")
    up = uploader(tmp_path, child_cmd=FAIL, enabled_at=time.time() - 60)
    run_until(up, lambda: up._failures.get("ep") == 1)
    for _ in range(20):
        up.step()
    assert up.current is None and up._failures["ep"] == 1 and not up.staged
    assert up._retry_at["ep"] > time.time() + staging._RETRY_BASE_S - 5


def test_a_wedged_upload_is_killed_once_its_budget_is_spent(tmp_path, monkeypatch):
    monkeypatch.setattr(staging, "_ATTEMPT_FLOOR_S", 0.3)
    (tmp_path / "episodes").mkdir()
    make_episode(tmp_path / "episodes", "ep")
    up = uploader(tmp_path, child_cmd=child("import time; time.sleep(60)"),
                  enabled_at=time.time() - 60)
    run_until(up, lambda: up._failures.get("ep") == 1)
    assert up.current is None and not up.staged


def test_frozen_time_does_not_count_against_the_budget(tmp_path, monkeypatch):
    # A long take must not get the upload killed: only running time counts.
    monkeypatch.setattr(staging, "_ATTEMPT_FLOOR_S", 0.5)
    (tmp_path / "episodes").mkdir()
    ep = make_episode(tmp_path / "episodes", "ep")
    recording = {"on": False}
    up = uploader(tmp_path, child_cmd=TICKER, pause=lambda: recording["on"],
                  enabled_at=time.time() - 60)
    run_until(up, lambda: up.current == "ep")
    recording["on"] = True
    end = time.monotonic() + 1.0   # twice the budget, all of it frozen
    while time.monotonic() < end:
        up.step()
        time.sleep(0.02)
    assert up.current == "ep" and "ep" not in up._failures
    up.stop()


def test_stop_kills_a_frozen_upload(tmp_path):
    (tmp_path / "episodes").mkdir()
    make_episode(tmp_path / "episodes", "ep")
    recording = {"on": False}
    up = uploader(tmp_path, child_cmd=TICKER, pause=lambda: recording["on"],
                  enabled_at=time.time() - 60)
    run_until(up, lambda: up.current == "ep")
    proc = up._proc
    recording["on"] = True
    up.step()
    up.stop()
    assert proc.poll() is not None and up.current is None
