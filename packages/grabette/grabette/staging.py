"""Background "staging" upload: push each new episode to the Hub between takes.

Why: a fleet dataset build uploads every episode at build time, which keeps the
grabette busy (and unable to record) for minutes. Episodes already on the Hub
cost almost nothing to upload again: xet deduplicates content across repos and
namespaces, so the build's upload into its own `{target}-raw` sends ~0 bytes and
only hashes locally (measured on grabette-01: 30 MB fresh -> 31.5 MB sent; the
same data into a second repo -> 0 MB). So each episode is uploaded once, in the
background, to a private per-device staging repo, and the build becomes fast.

Never during a recording. Measured on grabette-01 (Pi 4, depth camera on), an
upload running beside a capture cost 11-16 % of RGB frames and ~12 % of angle
samples. The upload therefore runs in a CHILD PROCESS that is frozen with
SIGSTOP whenever the device is capturing (or about to), and resumed with SIGCONT
after. A frozen xet upload survives 45 s and 120 s freezes and still commits;
with one xet upload stream (HF_XET_FIXED_UPLOAD_CONCURRENCY=1) a freeze re-sends
only ~5 MB, against ~40 MB with the default concurrency.

A child process rather than a thread for two reasons: SIGSTOP needs a process,
and a separate interpreter cannot contend with the capture threads for the GIL.

Opt-in (settings.staging_upload). Only episodes saved after the feature was
first enabled are staged: the backlog on an existing card can be tens of GB.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

# How often the pause condition is checked. It bounds how long an upload can
# overlap the first moments of a recording; reading it is a few attribute reads.
_CONTROL_PERIOD_S = 0.1
# How often the episodes folder is scanned for new work (a listdir + stats).
_SCAN_PERIOD_S = 10.0
# After a failed attempt, wait before retrying that episode (doubles, capped).
_RETRY_BASE_S = 60.0
_RETRY_MAX_S = 1800.0
# Running (not frozen) time allowed per attempt: a floor, plus time for the
# episode's size at a deliberately pessimistic rate. Only a backstop against a
# wedged child; the child's own socket timeouts (grabette.hf) come first.
_ATTEMPT_FLOOR_S = 300.0
_ATTEMPT_MIN_RATE_BPS = 100_000

STATE_FILE = Path.home() / ".cache" / "grabette" / "staging.json"


def staging_repo(namespace: str, device_id: str) -> str:
    """The private per-device staging repo. One per device so devices never
    compete for the Hub's per-repo commit limit (320/hour)."""
    return f"{namespace}/grabette-staging-{device_id}"


class StagingUploader:
    """Uploads completed episodes one at a time, frozen while recording.

    episodes_dir: where episodes live (one folder each).
    device_id:    names the staging repo.
    should_pause: True while an upload must not run (capturing, a start is
                  scheduled, the episode is being saved, fleet dataset work).
    is_complete:  True if an episode folder holds every file a build needs;
                  incomplete episodes would be rejected by the build anyway.
    child_cmd:    builds the child command for (episode_dir, device_id). Tests
                  replace it; the default runs this module's __main__.
    """

    def __init__(self, episodes_dir: Path, device_id: str,
                 should_pause: Callable[[], bool],
                 is_complete: Callable[[Path], bool],
                 state_file: Path = STATE_FILE,
                 child_cmd: Callable[[Path, str], list[str]] | None = None) -> None:
        self._dir = Path(episodes_dir)
        self._device_id = device_id
        self._should_pause = should_pause
        self._is_complete = is_complete
        self._state_file = Path(state_file)
        self._child_cmd = child_cmd or _default_child_cmd
        state = self._load_state()
        # First enable: remember when, so the existing backlog is never staged.
        self._enabled_at: float = state.get("enabled_at") or time.time()
        self._staged: set[str] = set(state.get("staged", []))
        self._save_state()
        self._retry_at: dict[str, float] = {}   # episode id -> earliest retry time
        self._failures: dict[str, int] = {}
        self._proc: subprocess.Popen | None = None
        self._current: str | None = None
        self._frozen = False
        self._ran_s = 0.0          # time the current attempt has spent NOT frozen
        self._budget_s = 0.0
        self._last_step = time.monotonic()
        self._log = None           # the current child's stderr (a file: see _start)
        self._last_scan = 0.0
        self._queue: list[str] = []

    # --- state ---------------------------------------------------------------

    def _load_state(self) -> dict:
        try:
            return json.loads(self._state_file.read_text())
        except (OSError, ValueError):
            return {}

    def _save_state(self) -> None:
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"enabled_at": self._enabled_at,
                                   "staged": sorted(self._staged)}))
        tmp.replace(self._state_file)   # atomic: a crash never leaves half a file

    @property
    def staged(self) -> frozenset[str]:
        return frozenset(self._staged)

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def current(self) -> str | None:
        return self._current

    # --- work selection --------------------------------------------------------

    def _scan(self) -> list[str]:
        """Episodes to stage, oldest first: saved after enable, not yet staged,
        complete, and not waiting out a retry delay."""
        now = time.time()
        out = []
        try:
            entries = sorted(p for p in self._dir.iterdir() if p.is_dir())
        except OSError:
            return out
        for ep in entries:
            eid = ep.name
            if eid in self._staged or self._retry_at.get(eid, 0.0) > now:
                continue
            # metadata.json is written when the recording is saved, so its mtime
            # says when the episode came to exist as a finished take.
            try:
                saved_at = (ep / "metadata.json").stat().st_mtime
            except OSError:
                continue   # still recording, or not an episode
            if saved_at < self._enabled_at or not self._is_complete(ep):
                continue
            out.append(eid)
        return out

    # --- one control step ------------------------------------------------------

    def step(self) -> None:
        """Freeze/resume the running upload, reap it, or start the next one.
        Synchronous and cheap; run() calls it every _CONTROL_PERIOD_S."""
        pause = self._safe_pause()
        now = time.monotonic()
        elapsed, self._last_step = now - self._last_step, now
        if self._proc is not None:
            if pause and not self._frozen:
                self._signal(signal.SIGSTOP)
                self._frozen = True
                logger.info("staging upload of %s frozen (recording)", self._current)
            elif not pause and self._frozen:
                self._signal(signal.SIGCONT)
                self._frozen = False
                logger.info("staging upload of %s resumed", self._current)
            if not self._frozen:
                self._ran_s += elapsed
            code = self._proc.poll()
            if code is not None:
                self._finish(code)
            elif not self._frozen and self._ran_s > self._budget_s:
                logger.warning("staging upload of %s made no end in %.0fs: killed",
                               self._current, self._ran_s)
                self._proc.kill()
                self._proc.wait()
                self._finish(-9)
            return
        if pause:
            return
        if not self._queue and now - self._last_scan >= _SCAN_PERIOD_S:
            self._last_scan = now
            self._queue = self._scan()
        if self._queue:
            self._start(self._queue.pop(0))

    def _safe_pause(self) -> bool:
        try:
            return bool(self._should_pause())
        except Exception:  # noqa: BLE001 — when in doubt, never overlap a recording
            logger.debug("staging pause probe failed", exc_info=True)
            return True

    def _signal(self, sig) -> None:
        try:
            self._proc.send_signal(sig)
        except ProcessLookupError:
            pass

    def _start(self, eid: str) -> None:
        ep = self._dir / eid
        if not ep.is_dir():
            return   # deleted since the scan
        size = sum(p.stat().st_size for p in ep.rglob("*") if p.is_file())
        self._budget_s = _ATTEMPT_FLOOR_S + size / _ATTEMPT_MIN_RATE_BPS
        self._ran_s = 0.0
        self._frozen = False
        self._current = eid
        # One xet upload stream: a freeze then drops one in-flight chunk, not
        # several (see the module docstring). No progress bars: nobody reads them.
        env = {**os.environ, "HF_XET_FIXED_UPLOAD_CONCURRENCY": "1",
               "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
        # stderr to a FILE, never a pipe: a pipe nobody drains while the upload
        # runs fills up and blocks the child for good.
        self._log = open(self._state_file.with_suffix(".log"), "w+b")
        self._proc = subprocess.Popen(self._child_cmd(ep, self._device_id), env=env,
                                      stdout=subprocess.DEVNULL, stderr=self._log)
        logger.info("staging upload of %s started (%.0f MB)", eid, size / 1e6)

    def _finish(self, code: int) -> None:
        eid, log = self._current, self._log
        self._proc, self._current, self._frozen, self._log = None, None, False, None
        err = ""
        if log is not None:
            log.seek(0)
            lines = log.read().decode(errors="replace").strip().splitlines()
            err = lines[-1] if lines else ""
            log.close()
        if code == 0:
            self._staged.add(eid)
            self._failures.pop(eid, None)
            self._retry_at.pop(eid, None)
            self._save_state()
            logger.info("staged %s", eid)
            return
        n = self._failures[eid] = self._failures.get(eid, 0) + 1
        delay = min(_RETRY_MAX_S, _RETRY_BASE_S * 2 ** (n - 1))
        self._retry_at[eid] = time.time() + delay
        logger.warning("staging upload of %s failed (exit %s, attempt %d), retry in %.0fs: %s",
                       eid, code, n, delay, err[:200])

    # --- lifecycle ---------------------------------------------------------------

    async def run(self) -> None:
        """Control loop. Cancel the task to stop; the child is killed."""
        logger.info("staging upload on: new episodes in %s go to the device's "
                    "staging repo between takes", self._dir)
        try:
            while True:
                self.step()
                await asyncio.sleep(_CONTROL_PERIOD_S)
        finally:
            self.stop()

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._signal(signal.SIGCONT)   # a frozen process is killed either way; resume it so nothing lingers
            self._proc.kill()
            self._proc.wait()
        if self._log is not None:
            self._log.close()
        self._proc, self._current, self._frozen, self._log = None, None, False, None


def _default_child_cmd(episode_dir: Path, device_id: str) -> list[str]:
    return [sys.executable, "-m", "grabette.staging", str(episode_dir), device_id]


def _child_main(episode_dir: str, device_id: str) -> None:
    """Child process: upload one episode to the staging repo, exit 0 on success."""
    from grabette.hf import HuggingFaceClient

    hf = HuggingFaceClient()
    repo = staging_repo(hf._get_api().whoami()["name"], device_id)
    ep = Path(episode_dir)
    hf.upload_episodes([(ep, ep.name)], repo, private=True,
                       commit_message=f"stage {ep.name}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    _child_main(sys.argv[1], sys.argv[2])
