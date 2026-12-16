"""Relay dataset commands: upload_episodes + the Space result the fleet trusts.

Both incidents these cover were reported from the field:

  1. A conversion where every episode lacked oakd_calib_offline.json finished as
     "done" with no dataset. The device reported it as a success with no
     result_url, the fleet filled the blank with a guessed repo URL, and the
     operator got a green "Open <dataset>" link onto a 404.

  2. An upload over a degraded link never came back. The command stayed in the
     fleet's queue for that device, which therefore read as "uploading" to every
     operator, through reboots, until the fleet Space itself was restarted.

So: a Space that pushed nothing must be an error, and an upload attempt must be
bounded and retried rather than allowed to hang.

The bound is on SILENCE, not on elapsed time, and the tests below are written to
hold that line: abandoning an upload that was still making progress would be a
second field incident, not a partial fix, so "slow is not stalled" gets a test of
its own.
"""
import asyncio
import threading
import time

import pytest

from grabette.app import main


# --- 1. the Space said "done" but pushed nothing -----------------------------

def test_excluded_episodes_are_split_back_into_recording_and_arm():
    # The Space labels a role-layout episode "20250101_120000/left". The fleet
    # keys everything by episode id, and "which arm" is what tells the operator
    # which grabette to go and look at — so the label has to come apart.
    out = main._space_excluded_episodes([
        {"name": "20250101_120000/left", "excluded": True,
         "errors": ["missing oakd_calib_offline.json"]},
        {"name": "20250101_120100", "excluded": True, "verdict": "FAIL", "errors": []},
        {"name": "20250101_120200/right", "excluded": False, "errors": ["a warning"]},
    ])

    assert out[0] == {"episode_id": "20250101_120000", "role": "left",
                      "reason": "missing oakd_calib_offline.json"}
    # No error text: still nameable, via the verdict.
    assert out[1]["episode_id"] == "20250101_120100" and out[1]["role"] == ""
    assert "FAIL" in out[1]["reason"]
    # Kept episodes are not exclusions, however flagged they are.
    assert len(out) == 2


def test_excluded_episodes_tolerate_junk():
    assert main._space_excluded_episodes(None) == []
    assert main._space_excluded_episodes(["nope", {"excluded": True}]) == []


def test_a_partial_conversion_forwards_the_episode_list(monkeypatch):
    # The count the operator was missing is built from this list, so a successful
    # build must carry it and not only the summary sentence.
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    res = _process_result({
        "status": "done", "result": "https://hf.co/datasets/u/ds",
        "quality": [{"name": "ep1/left", "excluded": True,
                     "errors": ["missing oakd_calib_offline.json"]}],
    })

    assert res["status"] == "ok"
    assert res["excluded"] == [{"episode_id": "ep1", "role": "left",
                               "reason": "missing oakd_calib_offline.json"}]


def _process_result(status_payload, extra_args=None, posted=None):
    """Drive process_dataset against a Space serving one canned /api/status.

    extra_args: merged into the fleet's command args (e.g. check_only).
    posted:     dict filled with the payload sent to /api/process, when given.
    """
    class _Resp:
        def __init__(self, payload):
            self.status = 200
            self._payload = payload

        async def json(self):
            return self._payload

        async def text(self):
            return ""

        async def read(self):
            return b""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Session:
        def get(self, url, **kw):
            return _Resp(status_payload() if callable(status_payload) else status_payload)

        def post(self, url, **kw):
            if posted is not None:
                posted.update(kw.get("json") or {})
            return _Resp({"job_id": "job1"})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    import aiohttp
    orig_session, orig_sleep = aiohttp.ClientSession, asyncio.sleep
    orig_daemon = main._daemon
    main._daemon = object()  # process_dataset only needs the gate to pass
    aiohttp.ClientSession = lambda *a, **kw: _Session()
    asyncio.sleep = lambda *_a, **_kw: orig_sleep(0)
    try:
        return asyncio.run(main._handle_relay_command({
            "id": "cmd1", "type": "process_dataset",
            "args": {"space_url": "https://space.test", "source_repo": "u/raw",
                     "target_repo": "u/ds", **(extra_args or {})},
        }))
    finally:
        aiohttp.ClientSession, asyncio.sleep = orig_session, orig_sleep
        main._daemon = orig_daemon


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


def test_a_slow_but_progressing_conversion_is_never_abandoned(monkeypatch):
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)
    polls = {"n": 0}

    def status():
        polls["n"] += 1
        clock.now += 600.0
        if polls["n"] < 30:
            return {"status": "running", "log": "\n".join(["step"] * polls["n"])}
        return {"status": "done", "result": "https://hf.co/datasets/u/ds"}

    res = _process_result(status)

    assert clock.now >= 5 * 3600.0
    assert res["status"] == "ok"


def test_a_silent_conversion_is_abandoned_instead_of_waiting_forever(monkeypatch):
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")
    clock = _Clock()
    monkeypatch.setattr(main, "time", clock)

    def status():
        clock.now += 60.0
        return {"status": "running", "log": "loading episode 3"}

    res = _process_result(status)

    assert res["status"] == "error"
    assert "stalled" in res["message"]
    assert clock.now < main._SPACE_STALL_TIMEOUT_S + 120.0


def test_done_without_a_dataset_is_an_error_not_a_success(monkeypatch):
    # THE regression: "done" + result=None is what produced the 404 link. The
    # device must not hand the fleet a success it can paper over.
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    # Shape as the Space really emits it: a pre-check failure is recorded with
    # excluded=True (see _run_pipeline_headless there).
    res = _process_result({"status": "done", "result": None, "quality": [
        {"name": "20250101_120000/left", "kind": "pre_check", "verdict": "ERROR",
         "excluded": True, "errors": ["missing oakd_calib_offline.json"]},
    ]})

    assert res["status"] == "error"
    assert "no episode made it through" in res["message"].lower()
    # The reasons ride in `excluded`, per episode — the fleet reports them under
    # the result line, so repeating them in the message only made the operator
    # read the same causes twice.
    assert res["excluded"] == [{"episode_id": "20250101_120000", "role": "left",
                                "reason": "missing oakd_calib_offline.json"}]
    assert "oakd_calib_offline.json" not in res["message"]


def test_a_clean_check_reports_ok_even_though_nothing_was_pushed(monkeypatch):
    # THE regression, the other way round: a SLAM check exists for its report, and
    # a CLEAN one pushes nothing on purpose. Judged by the build-only rule above,
    # the good outcome came back as "no episode made it through" — so the check
    # failed exactly when the answer was "nobody lost tracking".
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    res = _process_result({"status": "done", "result": None, "quality": [
        {"name": "20250101_120000/left", "kind": "trajectory", "verdict": "GOOD"},
    ]}, extra_args={"check_only": True})

    assert res["status"] == "ok"
    assert "result_url" not in res  # nothing was pushed — inventing a link is the bug
    assert "excluded" not in res


def test_a_check_forwards_check_only_to_the_space(monkeypatch):
    # The Space also infers a check from the target repo's name, but that fallback
    # only exists for devices too old to send the flag. The relay must send it, or
    # the Space's push decision rests on a naming convention alone.
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    posted = {}
    _process_result({"status": "done", "result": None},
                    extra_args={"check_only": True}, posted=posted)
    assert posted["check_only"] is True

    posted_build = {}
    _process_result({"status": "done", "result": "https://hf.co/datasets/u/ds"},
                    posted=posted_build)
    assert posted_build["check_only"] is False


def test_the_dataset_content_choice_is_forwarded_to_the_space(monkeypatch):
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    posted = {}
    _process_result({"status": "done", "result": "https://hf.co/datasets/u/ds"},
                    extra_args={"keep": ["depth", "imu"]}, posted=posted)
    assert posted["keep"] == ["depth", "imu"]

    posted_default = {}
    _process_result({"status": "done", "result": "https://hf.co/datasets/u/ds"},
                    posted=posted_default)
    assert "keep" not in posted_default


def test_a_check_where_every_take_was_rejected_still_reports_ok(monkeypatch):
    # A check whose takes were ALL rejected also lands on "done" with no dataset.
    # The device cannot tell that apart from a clean run, and must not try: the
    # fleet reads the per-episode verdicts and words the verdict from them. The
    # device's job is to stop pre-empting that with a failure.
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    res = _process_result({"status": "done", "result": None, "quality": [
        {"name": "20250101_120000/left", "kind": "pre_check", "verdict": "ERROR",
         "excluded": True, "errors": ["missing oakd_calib_offline.json"]},
    ]}, extra_args={"check_only": True})

    assert res["status"] == "ok"
    # The reasons still ride across, so the fleet's report can name the takes.
    assert res["excluded"] == [{"episode_id": "20250101_120000", "role": "left",
                                "reason": "missing oakd_calib_offline.json"}]


def test_a_conversion_that_says_nothing_at_all_points_at_the_log(monkeypatch):
    # The one case where the message has to carry the operator further: the Space
    # gave us nothing structured, so there is no panel to send them to.
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    res = _process_result({"status": "done", "result": None})

    assert res["status"] == "error"
    assert "see the Space log" in res["message"]


def test_done_with_a_dataset_is_still_a_success(monkeypatch):
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    res = _process_result({"status": "done", "result": "https://hf.co/datasets/u/ds"})

    assert res == {"status": "ok", "result_url": "https://hf.co/datasets/u/ds"}


def test_partial_success_reports_what_was_excluded(monkeypatch):
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    res = _process_result({
        "status": "done", "result": "https://hf.co/datasets/u/ds",
        "quality": [{"name": "b", "excluded": True,
                     "errors": ["missing oakd_calib_offline.json"]}],
    })

    assert res["status"] == "ok"
    assert res["excluded"][0]["episode_id"] == "b"
    # A successful build needs no message: the panel names the episodes.
    assert "message" not in res


def test_a_space_error_says_what_happened_and_lists_which(monkeypatch):
    # Split on purpose: the message answers "what went wrong", the list answers
    # "which of my takes are gone, and why". Putting both in the message was the
    # redundancy — the operator read the causes once in the error line and again
    # in the panel right below it.
    monkeypatch.setattr(main, "_wake_space", _awake)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "tok")

    res = _process_result({
        "status": "error", "error": "No recording has all the arms (left+right)",
        "quality": [{"name": "a/left", "excluded": True,
                     "errors": ["missing oakd_calib_offline.json"]}],
    })

    assert res["status"] == "error"
    assert res["message"] == "No recording has all the arms (left+right)"
    assert res["excluded"][0]["reason"] == "missing oakd_calib_offline.json"


async def _awake(*a, **kw):
    return None  # the Space is up


# --- 2. a bounded, retried episode upload ------------------------------------

class _Hf:
    """Records upload attempts; fails the first `fail_times` of them."""

    def __init__(self, fail_times=0, hang=False, error=None, on_hub=()):
        self.calls = []
        self.commits = []
        self.messages = []
        self._on_hub = on_hub
        self._fail_times = fail_times
        self._hang = hang
        self._error = error or ConnectionResetError("connection reset by peer")

    def already_uploaded(self, episodes, repo):
        if isinstance(self._on_hub, Exception):
            raise self._on_hub
        return {dest for _, dest in episodes if dest in self._on_hub}

    def upload_episodes(self, batch, repo, private, message=None):
        self.calls.extend(dest for _, dest in batch)
        self.commits.append([dest for _, dest in batch])
        self.messages.append(message)
        if self._hang:
            import time
            time.sleep(0.5)  # outlives the patched attempt timeout, not the suite
        if len(self.calls) <= self._fail_times:
            raise self._error


class _Progressing:
    """A slow upload that keeps reporting progress — the healthy case."""

    def __init__(self, hf_module, total_s, tick_s=0.02):
        self._hf = hf_module
        self._total_s = total_s
        self._tick_s = tick_s
        self.calls = []

    def upload_episodes(self, batch, repo, private, message=None):
        self.calls.extend(dest for _, dest in batch)
        waited = 0.0
        while waited < self._total_s:
            time.sleep(self._tick_s)
            waited += self._tick_s
            self._hf.note_hub_activity()   # bytes are still moving


@pytest.fixture
def heartbeat(monkeypatch):
    """A working heartbeat source, driven by the stubs above.

    Replaces the real marks rather than the real installer: the watchdog only
    asks grabette.hf two things — is there a source, and how stale is it — so
    stubbing those two is the whole surface, with no huggingface_hub in the loop.
    """
    from grabette import hf as hf_module

    stamp = {"t": time.monotonic()}
    monkeypatch.setattr(hf_module, "heartbeat_is_complete", lambda: True)
    monkeypatch.setattr(hf_module, "note_hub_activity",
                        lambda: stamp.__setitem__("t", time.monotonic()))
    monkeypatch.setattr(hf_module, "hub_activity_age_s",
                        lambda: time.monotonic() - stamp["t"])
    return hf_module


def _fast_watchdog(monkeypatch, stall_s=0.15):
    monkeypatch.setattr(main, "_UPLOAD_STALL_TIMEOUT_S", stall_s)
    monkeypatch.setattr(main, "_UPLOAD_WATCHDOG_POLL_S", 0.01)


def _upload(hf, cancelled=lambda: False, ep_dir="/tmp/ep"):
    return asyncio.run(main._upload_episode_batch(
        hf, [(ep_dir, "ep1/left")], "u/raw", False, cancelled))


def test_a_transient_failure_is_retried(monkeypatch):
    # One bad minute on the link must not cost every other device's completed
    # upload, which is what a single-attempt upload did.
    monkeypatch.setattr(main, "_UPLOAD_RETRY_BASE_S", 0.0)
    hf = _Hf(fail_times=2)

    _upload(hf)

    assert len(hf.calls) == 3


def test_retries_are_bounded_and_report_the_last_error(monkeypatch):
    monkeypatch.setattr(main, "_UPLOAD_RETRY_BASE_S", 0.0)
    hf = _Hf(fail_times=99)

    with pytest.raises(RuntimeError) as e:
        _upload(hf)

    assert len(hf.calls) == main._UPLOAD_MAX_ATTEMPTS
    assert "connection reset" in str(e.value)


class _Response:
    status_code = 429


class _HubHTTPError(Exception):
    """Shaped like huggingface_hub's HfHubHTTPError: the response rides along."""

    response = _Response()


def test_a_rate_limit_is_not_retried(monkeypatch):
    # The Hub's commit quota resets on the scale of an hour: retrying after 5s
    # only burns the attempts, then reports the quota as a network fault.
    monkeypatch.setattr(main, "_UPLOAD_RETRY_BASE_S", 0.0)
    hf = _Hf(fail_times=99, error=_HubHTTPError("429 Too Many Requests"))

    with pytest.raises(main._RateLimited) as e:
        _upload(hf)

    assert len(hf.calls) == 1
    assert "rate limit" in str(e.value) and "429 Too Many Requests" in str(e.value)


def test_a_rate_limit_is_recognised_through_a_wrapping_exception():
    try:
        try:
            raise _HubHTTPError("429")
        except _HubHTTPError as inner:
            raise RuntimeError("commit failed") from inner
    except RuntimeError as outer:
        assert main._is_rate_limited(outer)
    assert not main._is_rate_limited(ConnectionResetError("reset"))


def test_a_looping_exception_chain_does_not_hang_the_rate_limit_check():
    e = RuntimeError("loops")
    e.__cause__ = e   # what `raise e from e` leaves behind
    assert not main._is_rate_limited(e)


def test_a_silent_attempt_is_abandoned_instead_of_waiting_forever(monkeypatch, heartbeat):
    # THE regression: an upload that never returns left the device pinned as
    # "uploading" in the fleet forever. It must give up and report. _Hf(hang=True)
    # sleeps without ever reporting progress, which is what "wedged" looks like.
    _fast_watchdog(monkeypatch)
    monkeypatch.setattr(main, "_UPLOAD_RETRY_BASE_S", 0.0)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)

    with pytest.raises(RuntimeError) as e:
        _upload(_Hf(hang=True))

    assert "no Hub activity" in str(e.value)


def test_a_slow_but_progressing_upload_is_never_abandoned(monkeypatch, heartbeat):
    # The requirement, and the reason the bound is not on elapsed time: this
    # upload runs many times longer than the stall budget and must still finish.
    # An elapsed-time cap of any value fails this test as soon as the link is
    # slower than the throughput that value assumed.
    _fast_watchdog(monkeypatch, stall_s=0.15)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)
    hf = _Progressing(heartbeat, total_s=1.0)   # ~7x the stall budget

    _upload(hf)   # must not raise

    assert hf.calls == ["ep1/left"]


def test_the_stall_clock_starts_at_the_submit(monkeypatch, heartbeat):
    # xet hashes locally before it sends anything, so an upload's first mark can
    # come well after the submit. Judged against a mark left over from some
    # earlier, unrelated Hub call, such an upload would be abandoned before it
    # ever got its chance — so the submit must reset the clock.
    _fast_watchdog(monkeypatch, stall_s=0.3)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)

    class _LateFirstByte:
        def __init__(self):
            self.calls = []

        def upload_episodes(self, batch, repo, private, message=None):
            self.calls.extend(dest for _, dest in batch)
            time.sleep(0.15)                 # hashing: nothing on the wire yet
            heartbeat.note_hub_activity()    # first bytes
            time.sleep(0.15)

    heartbeat.note_hub_activity()
    time.sleep(0.4)   # staler than the whole stall budget, before we submit
    hf = _LateFirstByte()

    _upload(hf)   # must not raise

    assert hf.calls == ["ep1/left"]


def test_a_heartbeat_source_that_appears_late_is_picked_up(monkeypatch):
    # The source is installed in the WORKER thread (HuggingFaceClient._get_api),
    # so on the process's FIRST upload it does not exist yet when the wait starts.
    # Reading it once up front would silently put that one upload on the blind
    # bound — and installing it from the event loop instead would import the
    # hf_xet extension there, stalling the daemon's poll.
    from grabette import hf as hf_module

    stamp = {"t": time.monotonic()}
    asks = {"n": 0}

    def complete():
        asks["n"] += 1
        return asks["n"] > 1

    monkeypatch.setattr(hf_module, "heartbeat_is_complete", complete)
    monkeypatch.setattr(hf_module, "note_hub_activity",
                        lambda: stamp.__setitem__("t", time.monotonic()))
    monkeypatch.setattr(hf_module, "hub_activity_age_s",
                        lambda: time.monotonic() - stamp["t"])
    _fast_watchdog(monkeypatch, stall_s=0.05)
    # Large enough that the blind path could never produce this failure.
    monkeypatch.setattr(main, "_UPLOAD_BLIND_ATTEMPT_TIMEOUT_S", 3600.0)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)

    with pytest.raises(RuntimeError) as e:
        _upload(_Hf(hang=True))

    assert "no Hub activity" in str(e.value), "never left the blind bound"


def test_without_a_heartbeat_source_the_watchdog_falls_back_to_elapsed_time(monkeypatch):
    # No progress signal means silence proves nothing. Falling back to elapsed
    # time reintroduces the false positive, which is why it is a fallback and
    # not the mechanism — but no bound at all is the original bug.
    from grabette import hf as hf_module
    monkeypatch.setattr(hf_module, "heartbeat_is_complete", lambda: False)
    monkeypatch.setattr(main, "_UPLOAD_BLIND_ATTEMPT_TIMEOUT_S", 0.05)
    monkeypatch.setattr(main, "_UPLOAD_WATCHDOG_POLL_S", 0.01)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)

    with pytest.raises(RuntimeError) as e:
        _upload(_Hf(hang=True))

    assert "no progress signal available" in str(e.value)


def test_a_cancel_during_backoff_does_not_wait_it_out(monkeypatch):
    # A cancel is the operator trying to free the device; making them sit out a
    # retry delay is the opposite of what it is for.
    monkeypatch.setattr(main, "_UPLOAD_RETRY_BASE_S", 30.0)
    hf = _Hf(fail_times=99)

    with pytest.raises(main._CommandCancelled):
        _upload(hf, cancelled=lambda: len(hf.calls) >= 1)

    assert len(hf.calls) == 1


class _Wedged:
    """An upload that hangs until released, like the real xet stall: the
    worker thread sits in upload_folder and nothing can interrupt it."""

    def __init__(self, on_start=lambda: None):
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = []
        self._on_start = on_start

    def already_uploaded(self, episodes, repo):
        return set()

    def upload_episodes(self, batch, repo, private, message=None):
        self.calls.extend(dest for _, dest in batch)
        self._on_start()
        self.started.set()
        self.release.wait(timeout=10)


def test_a_cancel_during_a_wedged_attempt_frees_the_command(monkeypatch, heartbeat):
    # The bug this guards: a cancel was checked only before an attempt and
    # during the backoff, never DURING one. An attempt wedged while the
    # heartbeat stayed fresh (an open dashboard polling whoami did that) held
    # the command, and the relay's serial worker with it, until a reboot.
    monkeypatch.setattr(main, "_UPLOAD_STALL_TIMEOUT_S", 3600.0)  # never trips
    monkeypatch.setattr(main, "_UPLOAD_WATCHDOG_POLL_S", 0.01)
    hf = _Wedged()
    try:
        t0 = time.monotonic()
        with pytest.raises(main._CommandCancelled):
            _upload(hf, cancelled=hf.started.is_set)
        assert time.monotonic() - t0 < 2.0
        assert hf.calls == ["ep1/left"], "a cancelled attempt must not be retried"
        assert main._stalled_uploads == 1, "the abandoned thread still holds a worker"
    finally:
        hf.release.set()
    time.sleep(0.2)
    assert main._stalled_uploads == 0, "the slot comes back once the thread ends"


def test_a_cancel_of_an_already_finished_attempt_counts_no_stall(monkeypatch, heartbeat):
    # The thread may finish between the last poll and the cancel check; then
    # nothing is left running and nothing may stay counted.
    monkeypatch.setattr(main, "_UPLOAD_WATCHDOG_POLL_S", 0.01)
    hf = _Hf(hang=True)  # returns after 0.5s
    state = {"n": 0}

    def cancelled():
        # False for the pre-attempt check, True from the first poll tick on.
        state["n"] += 1
        return state["n"] > 1

    with pytest.raises(main._CommandCancelled):
        _upload(hf, cancelled=cancelled)
    time.sleep(0.8)

    assert main._stalled_uploads == 0


def test_the_relay_command_reports_cancelled_when_cancelled_mid_upload(
        tmp_path, monkeypatch, heartbeat):
    from grabette.cancel import get_cancel_registry

    monkeypatch.setattr(main, "_UPLOAD_STALL_TIMEOUT_S", 3600.0)
    monkeypatch.setattr(main, "_UPLOAD_WATCHDOG_POLL_S", 0.01)
    _make_episode(tmp_path, "ep1")
    # The cancel lands while the attempt is in flight, as the fleet sends it.
    hf = _Wedged(on_start=lambda: get_cancel_registry().cancel(["cmd1"]))
    try:
        res = _run_upload(tmp_path, ["ep1"], hf, monkeypatch)
    finally:
        hf.release.set()
        get_cancel_registry().clear("cmd1")

    assert res["status"] == "cancelled"
    assert res["uploaded"] == []


# --- 3. incomplete episodes are screened out BEFORE the upload ---------------

class _Tm:
    def __init__(self, root):
        self.root = root

    def episode_dir(self, eid):
        return self.root / eid


def _make_episode(root, eid, *, complete=True):
    from grabette.episode_check import _FRAME_SIDECARS, REQUIRED_FILES

    ep = root / eid
    ep.mkdir(parents=True)
    for name in REQUIRED_FILES:
        if not complete and name == "dcam_calib_offline.json":
            continue
        (ep / name).write_bytes(b"x")
    for name in _FRAME_SIDECARS:
        (ep / name).write_text('{"samples": [{"seq": 0}]}')
    (ep / "dcam_depth.mkv").write_bytes(b"x")
    return ep


def _run_upload(tmp_path, episode_ids, hf, monkeypatch):
    monkeypatch.setattr("grabette.app.routers.tasks.get_task_manager",
                        lambda: _Tm(tmp_path))
    monkeypatch.setattr("grabette.app.routers.huggingface.get_hf_client", lambda: hf)
    monkeypatch.setattr(main, "_daemon", object())
    monkeypatch.setattr(main, "_UPLOAD_RETRY_BASE_S", 0.0)
    return asyncio.run(main._handle_relay_command({
        "id": "cmd1", "type": "upload_episodes",
        "args": {"raw_repo": "u/raw", "role": "left", "episode_ids": episode_ids},
    }))


def test_an_episode_missing_its_calibration_is_never_uploaded(tmp_path, monkeypatch):
    # Pushing it is pure waste: the Space rejects it, and in a bimanual build it
    # drops the peer arm's good recording with it.
    _make_episode(tmp_path, "ep_ok")
    _make_episode(tmp_path, "ep_bad", complete=False)
    hf = _Hf()

    res = _run_upload(tmp_path, ["ep_ok", "ep_bad"], hf, monkeypatch)

    assert res["status"] == "ok"
    assert hf.calls == ["ep_ok/left"]
    # A build quietly assembled from a subset is the failure this accounting
    # exists to prevent — but the naming happens in `incomplete`, which the fleet
    # renders per episode, not a second time in the message.
    assert res["incomplete"] == [
        {"episode_id": "ep_bad", "role": "left", "missing": ["dcam_calib_offline.json"]}]
    assert res["message"] == "uploaded 1 episode(s); skipped 1 that cannot be converted"


def test_nothing_convertible_fails_immediately(tmp_path, monkeypatch):
    # THE regression: uploading zero episodes and letting the build discover it
    # has nothing to convert half an hour later, after every other device pushed.
    _make_episode(tmp_path, "ep_bad", complete=False)
    hf = _Hf()

    res = _run_upload(tmp_path, ["ep_bad"], hf, monkeypatch)

    assert res["status"] == "error"
    assert hf.calls == []
    assert res["message"] == "none of this device's 1 episode(s) can be converted"
    assert res["incomplete"][0]["missing"] == ["dcam_calib_offline.json"]


def test_a_complete_batch_uploads_untouched(tmp_path, monkeypatch):
    _make_episode(tmp_path, "ep1")
    _make_episode(tmp_path, "ep2")
    hf = _Hf()

    res = _run_upload(tmp_path, ["ep1", "ep2"], hf, monkeypatch)

    assert res["status"] == "ok"
    assert hf.commits == [["ep1/left", "ep2/left"]]
    assert res["incomplete"] == [] and "message" not in res


def test_episodes_share_a_commit_per_batch(tmp_path, monkeypatch):
    # THE regression: one commit per episode per device hit the Hub's commit
    # quota (320/hour) on a single bimanual build.
    for eid in ("ep1", "ep2", "ep3"):
        _make_episode(tmp_path, eid)
    monkeypatch.setattr(main, "_UPLOAD_BATCH_EPISODES", 2)
    hf = _Hf()

    res = _run_upload(tmp_path, ["ep1", "ep2", "ep3"], hf, monkeypatch)

    assert res["status"] == "ok" and res["uploaded"] == ["ep1", "ep2", "ep3"]
    assert hf.commits == [["ep1/left", "ep2/left"], ["ep3/left"]]
    assert hf.messages == ["batch 1/2 (left)", "batch 2/2 (left)"]


def test_a_failed_batch_reports_only_earlier_batches_as_uploaded(tmp_path, monkeypatch):
    for eid in ("ep1", "ep2", "ep3"):
        _make_episode(tmp_path, eid)
    monkeypatch.setattr(main, "_UPLOAD_BATCH_EPISODES", 2)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)

    class _SecondFails(_Hf):
        def upload_episodes(self, batch, repo, private, message=None):
            super().upload_episodes(batch, repo, private, message)
            if len(self.commits) == 2:
                raise ConnectionResetError("reset")

    res = _run_upload(tmp_path, ["ep1", "ep2", "ep3"], _SecondFails(), monkeypatch)

    assert res["status"] == "error"
    assert res["uploaded"] == ["ep1", "ep2"]
    assert res["message"].startswith("upload failed for ep3:")


def test_episodes_already_on_the_hub_are_not_uploaded_again(tmp_path, monkeypatch):
    # Re-sending costs no commit, but it re-hashes every file on the SD card
    # first — minutes per episode with the device unable to record.
    for eid in ("ep1", "ep2", "ep3"):
        _make_episode(tmp_path, eid)
    hf = _Hf(on_hub={"ep1/left", "ep3/left"})

    res = _run_upload(tmp_path, ["ep1", "ep2", "ep3"], hf, monkeypatch)

    assert res["status"] == "ok"
    assert hf.commits == [["ep2/left"]]
    assert sorted(res["uploaded"]) == ["ep1", "ep2", "ep3"], "they ARE in the raw"


def test_a_failed_listing_uploads_everything(tmp_path, monkeypatch):
    for eid in ("ep1", "ep2"):
        _make_episode(tmp_path, eid)
    hf = _Hf(on_hub=ConnectionResetError("reset"))

    res = _run_upload(tmp_path, ["ep1", "ep2"], hf, monkeypatch)

    assert res["status"] == "ok"
    assert hf.commits == [["ep1/left", "ep2/left"]]


def test_an_absent_episode_is_still_reported_as_missing(tmp_path, monkeypatch):
    # Absent locally (deleted, never recorded here) stays distinct from present
    # but unconvertible — they need different fixes.
    _make_episode(tmp_path, "ep1")
    hf = _Hf()

    res = _run_upload(tmp_path, ["ep1", "gone"], hf, monkeypatch)

    assert res["missing"] == ["gone"] and res["incomplete"] == []


# --- 4. a stalled upload must never touch the capture path -------------------
# The point of this section: on a Pi, a thread that keeps running while the
# device records competes for CPU with the H.264 encoders and the OAK-D
# drainers. asyncio.to_thread would put it in the DEFAULT executor — the very
# pool the daemon's 50 Hz sensor poll and the OAK-D bring-up use. It must not.

@pytest.fixture(autouse=True)
def _reset_stall_counter():
    main._stalled_uploads = 0
    yield
    main._stalled_uploads = 0


def test_uploads_run_off_the_default_executor(monkeypatch):
    seen = {}

    class _Named:
        def upload_episodes(self, *a):
            seen["thread"] = threading.current_thread().name

    _upload(_Named())

    assert seen["thread"].startswith("hf-upload"), seen["thread"]


def test_a_stalled_upload_leaves_the_default_executor_free(monkeypatch, heartbeat):
    # The regression this guards: an abandoned upload holding a default-executor
    # worker starves the sensor poll and the OAK-D bring-up that share it.
    _fast_watchdog(monkeypatch, stall_s=0.05)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)
    monkeypatch.setattr(main, "_UPLOAD_RETRY_BASE_S", 0.0)

    async def _drive():
        with pytest.raises(RuntimeError):
            await main._upload_episode_batch(_Hf(hang=True), [("/tmp/ep", "ep1/left")],
                                             "u/raw", False, lambda: False)
        # While that thread is still running, work handed to the DEFAULT
        # executor must still be served immediately.
        return await asyncio.wait_for(
            asyncio.to_thread(lambda: threading.current_thread().name), timeout=1.0)

    name = asyncio.run(_drive())

    assert not name.startswith("hf-upload")
    assert main._stalled_uploads == 1  # counted, not forgotten


def test_a_stalled_thread_gives_its_slot_back_when_it_finishes(monkeypatch, heartbeat):
    _fast_watchdog(monkeypatch, stall_s=0.05)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)
    hf = _Hf(hang=True)  # sleeps 0.5s, i.e. finishes well after we give up

    with pytest.raises(RuntimeError):
        _upload(hf)
    assert main._stalled_uploads == 1

    time.sleep(1.0)  # the abandoned thread completes

    assert main._stalled_uploads == 0, "the done callback must release the slot"


def test_a_saturated_uploader_refuses_instead_of_queueing_silently(monkeypatch, heartbeat):
    # Queueing behind threads that cannot be interrupted looks exactly like the
    # original bug from the operator's seat: an upload that never progresses.
    monkeypatch.setattr(main, "_stalled_uploads", main._UPLOAD_WORKERS)
    hf = _Hf()

    with pytest.raises(RuntimeError) as e:
        _upload(hf)

    assert hf.calls == []
    assert "reboot" in str(e.value)


def test_a_saturated_uploader_does_not_queue_the_hub_listing(tmp_path, monkeypatch):
    # The listing goes through the same two-worker executor. Submitted behind
    # stalled threads, it would wait with nothing bounding it and the command
    # would never answer; skipped, the first batch reports the stall instead.
    _make_episode(tmp_path, "ep1")
    monkeypatch.setattr(main, "_stalled_uploads", main._UPLOAD_WORKERS)

    listed = []

    class _NoListing(_Hf):
        def already_uploaded(self, episodes, repo):
            listed.append(repo)   # an exception would be swallowed as best-effort
            return set()

    hf = _NoListing()
    res = _run_upload(tmp_path, ["ep1"], hf, monkeypatch)

    assert listed == [], "listing submitted to a saturated executor"
    assert res["status"] == "error" and "reboot" in res["message"]
    assert hf.calls == []


def test_repeated_stalls_leave_no_phantom_count(monkeypatch, heartbeat):
    # The count gates future uploads, so a leak of even one is a device that
    # slowly refuses to upload at all. Ordering the increment before the release
    # callback is what prevents it — a thread finishing in between would
    # otherwise decrement (clamped at 0) and let the increment linger forever.
    _fast_watchdog(monkeypatch, stall_s=0.02)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)

    for _ in range(3):
        with pytest.raises(RuntimeError):
            _upload(_Hf(hang=True))
        time.sleep(0.7)  # let the abandoned thread finish and release its slot

    assert main._stalled_uploads == 0


# --- 5. the whole chain: real marking logic + real clock + real watchdog -------

@pytest.fixture
def real_heartbeat(monkeypatch):
    """The real hf clock and the real xet updater; only completeness is forced.

    The tests above stub the marks to drive the watchdog in isolation. These two
    do the opposite: they exercise grabette.hf's actual progress logic through
    app/main.py's actual watchdog, so a change that breaks the JOIN between them
    — which each side's own tests would still pass — fails here.
    """
    from grabette import hf as hf_module

    monkeypatch.setattr(hf_module, "heartbeat_is_complete", lambda: True)
    monkeypatch.setattr(hf_module, "_last_activity", 0.0)
    monkeypatch.setattr(main, "_UPLOAD_WORKERS", 99)  # never hit the stall guard
    return hf_module


class _XetTick:
    """What hf_xet hands its progress callback."""

    def __init__(self, processed=0, transferred=0):
        self.total_bytes_completion_increment = processed
        self.total_transfer_bytes_completion_increment = transferred


def test_a_xet_transfer_that_ticks_without_moving_is_abandoned(monkeypatch,
                                                               real_heartbeat):
    # hf_xet ticks on a timer, so a wedged transfer keeps calling back. The whole
    # point of tying the mark to an increment is that this still gets caught.
    _fast_watchdog(monkeypatch, stall_s=0.15)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)
    updater = real_heartbeat._marking_updater(None)

    class _Wedged:
        def upload_episodes(self, batch, repo, private, message=None):
            for _ in range(40):          # 0.8s of ticking, nothing moving
                time.sleep(0.02)
                updater(_XetTick(), [])

    with pytest.raises(RuntimeError) as e:
        _upload(_Wedged())

    assert "no Hub activity" in str(e.value)


def test_a_xet_transfer_that_keeps_moving_is_not_abandoned(monkeypatch,
                                                           real_heartbeat):
    # The same shape, only the increments differ — and that alone must decide it.
    _fast_watchdog(monkeypatch, stall_s=0.15)
    monkeypatch.setattr(main, "_UPLOAD_MAX_ATTEMPTS", 1)
    updater = real_heartbeat._marking_updater(None)

    class _Moving:
        def __init__(self):
            self.calls = []

        def upload_episodes(self, batch, repo, private, message=None):
            self.calls.extend(dest for _, dest in batch)
            for _ in range(40):          # 0.8s, >5x the stall budget
                time.sleep(0.02)
                updater(_XetTick(transferred=65536), [])

    hf = _Moving()

    _upload(hf)   # must not raise

    assert hf.calls == ["ep1/left"]


# --- 6. the real client: one create_commit for the whole batch ----------------

def test_the_client_puts_a_whole_batch_in_one_commit(tmp_path, monkeypatch):
    from grabette import hf as hf_module

    for eid in ("ep1", "ep2"):
        _make_episode(tmp_path, eid)
    (tmp_path / "ep1" / ".git").mkdir()
    (tmp_path / "ep1" / ".git" / "HEAD").write_text("x")   # never committed

    class _Api:
        def __init__(self):
            self.commits = []

        def create_repo(self, *a, **k):
            pass

        def create_commit(self, **k):
            self.commits.append(k)

    api = _Api()
    client = hf_module.HuggingFaceClient()
    monkeypatch.setattr(client, "_get_api", lambda: api)

    client.upload_episodes([(tmp_path / "ep1", "ep1/left"), (tmp_path / "ep2", "ep2/left")],
                           "u/raw", commit_message="batch 1/1 (left)")

    assert len(api.commits) == 1
    assert api.commits[0]["commit_message"] == "batch 1/1 (left)"
    paths = sorted(op.path_in_repo for op in api.commits[0]["operations"])
    expected = sorted(f"{eid}/left/{p.relative_to(tmp_path / eid).as_posix()}"
                      for eid in ("ep1", "ep2")
                      for p in (tmp_path / eid).glob("**/*")
                      if p.is_file() and ".git" not in p.parts)
    assert paths == expected and expected


def test_the_client_recognises_what_is_already_on_the_hub(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from grabette import hf as hf_module

    def blob(data):
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

    for eid in ("same", "recalibrated", "partial", "big"):
        (tmp_path / eid).mkdir()
        (tmp_path / eid / "calib.json").write_bytes(b"new")
    (tmp_path / "partial" / "video.mp4").write_bytes(b"v" * 20)
    (tmp_path / "big" / "video.mp4").write_bytes(b"v" * 20)
    monkeypatch.setattr(hf_module, "_HASH_TO_SKIP_MAX_BYTES", 10)

    def entry(path, data, lfs=False):
        return SimpleNamespace(
            path=path, size=len(data), blob_id=blob(data),
            lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if lfs else None)

    tree = [
        entry("same/left/calib.json", b"new"),
        entry("recalibrated/left/calib.json", b"old"),   # same size, other content
        entry("partial/left/calib.json", b"new"),        # video never made it
        entry("big/left/calib.json", b"new", lfs=True),
        entry("big/left/video.mp4", b"x" * 20, lfs=True),  # too big to hash: size only
        SimpleNamespace(path="same/left"),                 # a folder
    ]

    class _Api:
        def list_repo_tree(self, *a, **k):
            return iter(tree)

    client = hf_module.HuggingFaceClient()
    monkeypatch.setattr(client, "_get_api", lambda: _Api())

    done = client.already_uploaded(
        [(tmp_path / eid, f"{eid}/left") for eid in ("same", "recalibrated", "partial", "big")],
        "u/raw")

    assert done == {"same/left", "big/left"}


def test_a_repo_that_does_not_exist_yet_has_nothing_uploaded(tmp_path, monkeypatch):
    from huggingface_hub.utils import RepositoryNotFoundError

    from grabette import hf as hf_module

    class _Api:
        def list_repo_tree(self, *a, **k):
            # Built without __init__: the real one insists on an httpx response.
            raise RepositoryNotFoundError.__new__(RepositoryNotFoundError)

    client = hf_module.HuggingFaceClient()
    monkeypatch.setattr(client, "_get_api", lambda: _Api())
    (tmp_path / "ep1").mkdir()
    (tmp_path / "ep1" / "f").write_bytes(b"x")

    assert client.already_uploaded([(tmp_path / "ep1", "ep1/left")], "u/raw") == set()
