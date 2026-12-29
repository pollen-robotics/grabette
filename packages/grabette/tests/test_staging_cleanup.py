"""Removing episodes from the staging repo (grabette/staging.py).

The staging repo is a cache, but it can also hold the only copy left of an
episode, so what matters most here is what is NOT removed: an episode still on
the device and in no finished build, a file another episode shares, or anything
at all when the episodes folder looks lost rather than emptied.

The Hub is an in-memory stand-in: no network, no token.
"""
import json
import sys
import time
from types import SimpleNamespace

import pytest

from grabette import staging
from grabette.staging import StagingUploader, clean_repo

STAGING, RAW, TARGET = "me/grabette-staging-dev-1", "me/ds-raw", "me/ds"


class FakeHub:
    """repo -> {path: content}, plus the LFS contents ever pushed to it."""

    def __init__(self, **_):
        self.repos, self.lfs, self.squashed = {}, {}, []
        self.fail_delete = False

    def push(self, repo, *paths, content=None):
        for p in paths:
            sha = content or f"sha-{p}"
            self.repos.setdefault(repo, {})[p] = sha
            self.lfs.setdefault(repo, set()).add(sha)

    def episodes(self, repo):
        return {p.split("/")[0] for p in self.repos[repo]}

    def repo_exists(self, repo, repo_type):
        return repo in self.repos

    def file_exists(self, repo, path, repo_type):
        return path in self.repos.get(repo, {})

    def list_repo_tree(self, repo, recursive, repo_type):
        folders = [SimpleNamespace(path=e) for e in self.episodes(repo)]
        return folders + [SimpleNamespace(path=p, blob_id="b", lfs=SimpleNamespace(sha256=s))
                          for p, s in self.repos[repo].items()]

    def create_commit(self, repo, repo_type, operations, commit_message):
        for op in operations:
            assert op.is_folder and op.path_in_repo.endswith("/")
            self.repos[repo] = {p: s for p, s in self.repos[repo].items()
                                if not p.startswith(op.path_in_repo)}

    def list_lfs_files(self, repo, repo_type):
        return [SimpleNamespace(file_oid=s) for s in sorted(self.lfs[repo])]

    def super_squash_history(self, repo, repo_type):
        self.squashed.append(repo)

    def permanently_delete_lfs_files(self, repo, files, repo_type):
        if self.fail_delete:
            raise OSError("hub down")
        self.lfs[repo] -= {f.file_oid for f in files}


@pytest.fixture
def hub():
    h = FakeHub()
    for e in ("ep1", "ep2", "ep3"):
        h.push(STAGING, f"{e}/raw_video.mp4", f"{e}/imu_data.json")
    return h


def request(deleted=(), builds=None):
    return {"deleted": list(deleted), "builds": builds or {}}


# --- on the Hub ------------------------------------------------------------------

def test_a_deleted_episode_leaves_the_repo_and_its_history(hub):
    clean_repo(hub, STAGING, request(["ep1"]))
    assert hub.episodes(STAGING) == {"ep2", "ep3"}
    assert not any("ep1" in s for s in hub.lfs[STAGING])
    assert hub.squashed == [STAGING]


def test_a_file_shared_with_a_kept_episode_is_kept(hub):
    hub.push(STAGING, "ep1/dcam_mask.png", "ep2/dcam_mask.png", content="same-mask")
    clean_repo(hub, STAGING, request(["ep1"]))
    assert "same-mask" in hub.lfs[STAGING]


def test_a_finished_builds_episodes_leave_the_staging_repo_only(hub):
    hub.push(RAW, "ep1/right/raw_video.mp4", "ep2/right/raw_video.mp4")
    hub.push(TARGET, "meta/info.json")
    before = dict(hub.repos[RAW])
    assert clean_repo(hub, STAGING, request(builds={RAW: ["ep1", "ep2"]})) == [RAW]
    assert hub.episodes(STAGING) == {"ep3"}
    assert hub.repos[RAW] == before


def test_an_episode_the_raw_repo_lacks_is_kept(hub):
    hub.push(RAW, "ep1/right/raw_video.mp4")
    hub.push(TARGET, "meta/info.json")
    clean_repo(hub, STAGING, request(builds={RAW: ["ep1", "ep2"]}))
    assert hub.episodes(STAGING) == {"ep2", "ep3"}


@pytest.mark.parametrize("on_hub", [RAW, TARGET])
def test_an_unfinished_build_or_one_without_its_raw_repo_removes_nothing(hub, on_hub):
    # RAW only: still converting, or failed. TARGET only: the raw repo is gone.
    hub.push(on_hub, "ep1/right/raw_video.mp4", "meta/info.json")
    assert clean_repo(hub, STAGING, request(builds={RAW: ["ep1"]})) == []
    assert hub.episodes(STAGING) == {"ep1", "ep2", "ep3"}
    assert not hub.squashed


def test_a_cleanup_that_failed_halfway_finishes_on_the_next_run(hub):
    hub.fail_delete = True
    with pytest.raises(OSError):
        clean_repo(hub, STAGING, request(["ep1"]))
    hub.fail_delete = False
    clean_repo(hub, STAGING, request(["ep1"]))
    assert not any("ep1" in s for s in hub.lfs[STAGING])
    assert hub.episodes(STAGING) == {"ep2", "ep3"}


def test_nothing_staged_yet_is_not_an_error():
    assert clean_repo(FakeHub(), STAGING, request(["ep1"])) == []


# --- on the device -----------------------------------------------------------------

def clean_child(script):
    return lambda request_file, device_id: [sys.executable, "-c", script, str(request_file)]


# Answers that every build asked about is finished.
FINISHED = clean_child("import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); "
                       "r=json.loads(p.read_text()); "
                       "p.write_text(json.dumps({'finished': list(r['builds'])}))")
FAIL = clean_child("import sys; sys.exit(3)")


@pytest.fixture
def device(tmp_path, monkeypatch):
    monkeypatch.setattr(staging, "_CLEAN_PERIOD_S", 0.0)
    for e in ("ep1", "ep2"):
        (tmp_path / "episodes" / e).mkdir(parents=True)
    (tmp_path / "state.json").write_text(json.dumps(
        {"enabled_at": 1.0, "staged": ["ep1", "ep2", "gone"]}))

    def make(clean_cmd=FINISHED, pause=lambda: False):
        return StagingUploader(tmp_path / "episodes", "dev-1", should_pause=pause,
                               is_complete=lambda ep: True, clean_cmd=clean_cmd,
                               state_file=tmp_path / "state.json")
    return make


def run_once(up):
    up.step()
    assert up.current == "cleanup"
    end = time.monotonic() + 10
    while up.current and time.monotonic() < end:
        time.sleep(0.02)
        up.step()
        if up._cleaning is None:
            return
    assert up._cleaning is None


def test_an_episode_deleted_from_the_device_is_cleaned_once(device):
    up = device()
    assert up._clean_request() == {"deleted": ["gone"], "builds": {}}
    run_once(up)
    assert up.staged == {"ep1", "ep2"}
    assert up._clean_request() is None


def test_a_lost_episodes_folder_never_empties_the_staging_repo(device, tmp_path):
    up = device()
    for e in ("ep1", "ep2"):
        (tmp_path / "episodes" / e).rmdir()
    assert up._clean_request() is None
    (tmp_path / "episodes").rmdir()
    assert up._clean_request() is None


def test_a_finished_build_is_forgotten_but_its_episodes_are_not_staged_again(device):
    up = device()
    up.note_build(RAW, ["ep1", "never-staged"])
    assert up._clean_request()["builds"] == {RAW: ["ep1"]}
    run_once(up)
    assert "ep1" in up.staged
    assert up._clean_request() is None


def test_a_noted_build_survives_a_restart(device):
    device().note_build(RAW, ["ep1"])
    assert device()._clean_request()["builds"] == {RAW: ["ep1"]}


def test_a_build_never_seen_finished_is_dropped_after_a_day(device):
    up = device()
    up.note_build(RAW, ["ep1"])
    up._builds[RAW]["at"] -= staging._BUILD_WAIT_S + 1
    assert up._clean_request()["builds"] == {}


def test_a_failed_cleanup_is_tried_again(device):
    up = device(clean_cmd=FAIL)
    run_once(up)
    assert "gone" in up.staged
    assert up._clean_request() == {"deleted": ["gone"], "builds": {}}


def test_no_cleanup_starts_during_a_recording(device):
    up = device(pause=lambda: True)
    up.step()
    assert up.current is None
