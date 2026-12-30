"""Task, session and episode management for capture data.

--------------------------------------------------------------------------
PROVENANCE
  Copied from grabette/task.py (develop @0cb3453) for the casquette fleet
  prototype (copy-first-then-share). Casquette is a PURE fleet peer:
  camera + BMI088 IMU only, writing raw_video.mp4 + imu_data.json.

  Deviations from the grabette original (keep in sync until extracted to a
  shared package):
    * EpisodeInfo.angle_sample_count and all angle-sensor references removed
      (casquette has no angle sensor).
    * OAK-D detection dropped: has_imu keys off imu_data.json only (no
      oakd_imu.json; the imu_sample_count fallback via meta["oakd"] is gone).
    * Data-dir default sourced from casquette.config.settings.data_dir
      instead of a hard-coded ~/grabette-data.

  The full public interface the fleet + command dispatcher rely on is
  preserved verbatim (method names and semantics): episode_id_for,
  Task/Session/Episode models, TaskManager with get_or_create_task,
  create_episode, register_episode, discard_pending_episode, report_tasks,
  revision, rename_task, delete_task_by_name, delete_episode,
  set_episode_members / set_episodes_members, active-task getters/setters,
  the ephemeral session lock, tasks.json persistence + legacy sessions.json
  migration, and the episode archive/download helpers.
--------------------------------------------------------------------------

Vocabulary (shared with the casquette fleet):
  * Task    — a type of action to perform. A named basket of episodes that
              realize that action. Persisted in tasks.json.
  * Session — a recording session: a run of several episodes recorded
              together for one task. On the device this is an ephemeral
              runtime lock (announce "upcoming episodes → task X" + count);
              the authoritative cross-device session record lives in the
              fleet. Not persisted here.
  * Episode — an individual capture (raw_video.mp4 + imu_data.json). Belongs
              to exactly one task, optionally recorded within a session.

Episode directories are flat under episodes/.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel

from casquette.config import settings
from casquette.episode_check import video_aligned

logger = logging.getLogger(__name__)

UNASSIGNED_ID = "unassigned"


# What an episode id may look like: a plain directory name (episode_id_for
# makes "YYYYMMDD_HHMMSS"). Anything else is refused by TaskManager.episode_dir.
_EPISODE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def episode_id_for(ts: datetime) -> str:
    """Canonical episode-id format, derived from a UTC instant.

    Exposed so a synchronized group start can derive the SAME episode id on
    every device from the shared T0, instead of each device stamping its own
    wall-clock time — which would drift apart by however long each device
    took to actually receive and process the start command.
    """
    return ts.astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S")


# ── Models ────────────────────────────────────────────────────────────

class EpisodeInfo(BaseModel):
    episode_id: str
    created_at: str
    duration_seconds: float = 0.0
    frame_count: int = 0
    imu_sample_count: int = 0
    has_video: bool = False
    has_imu: bool = False


class TaskInfo(BaseModel):
    id: str
    name: str
    description: str = ""
    created_at: str
    episode_ids: list[str] = []
    episode_count: int = 0
    total_duration: float = 0.0


class TaskDetail(TaskInfo):
    episodes: list[EpisodeInfo] = []


# ── TaskManager ────────────────────────────────────────────────────────

class TaskManager:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or settings.data_dir
        self.episodes_dir = self.data_dir / "episodes"
        self._registry_path = self.data_dir / "tasks.json"
        self._legacy_registry_path = self.data_dir / "sessions.json"
        self._tasks: list[dict] = []
        self.active_task_id: str = UNASSIGNED_ID
        # Runtime session (a recording run for a task) — not persisted.
        self._session_active: bool = False
        self._session_task_id: str | None = None
        self._session_count: int = 0
        # Episode whose directory exists but which hasn't been filed into a
        # task yet — i.e. a capture in progress.
        # (episode_id, task_id, members, signature). It's registered on stop, so
        # a half-started/aborted capture never shows up in the task or its count.
        # members/signature (from the fleet at start) let this device be the
        # durable source of truth for who recorded each episode.
        self._pending_episode: tuple[str, str | None, dict | None, list | None] | None = None
        # Bumped on every _save (i.e. every mutation). The relay watches it to
        # know when to re-report this device's tasks to the fleet.
        self._revision: int = 0
        # The last take this device was part of, reported to the fleet on the
        # heartbeat (see last_episode_issues): (episode_id, start_failed). Not
        # persisted — the fleet only cares about the take that just happened.
        self._last_take: tuple[str, bool] | None = None
        self._last_issues: tuple[str, list[str]] | None = None  # cache

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

        self._load()
        self._migrate_legacy()
        self._ensure_unassigned()
        self._save()

    # ── Persistence ───────────────────────────────────────────────────

    def _load(self) -> None:
        # Clean-cut rename sessions.json → tasks.json: adopt an existing
        # legacy registry once, then _save() persists it under the new name.
        path = self._registry_path if self._registry_path.exists() else self._legacy_registry_path
        if path.exists():
            try:
                data = json.loads(path.read_text())
                # Legacy files use the "sessions" key; new ones use "tasks".
                self._tasks = data.get("tasks", data.get("sessions", []))
            except (json.JSONDecodeError, KeyError):
                logger.warning("Corrupt task registry, starting fresh")
                self._tasks = []
        else:
            self._tasks = []

    def _save(self) -> None:
        # Every mutation goes through _save, so bumping here gives a cheap
        # change-signal: the relay reports tasks to the fleet only when this
        # revision moves (see RelayClient), instead of resending on every beat.
        self._revision += 1
        data = {"tasks": self._tasks}
        tmp = self._registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.rename(self._registry_path)

    # ── Migration ─────────────────────────────────────────────────────

    def _migrate_legacy(self) -> None:
        """Move old sessions/{id} dirs to episodes/{id} and register them."""
        legacy_dir = self.data_dir / "sessions"
        if not legacy_dir.is_dir():
            return

        migrated_ids = []
        for d in sorted(legacy_dir.iterdir()):
            if d.is_dir():
                dest = self.episodes_dir / d.name
                if not dest.exists():
                    shutil.move(str(d), str(dest))
                    migrated_ids.append(d.name)
                    logger.info("Migrated legacy capture %s → episodes/", d.name)

        if migrated_ids:
            # Add migrated episodes to Unassigned
            unassigned = self._find_task(UNASSIGNED_ID)
            if unassigned is None:
                self._ensure_unassigned()
                unassigned = self._find_task(UNASSIGNED_ID)
            existing = set(unassigned["episode_ids"])
            for eid in migrated_ids:
                if eid not in existing:
                    unassigned["episode_ids"].append(eid)
            self._save()

        # Remove legacy dir if empty
        try:
            legacy_dir.rmdir()
            logger.info("Removed empty legacy sessions/ directory")
        except OSError:
            pass  # Not empty, leave it

    def _ensure_unassigned(self) -> None:
        if self._find_task(UNASSIGNED_ID) is None:
            self._tasks.insert(0, {
                "id": UNASSIGNED_ID,
                "name": "Unassigned",
                "description": "",
                "created_at": "20250101_000000",
                "episode_ids": [],
            })

    def _find_task(self, task_id: str) -> dict | None:
        for t in self._tasks:
            if t["id"] == task_id:
                return t
        return None

    # ── Episode operations ────────────────────────────────────────────

    def episode_dir(self, episode_id: str) -> Path:
        """Directory of an episode. Raises ValueError for an id that is not a
        plain name (episode ids are timestamps, see episode_id_for): ids come
        from the dashboard and from fleet commands, and a crafted one such as
        "../.." must never reach shutil.rmtree outside episodes_dir."""
        if not isinstance(episode_id, str) or not _EPISODE_ID_RE.match(episode_id):
            raise ValueError(f"Invalid episode id: {episode_id!r}")
        return self.episodes_dir / episode_id

    def create_episode(
        self,
        task_id: str | None = None,
        episode_id: str | None = None,
        members: dict | None = None,
        signature: list | None = None,
    ) -> str:
        """Create a new episode directory for a capture about to start.

        episode_id defaults to the current wall-clock time, but a caller
        doing a synchronized group start should pass episode_id_for(T0)
        explicitly — every device in the group then creates a directory with
        the SAME name, even though each one actually creates it whenever it
        happens to process the start command (which can differ by up to the
        fleet poll interval), because they all derive it from the same T0
        rather than from their own local creation time.

        The episode is NOT filed into a task yet — that happens in
        register_episode() once the capture finishes and its files are
        written, so an in-progress or aborted capture never appears in the
        task or its count. The intended target task is remembered and
        resolved at registration time.
        """
        episode_id = episode_id or episode_id_for(datetime.now(timezone.utc))
        ep_dir = self.episode_dir(episode_id)
        ep_dir.mkdir(parents=True, exist_ok=True)
        self._pending_episode = (episode_id, task_id, members, signature)
        return episode_id

    def register_episode(self, episode_id: str | None = None) -> None:
        """File the just-finished episode into its task and bump the count.

        Called after stop_capture has written the episode's files. Resolves
        the target: an active session's task wins, else the task_id passed to
        create_episode, else the active task, else Unassigned. Idempotent and
        a no-op if there's no pending episode.
        """
        pending = self._pending_episode
        self._pending_episode = None
        if pending is None:
            return
        eid, task_id, members, signature = pending
        if episode_id is not None and episode_id != eid:
            eid = episode_id

        if self._session_active and self._session_task_id:
            target_id = self._session_task_id
        else:
            target_id = task_id or self.active_task_id
        target = self._find_task(target_id) or self._find_task(UNASSIGNED_ID)
        if eid not in target["episode_ids"]:
            target["episode_ids"].append(eid)
        # Persist who recorded this episode (role → {device_id, name}) and the
        # task's device signature, captured from the fleet at start. This makes
        # the device the durable source of truth: relogging it under a new HF
        # account still surfaces the task and names its (possibly offline) peers.
        if signature:
            target["device_signature"] = list(signature)
        if members:
            target.setdefault("episode_members", {})[eid] = members
        self.active_task_id = target["id"]
        if self._session_active:
            self._session_count += 1
        self._last_take = (eid, False)
        self._save()

    @property
    def pending_episode_id(self) -> str | None:
        """The episode a capture in progress is writing to, if any."""
        return self._pending_episode[0] if self._pending_episode else None

    def delete_all_episodes(self) -> int:
        """Delete every filed episode and every named task (they would all be
        empty). Leaves a pending capture alone. Returns how many were deleted."""
        count = 0
        for t in self._tasks:
            for eid in t["episode_ids"]:
                ep_dir = self.episode_dir(eid)
                if ep_dir.exists():
                    shutil.rmtree(ep_dir)
                    count += 1
            t["episode_ids"] = []
            t.pop("episode_members", None)
        self._tasks = [t for t in self._tasks if t["id"] == UNASSIGNED_ID]
        self.active_task_id = UNASSIGNED_ID
        self._save()
        return count

    def discard_pending_episode(self, start_failed: bool = False) -> None:
        """Drop a pending (created-but-never-registered) episode, removing its
        directory. Used when a capture fails to start so no empty episode is
        left behind.

        start_failed=True when the capture was SUPPOSED to run but could not
        start (as opposed to a start cancelled before T0): the take is then
        reported to the fleet with the "start_failed" issue, so the operator
        learns this device is missing from it."""
        pending = self._pending_episode
        self._pending_episode = None
        if pending is None:
            return
        if start_failed:
            self._last_take = (pending[0], True)
        ep_dir = self.episode_dir(pending[0])
        if ep_dir.exists():
            shutil.rmtree(ep_dir, ignore_errors=True)

    # ── Session (runtime recording-run lock) ──────────────────────────

    def start_session(self, task_id: str) -> None:
        target = self._find_task(task_id)
        if target is None:
            raise FileNotFoundError(f"Task {task_id} not found")
        self._session_active = True
        self._session_task_id = task_id
        self._session_count = 0
        self.active_task_id = task_id

    def stop_session(self) -> None:
        self._session_active = False
        self._session_task_id = None
        self._session_count = 0

    def get_session_status(self) -> dict:
        task_name = None
        if self._session_task_id:
            t = self._find_task(self._session_task_id)
            if t:
                task_name = t.get("name")
        return {
            "active": self._session_active,
            "task_id": self._session_task_id,
            "task_name": task_name,
            "count": self._session_count,
        }

    def get_episode(self, episode_id: str) -> EpisodeInfo:
        ep_dir = self.episode_dir(episode_id)
        if not ep_dir.exists():
            raise FileNotFoundError(f"Episode {episode_id} not found")
        return self._get_episode_info(episode_id)

    def delete_episode(self, episode_id: str) -> None:
        ep_dir = self.episode_dir(episode_id)
        if not ep_dir.exists():
            raise FileNotFoundError(f"Episode {episode_id} not found")

        # Remove from whichever task contains it. If that empties a named task,
        # drop the task too — an empty task has no reason to exist (and, being
        # unreported, the fleet couldn't otherwise reach it to delete it). This
        # is what makes orphan cleanup that removes a task's last episode also
        # remove the now-empty task, instead of leaving a 0-episode ghost.
        for t in self._tasks:
            if episode_id in t["episode_ids"]:
                t["episode_ids"].remove(episode_id)
                t.get("episode_members", {}).pop(episode_id, None)
                if t["id"] != UNASSIGNED_ID and not t["episode_ids"]:
                    self._tasks.remove(t)
                break

        shutil.rmtree(ep_dir)
        self._save()

    def _apply_episode_members(self, episode_id: str, members: dict,
                               device_signature: list | None = None) -> bool:
        """Merge members into the episode's entry on the task that holds it,
        WITHOUT saving. Backfills the task's device signature if it has none yet.
        Returns False if the episode isn't on this device."""
        if not members or not episode_id:
            return False
        for t in self._tasks:
            if episode_id in t.get("episode_ids", []):
                t.setdefault("episode_members", {}).setdefault(episode_id, {}).update(members)
                if device_signature and not t.get("device_signature"):
                    t["device_signature"] = list(device_signature)
                return True
        return False

    def set_episode_members(self, episode_id: str, members: dict,
                            device_signature: list | None = None) -> bool:
        """Backfill who recorded an episode (role → {device_id, name}) on the task
        that holds it — used to repair episodes recorded before members were
        persisted. MERGES into any existing members (so partial repairs from
        different devices accumulate). No-op (returns False) if the episode isn't
        on this device."""
        if self._apply_episode_members(episode_id, members, device_signature):
            self._save()
            return True
        return False

    def set_episodes_members(self, entries: list[dict],
                             device_signature: list | None = None) -> int:
        """Batch backfill: entries = [{"episode_id": str, "members": {...}}, …].
        Applies every entry present on this device and saves ONCE. Returns how
        many episodes were updated locally (absent ones are skipped)."""
        n = 0
        for e in entries or []:
            if self._apply_episode_members(e.get("episode_id"), e.get("members") or {},
                                           device_signature):
                n += 1
        if n:
            self._save()
        return n

    def create_episodes_archive(self, episode_ids: list[str]) -> Path:
        """Pack these episodes into one tar file and return its path (the
        caller deletes it).

        Not gzipped: the video is already compressed, and gzip on the Pi Zero
        2W only burns CPU for nothing. Written on the data card, not in /tmp:
        /tmp is a RAM tmpfs on Debian Trixie, and a multi-hundred-MB archive
        there would eat the 416 MB the service lives in."""
        fd, name = tempfile.mkstemp(prefix=".download-", suffix=".tar", dir=self.data_dir)
        archive_path = Path(name)
        try:
            with os.fdopen(fd, "wb") as f, tarfile.open(fileobj=f, mode="w") as tar:
                for episode_id in episode_ids:
                    ep_dir = self.episode_dir(episode_id)
                    if ep_dir.exists():
                        tar.add(ep_dir, arcname=episode_id)
        except BaseException:
            archive_path.unlink(missing_ok=True)  # card full mid-write: no leftover
            raise
        return archive_path

    def _get_episode_info(self, episode_id: str) -> EpisodeInfo:
        ep_dir = self.episode_dir(episode_id)
        video_path = ep_dir / "raw_video.mp4"
        imu_path = ep_dir / "imu_data.json"

        duration = 0.0
        frame_count = 0
        imu_sample_count = 0
        meta_path = ep_dir / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            duration = meta.get("duration_seconds", 0.0)
            frame_count = meta.get("frame_count", 0)
            imu_sample_count = meta.get("imu_sample_count", 0)

        return EpisodeInfo(
            episode_id=episode_id,
            created_at=episode_id,
            duration_seconds=duration,
            frame_count=frame_count,
            imu_sample_count=imu_sample_count,
            has_video=video_path.exists(),
            has_imu=imu_path.exists(),
        )

    def last_episode_issues(self) -> tuple[str, list[str]] | None:
        """(episode id, issues) of the last take, for the fleet heartbeat.

        Issues: "start_failed" (the capture never started — nothing recorded),
        "metadata" (no readable metadata.json), "camera" (0 video frames),
        "imu" (0 IMU samples), "video_sync". Empty list = take saved fine. None when there is
        no take to report (none yet, or the episode was since deleted).
        Call only once the take's files are written (i.e. not while capturing).
        """
        if self._last_take is None:
            return None
        eid, start_failed = self._last_take
        if start_failed:
            return (eid, ["start_failed"])
        ep_dir = self.episode_dir(eid)
        if not ep_dir.exists():
            return None
        if self._last_issues is None or self._last_issues[0] != eid:
            self._last_issues = (eid, self._episode_issues(ep_dir))
        return self._last_issues

    @staticmethod
    def _episode_issues(ep_dir: Path) -> list[str]:
        try:
            meta = json.loads((ep_dir / "metadata.json").read_text())
        except (OSError, ValueError):
            return ["metadata"]
        issues = []
        if not meta.get("frame_count"):
            issues.append("camera")
        if not meta.get("imu_sample_count"):
            issues.append("imu")
        if not video_aligned(meta):
            issues.append("video_sync")
        return issues

    def revision(self) -> int:
        """Monotonic counter bumped on every task-registry change. The relay
        re-reports tasks to the fleet only when this moves (cheap change-signal)."""
        return self._revision

    def report_tasks(self) -> list[dict]:
        """Snapshot of this device's recorded tasks for the fleet to aggregate.

        The device is the durable source of truth for tasks and who recorded
        each episode. On connect it hands this to the fleet, which merges the
        reports from all connected devices by task name — so any operator sees
        the tasks and can name each episode's peers, even ones now offline.

        Skips Unassigned and empty tasks (a task with no episodes has no reason
        to exist).

        Episodes are GROUPED by their membership combination (a task's episodes
        almost always share the same devices), so the members map is sent once
        per group instead of once per episode — keeping the report compact even
        for tasks with a long recording history.
        """
        out: list[dict] = []
        for t in self._tasks:
            if t["id"] == UNASSIGNED_ID or not t.get("episode_ids"):
                continue
            members_by_ep = t.get("episode_members", {})
            groups: dict[tuple, dict] = {}
            for eid in t["episode_ids"]:
                m = members_by_ep.get(eid, {})
                key = tuple(sorted((role, w.get("device_id")) for role, w in m.items()))
                g = groups.get(key)
                if g is None:
                    g = groups[key] = {"members": m, "episode_ids": []}
                g["episode_ids"].append(eid)
            out.append({
                "name": t["name"],
                "description": t.get("description", ""),
                "device_signature": t.get("device_signature", []),
                "groups": list(groups.values()),
            })
        return out

    # ── Task operations ────────────────────────────────────────────────

    def create_task(self, name: str, description: str = "") -> str:
        task_id = uuid4().hex[:8]
        created_at = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self._tasks.append({
            "id": task_id,
            "name": name,
            "description": description,
            "created_at": created_at,
            "episode_ids": [],
        })
        self._save()
        return task_id

    def get_or_create_task(self, name: str) -> str:
        """Resolve a task by exact name match, creating one if none exists.

        Task ids are per-device UUIDs with no meaning across devices, so a
        shared task name (e.g. from a fleet-dispatched group capture) is the
        only stable join key: each device independently resolves the same
        name to its own local task, created on first use.
        """
        for t in self._tasks:
            if t["name"] == name:
                return t["id"]
        return self.create_task(name)

    def get_task(self, task_id: str) -> TaskInfo:
        t = self._find_task(task_id)
        if t is None:
            raise FileNotFoundError(f"Task {task_id} not found")
        return self._to_task_info(t)

    def get_task_detail(self, task_id: str) -> TaskDetail:
        t = self._find_task(task_id)
        if t is None:
            raise FileNotFoundError(f"Task {task_id} not found")
        return self._to_task_detail(t)

    def update_task(self, task_id: str, name: str | None = None, description: str | None = None) -> TaskInfo:
        t = self._find_task(task_id)
        if t is None:
            raise FileNotFoundError(f"Task {task_id} not found")
        if task_id == UNASSIGNED_ID:
            raise ValueError("Cannot modify the Unassigned task")
        if name is not None:
            t["name"] = name
        if description is not None:
            t["description"] = description
        self._save()
        return self._to_task_info(t)

    def delete_task(self, task_id: str) -> None:
        if task_id == UNASSIGNED_ID:
            raise ValueError("Cannot delete the Unassigned task")
        t = self._find_task(task_id)
        if t is None:
            raise FileNotFoundError(f"Task {task_id} not found")

        # Move episodes back to Unassigned
        unassigned = self._find_task(UNASSIGNED_ID)
        for eid in t["episode_ids"]:
            if eid not in unassigned["episode_ids"]:
                unassigned["episode_ids"].append(eid)

        self._tasks.remove(t)
        self._save()

    # ── Fleet-driven ops, keyed by task NAME ───────────────────────────
    # The fleet aggregates tasks across devices by name (it doesn't know local
    # ids), so edit/delete it dispatches reference the task by name. All are
    # idempotent (absent → no-op) so a command that reaches a device which never
    # had the task, or already applied it, still succeeds.

    def _find_task_by_name(self, name: str) -> dict | None:
        for t in self._tasks:
            if t["id"] != UNASSIGNED_ID and t.get("name") == name:
                return t
        return None

    def rename_task(self, name: str, new_name: str | None = None,
                    description: str | None = None,
                    device_signature: list | None = None) -> bool:
        """Update a task's name/description (and optionally backfill its device
        signature) by name. Returns False if absent."""
        t = self._find_task_by_name(name)
        if t is None:
            return False
        if new_name:
            t["name"] = new_name
        if description is not None:
            t["description"] = description
        if device_signature is not None:
            t["device_signature"] = list(device_signature)
        self._save()
        return True

    def delete_task_by_name(self, name: str) -> bool:
        """Delete a task AND its recorded episodes (files + registry) by name.
        Unlike delete_task(), episodes are removed, not moved to Unassigned —
        the fleet's "delete task" means the recordings go too. Returns False if
        the task isn't present on this device."""
        t = self._find_task_by_name(name)
        if t is None:
            return False
        members = t.get("episode_members", {})
        for eid in list(t.get("episode_ids", [])):
            ep_dir = self.episode_dir(eid)
            if ep_dir.exists():
                shutil.rmtree(ep_dir, ignore_errors=True)
            members.pop(eid, None)
        self._tasks.remove(t)
        self._save()
        return True

    def list_tasks(self) -> list[TaskDetail]:
        return [self._to_task_detail(t) for t in self._tasks]

    def move_episodes(self, episode_ids: list[str], target_task_id: str) -> None:
        target = self._find_task(target_task_id)
        if target is None:
            raise FileNotFoundError(f"Target task {target_task_id} not found")

        for eid in episode_ids:
            # Remove from current task
            for t in self._tasks:
                if eid in t["episode_ids"]:
                    t["episode_ids"].remove(eid)
                    break
            # Add to target
            if eid not in target["episode_ids"]:
                target["episode_ids"].append(eid)

        self._save()

    # ── Helpers ────────────────────────────────────────────────────────

    def _to_task_info(self, t: dict) -> TaskInfo:
        episodes = [
            self._get_episode_info(eid)
            for eid in t["episode_ids"]
            if self.episode_dir(eid).exists()
        ]
        return TaskInfo(
            id=t["id"],
            name=t["name"],
            description=t.get("description", ""),
            created_at=t["created_at"],
            episode_ids=t["episode_ids"],
            episode_count=len(episodes),
            total_duration=sum(e.duration_seconds for e in episodes),
        )

    def _to_task_detail(self, t: dict) -> TaskDetail:
        episodes = [
            self._get_episode_info(eid)
            for eid in t["episode_ids"]
            if self.episode_dir(eid).exists()
        ]
        return TaskDetail(
            id=t["id"],
            name=t["name"],
            description=t.get("description", ""),
            created_at=t["created_at"],
            episode_ids=t["episode_ids"],
            episode_count=len(episodes),
            total_duration=sum(e.duration_seconds for e in episodes),
            episodes=episodes,
        )


# Process-wide record store — a device has a single capture pipeline, so one
# TaskManager. Grabette keeps this in its tasks router; casquette's fleet
# prototype defers the local UI/router, so the singleton lives here and the
# fleet command dispatcher reaches it via get_task_manager().
_task_manager: "TaskManager | None" = None


def get_task_manager() -> "TaskManager":
    global _task_manager
    if _task_manager is None:
        _task_manager = TaskManager()
    return _task_manager
