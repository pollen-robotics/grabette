"""Bench Hub upload throughput on a grabette, one hf-xet configuration at a time.

Answers: is a fleet upload bound by the network, the SD card or the CPU, and
does an hf-xet setting (or turning xet off) make it faster?

Each mode uploads the SAME synthetic episodes through the real code path
(grabette.hf.HuggingFaceClient.upload_episodes, i.e. what the fleet's
upload_episodes command runs) and reports time split into the local hashing
phase and the commit phase (xet/LFS transfer + commit), plus CPU, SD reads,
network bytes and peak RSS.

Why synthetic data: xet and LFS both deduplicate. Uploading a real episode twice
transfers ~nothing the second time, so every mode gets FRESH random bytes laid
out like a real episode (same file names and sizes). Random bytes are
incompressible, like the H.264 / FFV1 files they stand in for. The files are
flushed and evicted from the page cache before each upload, so they are read
back from the SD card like a real episode recorded earlier.

Run on the device, with the grabette service running but idle (no recording):
    cd ~/grabette/packages/grabette   # wherever the repo lives on the Pi
    uv run python scripts/upload_bench.py
Options: --modes xet,lfs  --copies 3  --episode <dir>  --repo <ns/name>
         --delete-repo (deletes the bench repo at the end; it is private).
Needs free space for one mode's copies at a time (copies x episode size).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Environment of each mode. Applied to a FRESH interpreter per mode, because
# huggingface_hub and hf_xet read these once, at import.
MODES = {
    "xet": {},                                              # today's default
    "lfs": {"HF_HUB_DISABLE_XET": "1"},                     # plain HTTP LFS
    "xet-nocomp": {"HF_XET_XORB_COMPRESSION_POLICY": "none"},  # skip LZ4 on video
    "xet-c4": {"HF_XET_FIXED_UPLOAD_CONCURRENCY": "4"},     # no adaptive concurrency
}

EPISODES_DIR = Path.home() / "grabette-data" / "episodes"
_WRITE_CHUNK = 8 * 1024 * 1024


# --- Linux counters (None elsewhere, e.g. when trying the script on a laptop) --

def _proc_read_bytes() -> int | None:
    """Bytes this process actually read from storage (page-cache hits excluded)."""
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def _net_tx_bytes() -> int | None:
    """Bytes sent on every interface but loopback. System-wide, not per process."""
    try:
        lines = Path("/proc/net/dev").read_text().splitlines()[2:]
    except OSError:
        return None
    total = 0
    for line in lines:
        iface, data = line.split(":", 1)
        if iface.strip() != "lo":
            total += int(data.split()[8])   # 9th field = transmitted bytes
    return total


# --- synthetic episodes ----------------------------------------------------

def _layout(episode: Path) -> list[tuple[str, int]]:
    """(relative path, size) of every file in a real episode."""
    return [(p.relative_to(episode).as_posix(), p.stat().st_size)
            for p in sorted(episode.rglob("*")) if p.is_file()]


def _write_random(path: Path, size: int) -> None:
    """Write `size` random bytes, flush them to disk, then drop them from the page
    cache so the upload reads them from the card. fadvise needs no root."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        left = size
        while left:
            n = min(left, _WRITE_CHUNK)
            f.write(os.urandom(n))
            left -= n
        f.flush()
        os.fsync(f.fileno())
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _make_episodes(layout, root: Path, copies: int) -> list[Path]:
    dirs = []
    for i in range(copies):
        d = root / f"ep{i:02d}"
        for rel, size in layout:
            _write_random(d / rel, size)
        dirs.append(d)
    return dirs


# --- child: one mode, one fresh interpreter ----------------------------------

def _child(args) -> None:
    """Upload the episodes in args.dirs and print one JSON line of measurements."""
    from grabette.hf import HuggingFaceClient

    hf = HuggingFaceClient()
    api = hf._get_api()   # cached on the client, so the patch below is what upload uses

    # upload_episodes hashes every file (CommitOperationAdd) and THEN calls
    # create_commit; timing that call splits the two phases.
    marks = {}
    real_commit = api.create_commit

    def timed_commit(*a, **kw):
        marks["commit_start"] = time.monotonic()
        return real_commit(*a, **kw)

    api.create_commit = timed_commit

    episodes = [(Path(d), f"{args.mode}/{Path(d).name}") for d in args.dirs]
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    rd0, tx0 = _proc_read_bytes(), _net_tx_bytes()
    t0 = time.monotonic()
    hf.upload_episodes(episodes, args.repo, private=True,
                       commit_message=f"upload_bench {args.mode}")
    t1 = time.monotonic()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    rd1, tx1 = _proc_read_bytes(), _net_tx_bytes()

    def delta(a, b):
        return None if a is None or b is None else b - a

    print(json.dumps({
        "mode": args.mode,
        "total_s": t1 - t0,
        "hash_s": marks.get("commit_start", t1) - t0,
        "commit_s": t1 - marks.get("commit_start", t1),
        "cpu_s": (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime),
        "disk_read_bytes": delta(rd0, rd1),
        "net_tx_bytes": delta(tx0, tx1),
        # ru_maxrss is KiB on Linux, bytes on macOS.
        "peak_rss_mb": ru1.ru_maxrss / (1024 if sys.platform == "linux" else 1024 ** 2),
    }))


# --- parent ------------------------------------------------------------------

def _latest_episode() -> Path:
    eps = sorted(p for p in EPISODES_DIR.iterdir() if p.is_dir()) if EPISODES_DIR.is_dir() else []
    if not eps:
        sys.exit(f"no episode in {EPISODES_DIR}; pass --episode")
    return eps[-1]


def _mb(n) -> str:
    return "-" if n is None else f"{n / 1e6:.0f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modes", default=",".join(MODES),
                    help=f"comma-separated, among {', '.join(MODES)}")
    ap.add_argument("--episode", type=Path,
                    help="real episode whose layout to mirror (default: newest)")
    ap.add_argument("--copies", type=int, default=3,
                    help="episodes per upload, all in one commit like the fleet")
    ap.add_argument("--repo", help="dataset repo (default: <you>/grabette-upload-bench-<time>)")
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "grabette-data" / "upload-bench",
                    help="where synthetic episodes are written; keep it on the SD card")
    ap.add_argument("--delete-repo", action="store_true",
                    help="delete the bench repo when done")
    # Internal: one mode in a fresh interpreter.
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", help=argparse.SUPPRESS)
    ap.add_argument("--dirs", nargs="*", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        _child(args)
        return

    modes = args.modes.split(",")
    unknown = set(modes) - set(MODES)
    if unknown:
        sys.exit(f"unknown mode(s): {', '.join(sorted(unknown))}")

    from grabette.hf import HuggingFaceClient

    api = HuggingFaceClient()._get_api()
    repo = args.repo or (f"{api.whoami()['name']}/grabette-upload-bench-"
                         f"{datetime.now():%Y%m%d-%H%M}")
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)

    episode = args.episode or _latest_episode()
    layout = _layout(episode)
    payload = args.copies * sum(size for _, size in layout)
    print(f"layout of {episode}: {len(layout)} files, "
          f"{payload / 1e6:.0f} MB per upload ({args.copies} copies)")
    print(f"repo: https://huggingface.co/datasets/{repo} (private)\n")

    results = []
    for mode in modes:
        root = args.work_dir / mode
        shutil.rmtree(root, ignore_errors=True)
        print(f"[{mode}] writing synthetic episodes...", flush=True)
        dirs = _make_episodes(layout, root, args.copies)
        print(f"[{mode}] uploading...", flush=True)
        env = {**os.environ, **MODES[mode]}
        proc = subprocess.run(
            [sys.executable, __file__, "--child", "--mode", mode, "--repo", repo,
             "--dirs", *map(str, dirs)],
            env=env, stdout=subprocess.PIPE, text=True)   # stderr = live logs
        shutil.rmtree(root, ignore_errors=True)
        if proc.returncode != 0:
            print(f"[{mode}] FAILED (exit {proc.returncode}), see the log above")
            continue
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(r)
        print(f"[{mode}] {payload / 1e6 / r['total_s']:.1f} MB/s overall", flush=True)

    shutil.rmtree(args.work_dir, ignore_errors=True)

    print(f"\npayload {payload / 1e6:.0f} MB per mode")
    print(f"{'mode':<11} {'total s':>8} {'hash s':>7} {'commit s':>9} {'MB/s':>6} "
          f"{'commit MB/s':>12} {'CPU %':>6} {'SD rd MB':>9} {'net tx MB':>10} {'RSS MB':>7}")
    for r in results:
        print(f"{r['mode']:<11} {r['total_s']:>8.0f} {r['hash_s']:>7.0f} {r['commit_s']:>9.0f} "
              f"{payload / 1e6 / r['total_s']:>6.1f} "
              f"{payload / 1e6 / max(r['commit_s'], 1e-9):>12.1f} "
              # CPU % of ONE core: 100 = one core busy for the whole upload.
              f"{100 * r['cpu_s'] / r['total_s']:>6.0f} "
              f"{_mb(r['disk_read_bytes']):>9} {_mb(r['net_tx_bytes']):>10} "
              f"{r['peak_rss_mb']:>7.0f}")

    out = Path(f"upload_bench_{datetime.now():%Y%m%d-%H%M}.json")
    out.write_text(json.dumps({"repo": repo, "episode": str(episode), "copies": args.copies,
                               "payload_bytes": payload, "results": results}, indent=2))
    print(f"\nresults saved to {out}")

    if args.delete_repo:
        api.delete_repo(repo, repo_type="dataset")
        print(f"deleted {repo}")


if __name__ == "__main__":
    main()
