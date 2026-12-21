"""Is a casquette episode complete enough to go into a dataset?"""

from __future__ import annotations

import json
from pathlib import Path

REQUIRED_FILES = ("metadata.json", "raw_video.mp4", "imu_data.json", "frame_timestamps.json")

VALID_VIDEO_TIMESTAMPS = "valid video timestamps"


def read_metadata(ep_dir: Path) -> dict | None:
    try:
        meta = json.loads((Path(ep_dir) / "metadata.json").read_text())
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def video_aligned(meta: dict) -> bool:
    alignment = meta.get("video_timestamp_alignment")
    return (meta.get("valid", True) is not False
            and not (isinstance(alignment, dict) and alignment.get("valid") is False))


def is_saving(ep_dir: Path) -> bool:
    from casquette.hardware.camera import VideoCapture

    return VideoCapture.is_finalizing(ep_dir)


def missing_files(ep_dir: Path) -> list[str]:
    """What keeps this episode out of a dataset ([] = fine)."""
    ep_dir = Path(ep_dir)
    missing = [f for f in REQUIRED_FILES if not (ep_dir / f).exists()]
    meta = read_metadata(ep_dir)
    if meta is None and "metadata.json" not in missing:
        missing.append("metadata.json (unreadable)")
    if meta is not None and not video_aligned(meta):
        missing.append(VALID_VIDEO_TIMESTAMPS)
    return missing
