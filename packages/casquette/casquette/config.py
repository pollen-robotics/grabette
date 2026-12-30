"""Configuration management using Pydantic Settings."""

from __future__ import annotations

import uuid
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings


def _stable_device_id() -> str:
    """Return a stable per-device id, persisted across restarts.

    Mirrors grabette's scheme but namespaced to casquette so the two daemons
    on a shared host don't collide. The fleet identifies a device by this id.
    """
    path = Path.home() / ".cache" / "casquette" / "device_id"
    if path.exists():
        return path.read_text().strip()
    did = f"casquette-{uuid.uuid4().hex[:8]}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(did)
    return did


# IMU sensors probed in order at start; the first that answers is used, so one
# image runs on either HAT (older BMI088, newer LSM6DSV16X) and on a device with
# neither. Each entry is (sensor, i2c_bus, driver_kwargs). On the casquette HAT
# both sit on bus 1 and the BMI088 gyro is strapped high (0x69, the driver
# default), so no address override is needed.
DEFAULT_IMU_CANDIDATES: list[tuple[str, int, dict]] = [
    ("lsm6dsv16x", 1, {}),
    ("bmi088", 1, {}),
]


class Settings(BaseSettings):
    # extra="ignore" so a stray/mis-prefixed .env key doesn't kill startup.
    model_config = {
        "env_prefix": "CASQUETTE_",
        "env_file": ".env",
        "extra": "ignore",
    }

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # Backend
    backend: str = "auto"  # "auto", "mock", or "rpi"

    # Data
    data_dir: Path = Path.home() / "casquette-data"
    # Recording is refused below this much free space on the data card (same
    # threshold as grabette): a take that runs the card dry corrupts the episode.
    min_free_disk_gb: float = 2.0

    # Camera
    camera_fps: int = 46
    camera_resolution_w: int = 1296
    camera_resolution_h: int = 972
    # Fixed exposure (microseconds). 8 ms is short enough to freeze
    # typical head + hand motion for ArUco detection without going so
    # dark that the auto-gain has to amplify noise into the image.
    # Set to 0 to fall back to libcamera's auto-exposure (longer
    # exposures in dim scenes — visibly more motion blur).
    camera_exposure_us: int = 8000
    camera_buffer_count: int = 10

    # IMU. imu_hz is the capture/poll target (BMI088 polls at it; the LSM6DSV16X
    # ignores it for pacing and runs its FIFO at 240 Hz). Override the probe list
    # per unit via CASQUETTE_IMU_CANDIDATES (JSON; hex addrs as decimal).
    imu_hz: int = 200
    imu_candidates: list[tuple[str, int, dict]] = DEFAULT_IMU_CANDIDATES

    # Device identification. Empty device_id → resolved to a stable persisted
    # id (~/.cache/casquette/device_id); empty device_name → hostname.
    device_id: str = ""
    device_name: str = ""

    # Fleet relay — cloud-orchestrated multi-device sync via the fleet Space.
    # The device connects OUTBOUND to relay_url, authenticates with its local
    # HF token, and polls for group start/stop commands. Empty token / disabled
    # / unreachable → the device just runs solo (fleet is best-effort).
    relay_url: str = "https://pollen-robotics-grabette-fleet.hf.space"
    relay_enabled: bool = True

    # Logging
    log_level: str = "INFO"

    @field_validator("device_id", mode="before")
    @classmethod
    def _resolve_device_id(cls, v: str) -> str:
        return v or _stable_device_id()

    @field_validator("device_name", mode="before")
    @classmethod
    def _resolve_device_name(cls, v: str) -> str:
        if v:
            return v
        import socket

        return socket.gethostname()


settings = Settings()
