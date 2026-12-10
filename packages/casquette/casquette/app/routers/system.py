from __future__ import annotations

import asyncio
import logging
import os
import platform
import re
import socket
import subprocess

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from casquette.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/system", tags=["system"])

# Exact command the sudoers drop-in (`make install-poweroff`) grants the service
# user. The check, the rule and the dispatch must use this identical string.
_POWEROFF_CMD = ("/usr/bin/systemctl", "poweroff")
# USB webcam mode (`make install-webcam` installs the script and its grant).
# Where the script is absent, the dashboard hides the switch.
_WEBCAM_MODE_SCRIPT = "/usr/local/bin/casquette-mode"
_WEBCAM_CMD = (_WEBCAM_MODE_SCRIPT, "webcam")

# A runas list then the commands of one `sudo -l` entry: "(root) NOPASSWD: /x y".
_SUDO_ENTRY_RE = re.compile(r"^\s*\(([^)]*)\)\s*(.*)$")
# One leading tag of a command: "NOPASSWD: ", "SETENV: "…
_SUDO_TAG_RE = re.compile(r"^([A-Z_]+):\s*(.*)$")

# Keeps the pending dispatch referenced: the loop holds tasks weakly.
_pending_sudo: set[asyncio.Task] = set()


@router.get("/info")
def system_info():
    info = {
        "hostname": socket.gethostname(),
        "platform": platform.machine(),
        "python": platform.python_version(),
    }

    # IP address
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        info["ip"] = s.getsockname()[0]
        s.close()
    except Exception:
        info["ip"] = "unknown"

    # Disk usage — of the card recordings land on, measured the same way as the
    # backend's free-space gate, with that gate's threshold, so the dashboard
    # can show how close the device is to refusing a start.
    from casquette.disk import GB, LOW_FACTOR, free_bytes, total_bytes

    free, total = free_bytes(settings.data_dir), total_bytes(settings.data_dir)
    if free is not None and total is not None:
        info["disk_total_gb"] = round(total / GB, 1)
        info["disk_free_gb"] = round(free / GB, 1)
        info["disk_min_free_gb"] = settings.min_free_disk_gb
        # Below this the dashboard warns (orange): one threshold, defined here.
        info["disk_low_gb"] = settings.min_free_disk_gb * LOW_FACTOR

    # CPU temperature (RPi)
    try:
        temp = open("/sys/class/thermal/thermal_zone0/temp").read().strip()
        info["cpu_temp_c"] = round(int(temp) / 1000, 1)
    except Exception:
        pass

    # Power: vcgencmd get_throttled → "0x0" when healthy.
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                             text=True, timeout=2).stdout
        info["throttled"] = out.strip().split("=", 1)[1] if "=" in out else None
    except Exception:
        info["throttled"] = None

    # Memory: the Pi Zero 2W has 512 MB, and running short is what wedges the camera.
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, rest = line.partition(":")
                mem[key] = int(rest.split()[0])
        info["mem_total_mb"] = round(mem["MemTotal"] / 1024)
        info["mem_available_mb"] = round(mem["MemAvailable"] / 1024)
    except Exception:
        pass

    try:
        with open("/proc/uptime") as f:
            info["uptime_s"] = int(float(f.read().split()[0]))
    except Exception:
        pass

    from casquette.hardware.pisugar import read_battery_percent, read_power_plugged

    battery = read_battery_percent()
    if battery is not None:
        info["battery_pct"] = round(battery)
        plugged = read_power_plugged()
        if plugged is not None:
            info["battery_charging"] = plugged

    info["webcam_mode_available"] = os.access(_WEBCAM_MODE_SCRIPT, os.X_OK)
    info["device_id"] = settings.device_id
    info["device_name"] = settings.device_name
    info["relay_url"] = settings.relay_url
    return info


def sudo_grants_without_password(listing: str, cmd: tuple[str, ...]) -> bool:
    """Whether a `sudo -l` listing lets this user run ``cmd`` as root without a
    password: a NOPASSWD entry for ALL, the exact command, or the program with
    any arguments. (Same as grabette's system router.)"""
    full, program = " ".join(cmd), cmd[0]
    for line in listing.splitlines():
        entry = _SUDO_ENTRY_RE.match(line)
        if not entry:
            continue
        users = entry.group(1).split(":")[0]
        if not {u.strip() for u in users.split(",")} & {"root", "ALL"}:
            continue
        nopasswd = False
        for item in entry.group(2).split(","):
            item = item.strip()
            while tag := _SUDO_TAG_RE.match(item):
                if tag.group(1) in ("NOPASSWD", "PASSWD"):
                    nopasswd = tag.group(1) == "NOPASSWD"
                item = tag.group(2)
            if nopasswd and item in ("ALL", full, program):
                return True
    return False


async def _sudo_without_password(cmd: tuple[str, ...]) -> bool:
    try:
        proc = await asyncio.create_subprocess_exec(
            "sudo", "-n", "-l",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return False
    out, _ = await proc.communicate()
    return proc.returncode == 0 and sudo_grants_without_password(
        out.decode(errors="replace"), cmd)


async def _sudo_after(cmd: tuple[str, ...], delay_s: float) -> None:
    await asyncio.sleep(delay_s)
    proc = await asyncio.create_subprocess_exec(
        "sudo", "-n", *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    if proc.returncode != 0:
        logger.error("%s failed: %s", " ".join(cmd), err.decode(errors="replace").strip())


@router.post("/shutdown")
async def system_shutdown():
    """Cleanly power off the Pi. Refused while a recording runs, is scheduled
    (fleet group start) or is still being saved (video mux): each would lose
    the episode. Fired after a short delay so the reply reaches the browser."""
    from casquette.app.routers.tasks import is_busy
    from casquette.hardware.camera import VideoCapture

    if is_busy():
        raise HTTPException(status_code=409, detail="A recording is in progress or scheduled")
    if VideoCapture.mux_in_progress():
        raise HTTPException(status_code=409,
                            detail="The last recording is still being saved, try again in a few seconds")
    if not await _sudo_without_password(_POWEROFF_CMD):
        raise HTTPException(
            status_code=500,
            detail="Shutdown not permitted. Run 'make install-poweroff' on the device.",
        )
    # poweroff only halts the OS — the PiSugar UPS would keep the board powered.
    # Arm it to cut its 5V rail once the OS has had time to halt. No-op without
    # a PiSugar.
    from casquette.hardware.pisugar import cut_power

    if not cut_power(30):
        logger.warning("PiSugar power cut not armed (no PiSugar / I2C?); OS halt only")
    task = asyncio.create_task(_sudo_after(_POWEROFF_CMD, 1.0))
    _pending_sudo.add(task)
    task.add_done_callback(_pending_sudo.discard)
    return {"status": "shutting_down"}


@router.post("/webcam-mode")
async def system_webcam_mode():
    """Switch to USB webcam mode: this service (dashboard included) stops and
    the Pi becomes a plain UVC webcam on its USB data port. Back with a reboot
    or `sudo casquette-mode normal`. Refused, as a shutdown, while a recording
    runs, is scheduled or is still being saved: stopping would lose it."""
    from casquette.app.routers.tasks import is_busy
    from casquette.hardware.camera import VideoCapture

    if not os.access(_WEBCAM_MODE_SCRIPT, os.X_OK):
        raise HTTPException(status_code=404,
                            detail="Webcam mode not installed. Run 'make install-webcam' on the device.")
    if is_busy():
        raise HTTPException(status_code=409, detail="A recording is in progress or scheduled")
    if VideoCapture.mux_in_progress():
        raise HTTPException(status_code=409,
                            detail="The last recording is still being saved, try again in a few seconds")
    if not await _sudo_without_password(_WEBCAM_CMD):
        raise HTTPException(
            status_code=500,
            detail="Switch not permitted. Run 'make install-webcam' on the device.",
        )
    task = asyncio.create_task(_sudo_after(_WEBCAM_CMD, 1.0))
    _pending_sudo.add(task)
    task.add_done_callback(_pending_sudo.discard)
    return {"status": "switching"}


@router.websocket("/logs/ws")
async def stream_logs(ws: WebSocket):
    """Stream journalctl logs for the casquette service."""
    await ws.accept()
    try:
        proc = await asyncio.create_subprocess_exec(
            "journalctl", "-u", "casquette", "-f", "-n", "50", "--no-pager",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            await ws.send_text(line.decode(errors="replace").rstrip())
    except WebSocketDisconnect:
        pass
    except FileNotFoundError:
        await ws.send_text("journalctl not available")
    finally:
        try:
            proc.kill()
        except Exception:
            pass


@router.post("/update")
async def system_update():
    """Pull latest code from git and signal restart."""
    try:
        result = await asyncio.create_subprocess_exec(
            "git", "pull", "--ff-only",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await result.communicate()
        return {
            "status": "ok" if result.returncode == 0 else "error",
            "output": stdout.decode(errors="replace").strip(),
            "error": stderr.decode(errors="replace").strip() if result.returncode != 0 else None,
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}
