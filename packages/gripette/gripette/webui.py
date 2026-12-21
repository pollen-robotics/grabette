"""Gripette dashboard — a tiny, isolated status page.

Answers "is the gripette OK?" at a glance, laid out like the grabette
dashboard's Overview: live camera view, 3D model following the motors,
device and health cards, service state and journal tail — plus Restart-service
and Power-off buttons (sudoers-gated, see `make install-web`), Open/Close
buttons that move the gripper through the same gRPC API, and on GripetteOS a
server / USB-webcam mode switch (gripette-mode, sudoers-gated by the image).

Design constraints (why this looks the way it does):
  - SEPARATE process from the gripette service: a UI bug can never take down
    the gripper, and the page survives to report a dead/wedged service.
  - Strictly PULL-based: zero work when no browser is open. No background
    polling threads, no persistent camera stream.
  - Plain stdlib http.server: no new dependencies on the Pi Zero 2W.
  - The 3D viewer loads the light urdf/gripette_<hand>_viewer/ model (~4 MB,
    built by scripts/simplify_viewer_model.py), which the browser caches, and
    reads motor positions through ReadMotors — the service answers it from its
    position cache, so the viewer adds no traffic on the motor bus.
  - Health is measured through the SAME gRPC API the eval client uses
    (Ping / ReadMotors / StreamState), so "the page shows an image" proves
    the real pipeline end-to-end. Camera frames are grabbed one at a time
    (stream → first frame → cancel) and cached for FRAME_CACHE_S so several
    viewers cost at most ~1 capture/s on the service.

Run:  python -m gripette.webui      (or via systemd/gripette-web.service)
"""

import json
import logging
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import grpc

from .config import settings
from .proto import gripper_pb2, gripper_pb2_grpc

logger = logging.getLogger(__name__)

WEB_PORT = int(os.environ.get("GRIPPER_WEB_PORT", "8000"))
# The gripette gRPC service on this same device.
GRPC_TARGET = f"127.0.0.1:{os.environ.get('GRIPPER_PORT', '50051')}"
GRPC_TIMEOUT_S = 2.0
# Frame grabs ride the service's capture timeout (5 s) + margin.
FRAME_TIMEOUT_S = 8.0
# One grab serves all viewers + status polls within this window.
FRAME_CACHE_S = 1.0
JOURNAL_LINES = 25
STATIC_DIR = Path(__file__).parent / "static"
URDF_DIR = Path(__file__).resolve().parent.parent / "urdf"
# Same per-device env file as the service (EnvironmentFile=/etc/gripette/env).
HAND = os.environ.get("GRIPPER_HAND", "right")
# The meshes only change with a new checkout; let the browser keep them.
URDF_MAX_AGE_S = 86400
URDF_TYPES = {".stl": "model/stl", ".urdf": "application/xml"}
# The network name is a subprocess call; it barely changes, so don't spawn
# one per status poll on the Pi Zero.
NETWORK_CACHE_S = 30.0

# Exact commands granted by the sudoers drop-in (make install-web). The
# pre-check, the sudoers rule, and the dispatch must use these identical
# strings or the NOPASSWD match fails (same pattern as grabette).
RESTART_CMD = ("/usr/bin/systemctl", "restart", "gripette")
POWEROFF_CMD = ("/usr/bin/systemctl", "poweroff")
# Server / USB-webcam mode switch: GripetteOS ships gripette-mode and the
# matching sudoers grant. Where the script is absent, the dashboard hides the
# switch.
MODE_SCRIPT = "/usr/local/bin/gripette-mode"
MODE_CMDS = {m: (MODE_SCRIPT, m) for m in ("server", "webcam")}


# ---------------------------------------------------------------------------
# gRPC client (lazy singleton — grpc channels are thread-safe and reconnect
# on their own when the service restarts)
# ---------------------------------------------------------------------------

_stub_lock = threading.Lock()
_stub: gripper_pb2_grpc.GripperServiceStub | None = None


def stub() -> gripper_pb2_grpc.GripperServiceStub:
    global _stub
    with _stub_lock:
        if _stub is None:
            channel = grpc.insecure_channel(GRPC_TARGET)
            _stub = gripper_pb2_grpc.GripperServiceStub(channel)
        return _stub


def _rpc_error_detail(e: grpc.RpcError) -> str:
    detail = e.details() if callable(getattr(e, "details", None)) else str(e)
    code = e.code().name if callable(getattr(e, "code", None)) else "?"
    return f"{code}: {detail}"


# ---------------------------------------------------------------------------
# Camera frame (single grab, shared cache)
# ---------------------------------------------------------------------------

_frame_lock = threading.Lock()
_frame_cache = {"jpeg": None, "error": None, "mono": 0.0}


def _grab_one_frame() -> bytes:
    """Open StreamState, take the first frame, cancel the stream."""
    call = stub().StreamState(gripper_pb2.StreamRequest(), timeout=FRAME_TIMEOUT_S)
    try:
        return next(iter(call)).jpeg_data
    finally:
        call.cancel()


def get_frame() -> dict:
    """Return {"jpeg", "error", "age_s"} — at most one real grab per
    FRAME_CACHE_S, shared by all viewers (lock serializes concurrent calls;
    latecomers get the fresh cache)."""
    with _frame_lock:
        age = time.monotonic() - _frame_cache["mono"]
        if age >= FRAME_CACHE_S or (_frame_cache["jpeg"] is None and _frame_cache["error"] is None):
            try:
                _frame_cache["jpeg"] = _grab_one_frame()
                _frame_cache["error"] = None
            except grpc.RpcError as e:
                _frame_cache["jpeg"] = None
                _frame_cache["error"] = _rpc_error_detail(e)
            except Exception as e:
                _frame_cache["jpeg"] = None
                _frame_cache["error"] = str(e)
            _frame_cache["mono"] = time.monotonic()
            age = 0.0
        return {"jpeg": _frame_cache["jpeg"], "error": _frame_cache["error"],
                "age_s": round(age, 2)}


# ---------------------------------------------------------------------------
# Status sources (each best-effort: a missing tool shows as null, never a 500)
# ---------------------------------------------------------------------------

def _run(cmd: list[str], timeout: float = 2.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout if out.returncode == 0 else None
    except Exception:
        return None


def service_status() -> dict:
    out = _run(["systemctl", "show", "gripette", "--property",
                "ActiveState,SubState,NRestarts,ExecMainStartTimestamp"])
    props = dict(line.split("=", 1) for line in out.splitlines() if "=" in line) if out else {}
    return {
        "active_state": props.get("ActiveState"),
        "sub_state": props.get("SubState"),
        # NRestarts counts systemd auto-restarts since boot — with the
        # fail-fast machinery this doubles as a camera-wedge counter.
        "n_restarts": props.get("NRestarts"),
        "since": props.get("ExecMainStartTimestamp"),
    }


def journal_tail() -> list[str]:
    out = _run(["journalctl", "-u", "gripette", "-n", str(JOURNAL_LINES),
                "--no-pager", "--output", "short-iso"])
    return out.splitlines() if out else []


def grpc_status() -> dict:
    try:
        resp = stub().Ping(gripper_pb2.PingRequest(), timeout=GRPC_TIMEOUT_S)
        return {"ok": True, "status": resp.status,
                "uptime_s": round(resp.uptime_seconds, 1), "error": None}
    except grpc.RpcError as e:
        return {"ok": False, "status": None, "uptime_s": None,
                "error": _rpc_error_detail(e)}


def motors_status() -> dict:
    try:
        resp = stub().ReadMotors(gripper_pb2.ReadMotorsRequest(), timeout=GRPC_TIMEOUT_S)
        return {"ok": True, "motor1": round(resp.motor1_position, 4),
                "motor2": round(resp.motor2_position, 4), "error": None}
    except grpc.RpcError as e:
        return {"ok": False, "motor1": None, "motor2": None,
                "error": _rpc_error_detail(e)}


_network_cache = {"name": None, "mono": float("-inf")}


def network_name() -> str | None:
    """Name of the active WiFi connection (NetworkManager), cached."""
    if time.monotonic() - _network_cache["mono"] >= NETWORK_CACHE_S:
        out = _run(["nmcli", "-t", "-f", "NAME,TYPE", "connection", "show", "--active"])
        names = [line.rsplit(":", 1)[0] for line in (out or "").splitlines()
                 if line.endswith(":802-11-wireless")]
        _network_cache["name"] = names[0] if names else None
        _network_cache["mono"] = time.monotonic()
    return _network_cache["name"]


def system_info() -> dict:
    info = {"hostname": socket.gethostname(), "hand": HAND,
            "network": network_name()}
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        info["ip"] = s.getsockname()[0]
        s.close()
    except Exception:
        info["ip"] = None
    try:
        raw = open("/sys/class/thermal/thermal_zone0/temp").read().strip()
        info["cpu_temp_c"] = round(int(raw) / 1000, 1)
    except Exception:
        info["cpu_temp_c"] = None
    # 0x0 = healthy; nonzero bits = under-voltage/throttling (see RPi docs).
    out = _run(["vcgencmd", "get_throttled"])
    info["throttled"] = out.strip().split("=")[-1] if out else None
    try:
        st = os.statvfs("/")
        info["disk_free_gb"] = round(st.f_frsize * st.f_bavail / 1024**3, 1)
        info["disk_total_gb"] = round(st.f_frsize * st.f_blocks / 1024**3, 1)
    except Exception:
        info["disk_free_gb"] = info["disk_total_gb"] = None
    # /proc/net/wireless: "wlan0: 0000   52.  -58.  ..." → link quality, dBm
    try:
        info["wifi_signal_dbm"] = None
        for line in open("/proc/net/wireless"):
            if ":" in line:
                fields = line.split()
                info["wifi_signal_dbm"] = int(float(fields[3].rstrip(".")))
                break
    except Exception:
        info["wifi_signal_dbm"] = None
    return info


def current_mode() -> str | None:
    """'server' or 'webcam' as gripette-mode reports it; None without it."""
    if not os.access(MODE_SCRIPT, os.X_OK):
        return None
    out = _run([MODE_SCRIPT])
    return out.strip() if out else None


def full_status() -> dict:
    mode = current_mode()
    if mode == "webcam":
        # The gRPC service is stopped on purpose: camera and motors are on
        # the USB. Not a failure, and no point probing the dead channel.
        msg = "USB webcam mode: camera and motors are on the USB"
        g = {"ok": False, "status": None, "uptime_s": None, "error": msg}
        camera = {"ok": False, "error": msg, "age_s": None}
        motors = {"ok": False, "motor1": None, "motor2": None, "error": msg}
        return {"mode": mode, "service": service_status(), "grpc": g,
                "motors": motors, "camera": camera, "system": system_info(),
                "journal": journal_tail()}
    g = grpc_status()
    if g["ok"]:
        frame = get_frame()  # shares the cache with /api/frame.jpg polls
        camera = {"ok": frame["jpeg"] is not None, "error": frame["error"],
                  "age_s": frame["age_s"]}
        motors = motors_status()
    else:
        # Ping already failed — don't also attempt a frame grab through the
        # dead channel; keeps status polls fast during a service outage and
        # avoids repeating the same raw gRPC error three times.
        camera = {"ok": False, "error": f"service unreachable ({g['error']})",
                  "age_s": None}
        motors = {"ok": False, "motor1": None, "motor2": None, "error": g["error"]}
    return {
        "mode": mode,
        "service": service_status(),
        "grpc": g,
        "motors": motors,
        "camera": camera,
        "system": system_info(),
        "journal": journal_tail(),
    }


# ---------------------------------------------------------------------------
# 3D viewer
# ---------------------------------------------------------------------------

def _viewer_page() -> bytes:
    """The viewer page, pointed at this gripette's hand: the light copy
    scripts/simplify_viewer_model.py builds, or the full model when that is
    absent."""
    model = f"gripette_{HAND}"
    if (URDF_DIR / f"{model}_viewer" / "robot.urdf").is_file():
        model += "_viewer"
    html = (STATIC_DIR / "viewer.html").read_text()
    return html.replace("__URDF_PATH__", f"/urdf/{model}/robot.urdf").encode()


def _urdf_file(path: str) -> Path | None:
    """Map /urdf/<rel> to a file under URDF_DIR, refusing anything outside."""
    target = (URDF_DIR / path.removeprefix("/urdf/")).resolve()
    if (target.is_relative_to(URDF_DIR) and target.is_file()
            and target.suffix in URDF_TYPES):
        return target
    return None


# ---------------------------------------------------------------------------
# Privileged actions (sudoers-gated, same pattern as grabette's shutdown)
# ---------------------------------------------------------------------------

def _sudo_action(cmd: tuple[str, ...], delay_s: float) -> tuple[int, dict]:
    """Pre-check the NOPASSWD grant, then dispatch detached (the HTTP
    response must escape before systemd tears anything down)."""
    check = subprocess.run(["sudo", "-n", "-l", *cmd],
                           capture_output=True, timeout=5)
    if check.returncode != 0:
        return 403, {"status": "forbidden",
                     "detail": "Not permitted — run 'make install-web' on the device."}
    subprocess.Popen(["sh", "-c", f"sleep {delay_s}; sudo -n {' '.join(cmd)}"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 200, {"status": "dispatched"}


# ---------------------------------------------------------------------------
# Open / Close buttons
# ---------------------------------------------------------------------------

# Gentle enough for a hand caught between the fingers. A close drives to the
# position limits and lets this torque stop the fingers at contact, as a full
# close is meant to (config.py); the service caps it at settings.torque_ceiling.
GRIPPER_TORQUE = 0.3
# The goal is stepped over ~1.5 s instead of sent at once, so the fingers
# don't snap shut.
RAMP_STEPS = 30
RAMP_STEP_S = 0.05

# One move at a time: two interleaved ramps would fight over the goal.
_move_lock = threading.Lock()


def move_gripper(action: str) -> tuple[int, dict]:
    """Ramp both fingers to fully open or fully closed, torque on."""
    targets = {"open": (0.0, 0.0),
               "close": (settings.motor1_max, settings.motor2_max)}
    if action not in targets:
        return 404, {"error": "not found"}
    if not _move_lock.acquire(blocking=False):
        return 409, {"status": "busy", "detail": "The gripper is already moving."}
    try:
        s = stub()
        m = s.ReadMotors(gripper_pb2.ReadMotorsRequest(), timeout=GRPC_TIMEOUT_S)
        # Start from where the fingers are, clamped into the limits: a reading
        # a hair below 0 would otherwise make the first goals out of range.
        start = (min(max(m.motor1_position, settings.motor1_min), settings.motor1_max),
                 min(max(m.motor2_position, settings.motor2_min), settings.motor2_max))
        goal = targets[action]
        r = s.SetTorque(gripper_pb2.TorqueCommand(enable=True), timeout=GRPC_TIMEOUT_S)
        if not r.success:
            return 500, {"status": "error", "detail": r.error}
        for i in range(1, RAMP_STEPS + 1):
            t = i / RAMP_STEPS
            r = s.SendMotorCommand(gripper_pb2.MotorCommand(
                motor1_goal=start[0] + (goal[0] - start[0]) * t,
                motor2_goal=start[1] + (goal[1] - start[1]) * t,
                motor1_torque_limit=GRIPPER_TORQUE,
                motor2_torque_limit=GRIPPER_TORQUE,
            ), timeout=GRPC_TIMEOUT_S)
            if not r.success:
                return 500, {"status": "error", "detail": r.error}
            time.sleep(RAMP_STEP_S)
        return 200, {"status": "done"}
    except grpc.RpcError as e:
        return 503, {"status": "error", "detail": _rpc_error_detail(e)}
    finally:
        _move_lock.release()


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # 1 Hz polling would flood the journal

    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: dict):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/":
                html = (STATIC_DIR / "status.html").read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
            elif path == "/viewer":
                self._send(200, _viewer_page(), "text/html; charset=utf-8")
            elif path.startswith("/urdf/"):
                f = _urdf_file(path)
                if f is None:
                    self._send_json(404, {"error": "not found"})
                else:
                    self._send(200, f.read_bytes(), URDF_TYPES[f.suffix],
                               cache=f"max-age={URDF_MAX_AGE_S}")
            elif path == "/api/status":
                self._send_json(200, full_status())
            elif path == "/api/motors":
                self._send_json(200, motors_status())
            elif path == "/api/frame.jpg":
                frame = get_frame()
                if frame["jpeg"] is not None:
                    self._send(200, frame["jpeg"], "image/jpeg")
                else:
                    self._send_json(503, {"error": frame["error"]})
            else:
                self._send_json(404, {"error": "not found"})
        except BrokenPipeError:
            pass  # browser navigated away mid-response
        except Exception as e:
            logger.exception("GET %s failed", path)
            try:
                self._send_json(500, {"error": str(e)})
            except Exception:
                pass

    def do_POST(self):
        try:
            if self.path == "/api/restart-service":
                code, body = _sudo_action(RESTART_CMD, delay_s=0.5)
            elif self.path == "/api/shutdown":
                code, body = _sudo_action(POWEROFF_CMD, delay_s=1.0)
            elif self.path.startswith("/api/gripper/"):
                code, body = move_gripper(self.path.removeprefix("/api/gripper/"))
            elif self.path.startswith("/api/mode/"):
                cmd = MODE_CMDS.get(self.path.removeprefix("/api/mode/"))
                if cmd is None or current_mode() is None:
                    code, body = 404, {"error": "not found"}
                else:
                    code, body = _sudo_action(cmd, delay_s=0.5)
            else:
                code, body = 404, {"error": "not found"}
            self._send_json(code, body)
        except Exception as e:
            logger.exception("POST %s failed", self.path)
            try:
                self._send_json(500, {"error": str(e)})
            except Exception:
                pass


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = ThreadingHTTPServer(("0.0.0.0", WEB_PORT), Handler)
    logger.info("Gripette status page on http://0.0.0.0:%d (gRPC target %s)",
                WEB_PORT, GRPC_TARGET)
    server.serve_forever()


if __name__ == "__main__":
    main()
