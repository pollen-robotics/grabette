"""Real RPi hardware backend.

V2 (rgbd branch): RPi camera + AS5600 angle sensors + OAK-D SR.
The legacy BMI088 IMU was dropped — IMU data now comes from the OAK-D.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path

from grabette.backend.base import Backend
from grabette.config import DEFAULT_IMU_CANDIDATES, settings
from grabette.disk import disk_space_message as _disk_space_message
from grabette.disk import free_bytes as _free_bytes
from grabette.errors import exc_text as _exc_text
from grabette.hardware.frames import build_frames_payload
from grabette.hardware.camera import FrameAlignmentError
from grabette.models import AngleSample, CaptureStatus, IMUSample, SensorState
from grabette.output import write_imu_json, write_json_atomic

logger = logging.getLogger(__name__)

# Per-episode calibration artifacts. rpi_camera_intrinsics.json is the
# checked-in canonical fisheye calibration (KannalaBrandt8 model); a
# per-device calibration workflow is a deferred item — for now every device
# uses the same file. frames.json is generated per capture from the
# hand-appropriate URDF and includes T_camera_in_dcam_left so downstream
# consumers can re-express SLAM poses in the primary camera frame.
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_CAMERA_INTRINSICS_SRC = _PACKAGE_ROOT / "config" / "rpi_camera_intrinsics.json"
_URDF_ROOT = _PACKAGE_ROOT / "urdf"

FPS = 46

# Above harmless startup losses (~80 ms), below a real desync hole (563 ms seen).
MAX_FRAME_GAP_MS = 250.0


def _dropped_streams(streams) -> list[str]:
    """Streams with a low average rate or one long hole between frames."""
    dropped = []
    for name, n_frames, span_ms, max_gap_ms, expected_fps in streams:
        recorded_fps = ((n_frames - 1) / (span_ms / 1000.0)
                        if n_frames >= 2 and span_ms > 0 else 0.0)
        if recorded_fps < 0.8 * expected_fps:
            logger.warning("%s camera recorded at %.1f fps (expected %d): "
                           "frames dropped, episode likely out of sync",
                           name, recorded_fps, expected_fps)
            dropped.append(name)
        elif max_gap_ms > MAX_FRAME_GAP_MS:
            logger.warning("%s camera has a %.0f ms hole between two frames: "
                           "frames dropped, episode likely out of sync",
                           name, max_gap_ms)
            dropped.append(name)
    return dropped

# How long start_capture waits for the OAK-D to produce valid (post-warmup)
# frames before starting the recording clock. Safety fallback only — the OAK-D
# normally becomes ready well within this.
OAKD_READY_TIMEOUT_S = 5.0
# Within this margin of the keep-alive power-down the OAK-D no longer reports
# itself warm: a start scheduled with the short lead could otherwise find it
# powered down at T0.
OAKD_WARM_MARGIN_S = 5.0


def _camera_metadata(model: str, cap) -> dict:
    """The `depth_camera` block for metadata.json.

    Filenames are vendor-neutral, so without this an episode does not say what
    recorded it — and the two cameras differ in ways that matter downstream (IMU
    or not, frame-drop rate). `model` is the configured value; the rest comes
    from the device.

    Values are NOT filtered here. Each camera already omits fields it could not
    read, so a null that reaches this dict is meaningful: the Gemini reports
    `"imu": None` to say the hardware has none, and filtering nulls out
    (as an earlier version did) silently deleted exactly that signal.
    """
    info = {"model": model}
    if cap is not None:
        try:
            info.update(cap.camera_info())
        except Exception as e:
            logger.warning("Could not read camera info: %s", e)
    return info


# Hardware faults that make this grabette unable to record CONVERTIBLE episodes.
# Keyed, not one string: the two are independent, and a single field would let
# a successful OAK-D bring-up quietly clear a live angle-sensor fault. Listed in
# report order so a device with both always words it the same way.
_HW_CAMERA = "rgb_camera"
_HW_OAKD = "oakd_calibration"
_HW_ANGLE = "angle_sensors"
_HW_CALIB = "angle_calibration"
_HW_ORDER = (_HW_CAMERA, _HW_OAKD, _HW_ANGLE, _HW_CALIB)

# How often the idle watch retries sensors that never came up.
_ANGLE_RETRY_S = 3.0

# How long a free-space reading is reused. hardware_error is read by the 50 Hz
# poll loop and the LED monitor; freeing space is noticed within this delay.
_DISK_CHECK_S = 2.0


_ANGLE_FAULT_MSG = (
    "the gripper angle sensors {what}. Episodes would carry no angle_data.json "
    "and could never be converted."
)
# Kept short: the dashboard shows it as is, next to the button that fixes it.
_CALIB_FAULT_MSG = "your device is not calibrated"
# The ribbon is only looked for when the camera is opened (start-up, and after
# each recording): reseating it needs the power off, and back on.
_CAMERA_FAULT_MSG = ("the RGB camera is not detected ({what}) — power the "
                     "grabette off, check its ribbon cable, power it back on")


class RpiBackend(Backend):
    """Backend using real RPi camera + AS5600 angle sensors + OAK-D SR."""

    def __init__(
        self, enable_angle: bool = False, enable_oakd: bool = True,
        oakd_keepalive_s: float = 30.0, depth_camera: str = "oakd",
        orbbec_ir_exposure_us: int = 0, orbbec_ir_gain: int = 0,
        orbbec_rotate_180: bool = False,
        stereo_profile: str = "skl2mp220", stereo_mode: str = "3040x1080",
        stereo_exposure: int = 300, stereo_gamma: int = 0,
        enable_imu: bool = True, imu_hz: int = 200,
        imu_candidates: list[tuple[str, int, dict]] | None = None,
    ) -> None:
        super().__init__()
        self._running = False
        self._start_time: float | None = None
        self._capturing = False
        self._starting = False
        self._stopping = False  # True during stop_capture teardown (drives the fast-blink LED)
        self._stop_task: asyncio.Task | None = None
        self._finalizing = False  # True from a stop until its deferred writes are done
        self._finalizing_episode: str | None = None
        # True while the OAK-D device is being brought up (init in progress).
        # Distinguishes the normal warm-up window from a genuine init failure
        # so the UI can show "Starting…" instead of "Error".
        self._oakd_initializing = False
        # A "did not start" fault is cleared once the camera is seen leaving
        # and coming back on the USB bus (_watch_depth_camera_cable).
        self._depth_camera_start_failed = False
        self._depth_camera_unplugged_seen = False
        self._depth_camera_watch_task = None
        # Live hardware faults, keyed by _HW_* — each one a state in which
        # recording would produce unusable data (no OAK-D offline calibration, no
        # angle sensors). Any of them BLOCKS capture and drives the error LED —
        # see hardware_error.
        self._hw_faults: dict[str, str] = {}
        # Cached free-space fault (see disk_space_error).
        self._disk_error = ""
        self._disk_checked_at: float | None = None
        self._episode_dir: Path | None = None
        self._enable_angle = enable_angle
        # Last bring-up retry from the idle watch (_watch_angle_sensors).
        self._angle_retry_at = 0.0
        self._enable_oakd = enable_oakd
        self._oakd_keepalive_s = oakd_keepalive_s
        self._depth_camera = depth_camera
        self._orbbec_ir_exposure_us = orbbec_ir_exposure_us
        self._orbbec_ir_gain = orbbec_ir_gain
        self._orbbec_rotate_180 = orbbec_rotate_180
        self._stereo_profile = stereo_profile
        self._stereo_mode = stereo_mode
        self._stereo_exposure = stereo_exposure
        self._stereo_gamma = stereo_gamma
        self._enable_imu = enable_imu
        self._imu_hz = imu_hz
        self._imu_candidates = (
            imu_candidates if imu_candidates is not None else DEFAULT_IMU_CANDIDATES
        )

        self._sync = None
        self._camera = None
        self._angle = None
        self._oakd = None
        # Standalone IMU (LSM6DSV16X / BMI088), auto-detected in start(). None
        # when disabled or no sensor is present — recording proceeds without it.
        self._imu = None
        # True when the OAK-D is on because a capture auto-enabled it (the
        # daemon owns its power and will auto-power-down when idle). Survives
        # back-to-back captures; cleared on power-down or when the user takes
        # ownership via the UI (set_oakd_enabled).
        self._oakd_auto_enabled = False
        # Pending "power the OAK-D down after the keep-alive window" timer.
        self._oakd_keepalive_task = None
        # time.monotonic() at which that timer fires (None = not armed).
        self._oakd_powerdown_at = None
        # Camera object that last passed wait_until_ready; replacing self._oakd
        # invalidates it.
        self._depth_ready_cam = None
        # Two concurrent warm-ups would otherwise both init the camera, and the
        # second finds the USB device busy.
        self._oakd_power_lock = asyncio.Lock()
        # Set when stop_capture defers hardware re-init out of the stop path;
        # start_capture then lazily re-inits the camera/angle (overlapped with
        # the OAK-D warmup) so re-init never delays the LED/stop.
        self._needs_reinit = False
        # Teleop mode (mutually exclusive with the recording-mode OakdCapture).
        # When teleop is active, _oakd is shut down and _teleop owns the OAK.
        self._teleop = None
        # Whether deltas should currently be marked send=True on the WS stream.
        # Reset to False whenever start_teleop() runs, so entering teleop
        # never immediately drives the robot.
        self._teleop_sending = False
        # Audible "recording is live" cue (TLV320AIC3104 on the V2 HAT).
        # Resolved in start(); a no-op when the codec isn't set up.
        self._speaker = None

    async def start(self) -> None:
        from grabette.hardware.sync import SyncManager

        self._sync = SyncManager()

        logger.info("Initializing camera...")
        self._init_camera()

        if self._enable_angle:
            self._init_angle_sensors()
            self._check_angle_calibration()

        if self._enable_oakd:
            self._init_oakd()

        self._init_speaker()

        if self._enable_imu:
            self._init_imu()

        import asyncio
        self._depth_camera_watch_task = asyncio.create_task(
            self._watch_depth_camera_cable())

        self._running = True
        self._start_time = time.time()
        logger.info("RpiBackend started")

    def _init_camera(self) -> None:
        """Open the RGB camera, or latch a fault when it is not there.

        A missing camera used to raise out of start(): the angle sensors and
        the depth camera were never brought up, the daemon stayed in ERROR and
        every API call answered 503 — a dashboard showing every part as
        "unknown" instead of naming the one that is missing."""
        from grabette.hardware.camera import VideoCapture
        self._camera = VideoCapture(self._sync, fps=FPS)
        try:
            self._camera.init_camera()
        except Exception as e:
            self._camera.close()
            self._set_hw_error(_HW_CAMERA, _CAMERA_FAULT_MSG.format(
                what=_exc_text(e)))
            logger.error("RGB camera unusable — recording disabled: %s", e)
        else:
            self._clear_hw_error(_HW_CAMERA)

    async def _watch_depth_camera_cable(self) -> None:
        """Clear a "did not start" fault once the cable is plugged back in.

        Only on an unplug followed by a replug: a camera that is on the bus
        yet failed to start has another problem, which the next bring-up (on
        the button press) reports again. Nothing is started here.
        """
        import asyncio
        from grabette.hardware.depth_camera import usb_connected
        while True:
            await asyncio.sleep(1.0)
            if not self._depth_camera_start_failed or self._oakd_initializing:
                continue
            present = usb_connected(self._depth_camera)
            if present is False:
                self._depth_camera_unplugged_seen = True
            elif present and self._depth_camera_unplugged_seen:
                self._depth_camera_start_failed = False
                self._depth_camera_unplugged_seen = False
                self._clear_hw_error(_HW_OAKD)
                logger.info("Depth camera plugged back in — fault cleared")

    def _init_oakd(self) -> None:
        """Initialize the depth camera (always-on pipeline: live view + recording).

        Which model is brought up depends on `depth_camera`; both satisfy
        hardware.depth_camera.DepthCameraCapture, so nothing else in this class
        needs to know which one it got. The orbbec import stays inside its
        branch because pyorbbecsdk2 is installed separately (--no-deps) and is
        absent on an OAK-D-only device; importing oakd is free either way, since
        that module only pulls depthai inside its own functions.

        ANY failure here latches a hardware error, which refuses capture and
        blinks the error pattern. A camera that will not start and one whose
        offline calibration is unusable differ only in wording: either way every
        episode this grabette records is unconvertible, and the difference the
        operator cares about is the message, not whether the recording is
        allowed. An init failure used to be logged and walked past, which is how
        a whole session came out with no RGB-D data in it and was rejected on
        the SLAM Space long after the takes could have been redone. A
        deliberately camera-less bench setup sets `enable_oakd=False` and never
        reaches this method.
        """
        from grabette.hardware.oakd import OakdCalibrationError, OakdCapture
        try:
            if self._depth_camera == "gemini305":
                from grabette.hardware.orbbec import OrbbecCapture
                self._oakd = OrbbecCapture(
                    self._sync,
                    ir_exposure_us=self._orbbec_ir_exposure_us,
                    ir_gain=self._orbbec_ir_gain,
                    rotate_180=self._orbbec_rotate_180,
                )
            elif self._depth_camera == "stereo_uvc":
                from grabette.hardware.stereo_uvc import StereoUvcCapture
                self._oakd = StereoUvcCapture(
                    self._sync,
                    profile=self._stereo_profile,
                    mode=self._stereo_mode,
                    exposure=self._stereo_exposure,
                    gamma=self._stereo_gamma,
                )
            else:
                self._oakd = OakdCapture(self._sync)
            self._oakd.init_device()
            self._clear_hw_error(_HW_OAKD)
            self._depth_camera_start_failed = False
            logger.info("Depth camera initialized: %s", self._depth_camera)
        except OakdCalibrationError as e:
            self._oakd = None
            self._depth_camera_start_failed = False  # replugging won't fix it
            self._set_hw_error(_HW_OAKD, (
                f"{e} — this grabette cannot record convertible episodes. "
                "Power-cycle it; if it persists the OAK-D needs re-flashing."
            ))
            logger.error("OAK-D calibration unusable — recording disabled: %s", e)
        except Exception as e:
            # Not a calibration fault, but just as fatal for the episode: with
            # no depth camera there are no dcam_* streams at all, so the
            # recording carries no RGB-D data and the conversion drops it. This
            # used to only log and let the capture go ahead — the episode looked
            # fine on the device and was rejected after the upload.
            self._oakd = None
            self._set_hw_error(_HW_OAKD,
                               "depth camera did not start, check its cable")
            self._depth_camera_start_failed = True
            self._depth_camera_unplugged_seen = False
            logger.error("Depth camera (%s) unusable — recording disabled: %s",
                         self._depth_camera, e)

    def _init_speaker(self) -> None:
        """Resolve the HAT codec + pre-render the capture-start beep. Purely
        cosmetic, so a missing codec/alsa-utils only logs (see hardware/sound.py)."""
        try:
            from grabette.hardware.sound import get_speaker
            self._speaker = get_speaker()
            self._speaker.prepare()
        except Exception:
            logger.warning("Speaker init failed, continuing without sound", exc_info=True)
            self._speaker = None

    def _init_imu(self) -> None:
        """Auto-detect and initialize the standalone IMU. Best-effort: a device
        with old or no IMU hardware records without one, so this never raises
        and never blocks capture (unlike the camera/angle hardware gates)."""
        from grabette.hardware.imu import detect_imu_capture
        self._imu = detect_imu_capture(self._sync, self._imu_candidates, self._imu_hz)

    def _init_angle_sensors(self, quiet: bool = False) -> None:
        """Bring up the AS5600 gripper encoders.

        Failing here is a hardware fault, not a degraded mode: stop_capture only
        writes angle_data.json when there are samples, so a device without angle
        sensors records episodes that carry no gripper channel at all — and
        angle_data.json is a REQUIRED conversion input. The old "continuing
        without them" left a grabette filling its card with episodes the SLAM
        Space would reject one by one, which is exactly the OAK-D calibration
        incident with a different sensor.

        Only when the sensors are meant to be there (self._enable_angle): a
        deliberately angle-less bench setup is a choice, not a fault.
        """
        try:
            from grabette.hardware.angle import AngleCapture
            self._angle = AngleCapture(self._sync)
            self._angle.init_sensors()
            self._clear_hw_error(_HW_ANGLE)
            logger.info("Angle sensors initialized")
        except Exception as e:  # noqa: BLE001
            self._angle = None
            self._set_hw_error(_HW_ANGLE, _ANGLE_FAULT_MSG.format(
                what=f"could not be initialised ({_exc_text(e)})"))
            # The idle watch retries every few seconds; one line, not one each.
            (logger.debug if quiet else logger.error)(
                "Angle sensors unusable — recording disabled: %s", e)

    def _watch_angle_sensors(self) -> None:
        """Keep the angle fault in step with the sensors while idle.

        Runs on the idle poll (get_state), right after its reads. A sensor
        unplugged after boot used to go unnoticed — the bus stays open, the
        reads fail silently — until a whole recording came out without angle
        data. Now silence for STALE_S raises the fault (capture refused, LED,
        dashboard), and answers clear it. A device whose sensors never came up
        retries the bring-up every few seconds, so plugging them back in is
        enough.

        Never during a capture or its start/stop: those own the sensors, and
        _note_angle_output judges the recording itself."""
        if (not self._enable_angle or self._capturing or self._starting
                or self._stopping or self._needs_reinit):
            return
        a = self._angle
        if a is None:
            now = time.monotonic()
            if now - self._angle_retry_at >= _ANGLE_RETRY_S:
                self._angle_retry_at = now
                self._init_angle_sensors(quiet=True)
            return
        unresponsive = getattr(a, "unresponsive", None)
        if unresponsive is None:
            return
        dead = unresponsive()
        if dead:
            if _HW_ANGLE not in self._hw_faults:
                logger.error("Angle sensors stopped answering: %s", ", ".join(dead))
            self._set_hw_error(_HW_ANGLE, _ANGLE_FAULT_MSG.format(
                what=f"stopped answering ({' and '.join(dead)})"))
        elif _HW_ANGLE in self._hw_faults:
            logger.info("Angle sensors answering again")
            self._clear_hw_error(_HW_ANGLE)

    @property
    def angle_sensors_status(self) -> dict:
        return {
            "enabled": self._enable_angle,
            "initialized": self._angle is not None,
            "error": self._hw_faults.get(_HW_ANGLE, ""),
        }

    def reinit_angle_sensors(self) -> None:
        if self._capturing or self._starting:
            raise RuntimeError("A recording is in progress")
        if not self._enable_angle:
            return
        if self._angle is not None:
            self._angle.stop()  # idle: closes the bus handles, nothing to join
        self._init_angle_sensors()

    def _check_angle_calibration(self) -> None:
        """Latch a fault while the angle sensors have no saved zero.

        Without one the offsets are 0 and the recorded "angles" are the raw
        magnet positions — a gripper channel that converts fine and means
        nothing, which is worse than a missing one. Read once here and updated
        by calibrate_angles, never per poll: hardware_error is on the 50 Hz
        state loop."""
        from grabette.hardware.angle import load_calibration
        if load_calibration() is None:
            self._set_hw_error(_HW_CALIB, _CALIB_FAULT_MSG)
            logger.error("Angle sensors not calibrated — recording disabled "
                         "until the device is calibrated")
        else:
            self._clear_hw_error(_HW_CALIB)

    @property
    def needs_calibration(self) -> bool:
        return _HW_CALIB in self._hw_faults

    async def calibrate_angles(self) -> dict:
        """Zero the angle sensors at the current (fully open) pose.

        Uses the backend's own sensor handles, so it does not fight the live
        reads for the bus, and applies the offsets at once — the CLI script
        needed a restart for that."""
        if not self._enable_angle:
            raise RuntimeError("This Grabette has no angle sensors to calibrate.")
        if self._capturing or self._starting or self._stopping:
            raise RuntimeError("Not during a recording.")
        if self._needs_reinit:
            # Right after a stop the sensors are closed until the deferred
            # re-init runs; do it now rather than refuse.
            self._reinit_hardware()
        elif self._angle is None:
            self._init_angle_sensors()
        if self._angle is None:
            raise RuntimeError(self._hw_faults.get(_HW_ANGLE)
                               or "the angle sensors are not available")
        import asyncio
        loop = asyncio.get_running_loop()
        calibration = await loop.run_in_executor(None, self._angle.calibrate)
        self._clear_hw_error(_HW_CALIB)
        return calibration

    async def stop(self) -> None:
        if self._depth_camera_watch_task is not None:
            self._depth_camera_watch_task.cancel()
            self._depth_camera_watch_task = None
        if self._capturing:
            await self.stop_capture()
        # After any stop_capture (which may re-arm the keep-alive), drop the
        # pending power-down — we're shutting the OAK down directly below.
        self._cancel_oakd_keepalive()
        if self._teleop is not None:
            try:
                self._teleop.shutdown()
            except Exception as e:
                logger.warning("OakdTeleop shutdown error: %s", e)
            self._teleop = None
        if self._oakd:
            try:
                self._oakd.shutdown()
            except Exception as e:
                logger.warning("OAK-D shutdown error: %s", e)
        if self._speaker is not None:
            try:
                self._speaker.close()
            except Exception as e:
                logger.warning("Speaker shutdown error: %s", e)
            self._speaker = None
        self._running = False
        self._start_time = None
        logger.info("RpiBackend stopped")

    @property
    def recording_started_utc(self) -> datetime | None:
        return self._sync.start_utc

    @property
    def is_camera_connected(self) -> bool:
        return self._camera is not None and self._camera.is_open

    @property
    def is_camera_reinitializing(self) -> bool:
        return self._needs_reinit

    # ── OAK-D runtime enable/disable (UI-driven, battery saver) ────────────────

    @property
    def depth_camera_model(self) -> str:
        """Which depth camera this backend drives ("oakd" / "gemini305").

        Surfaced so the UI can name the hardware it is actually talking to
        instead of hardcoding "OAK-D".
        """
        return self._depth_camera

    @property
    def is_oakd_enabled(self) -> bool:
        return self._enable_oakd

    @property
    def is_oakd_initialized(self) -> bool:
        return self._oakd is not None and self._oakd.is_initialized

    @property
    def is_oakd_initializing(self) -> bool:
        return self._oakd_initializing

    @property
    def is_depth_camera_connected(self) -> bool | None:
        """Plugged in, read from the USB bus without starting the camera."""
        if self.is_oakd_initialized:
            return True
        from grabette.hardware.depth_camera import usb_connected
        return usb_connected(self._depth_camera)

    async def set_oakd_enabled(self, on: bool) -> None:
        if self._capturing:
            raise RuntimeError("cannot toggle OAK-D while a capture is running")
        if self.is_teleop_active:
            raise RuntimeError("cannot toggle OAK-D while teleop is active")

        on = bool(on)

        # An explicit enable/disable cancels any pending auto power-down and
        # hands power ownership to the caller (no auto-shutdown). start_capture
        # re-claims auto-ownership after its own enable call.
        self._cancel_oakd_keepalive()
        self._oakd_auto_enabled = False

        loop = asyncio.get_event_loop()

        async with self._oakd_power_lock:
            if on == self._enable_oakd and (on == self.is_oakd_initialized):
                return  # already in the requested state

            if on:
                self._enable_oakd = True
                self._oakd_initializing = True
                try:
                    await loop.run_in_executor(None, self._init_oakd)
                finally:
                    self._oakd_initializing = False
                logger.info("OAK-D enabled via UI")
            else:
                self._enable_oakd = False
                if self._oakd is not None:
                    try:
                        await loop.run_in_executor(None, self._oakd.shutdown)
                    except Exception as e:
                        logger.warning("OAK-D shutdown error: %s", e)
                    self._oakd = None
                logger.info("OAK-D disabled via UI")

    @property
    def is_depth_camera_warm(self) -> bool:
        """Powered, past its warm-up (wait_until_ready succeeded), and not about
        to be powered down by the keep-alive."""
        cam = self._oakd
        if cam is None or not cam.is_initialized or cam is not self._depth_ready_cam:
            return False
        at = self._oakd_powerdown_at
        return at is None or at - time.monotonic() > OAKD_WARM_MARGIN_S

    async def _wait_depth_ready(self) -> None:
        """Wait until the depth camera is ready, and remember it once it is."""
        cam = self._oakd
        if cam is None or not cam.is_initialized:
            return
        loop = asyncio.get_event_loop()
        if await loop.run_in_executor(None, cam.wait_until_ready, OAKD_READY_TIMEOUT_S):
            self._depth_ready_cam = cam

    # ── OAK-D keep-alive (auto-power-down after a grace period) ────────────────

    def _cancel_oakd_keepalive(self) -> None:
        """Cancel a pending auto-power-down, if any."""
        task = self._oakd_keepalive_task
        self._oakd_keepalive_task = None
        self._oakd_powerdown_at = None
        if task is not None and not task.done():
            task.cancel()

    def _schedule_oakd_keepalive(self) -> None:
        """Arm the auto-power-down timer (replaces any existing one)."""
        import asyncio
        self._cancel_oakd_keepalive()
        self._oakd_powerdown_at = time.monotonic() + self._oakd_keepalive_s
        self._oakd_keepalive_task = asyncio.create_task(self._oakd_keepalive_powerdown())

    async def _oakd_keepalive_powerdown(self) -> None:
        """Power the OAK-D down once the keep-alive window elapses, unless a new
        capture/teleop session claimed it or the user took ownership meanwhile."""
        import asyncio
        try:
            await asyncio.sleep(self._oakd_keepalive_s)
        except asyncio.CancelledError:
            return
        # Clear our own ref first so set_oakd_enabled() below is a no-op cancel.
        self._oakd_keepalive_task = None
        self._oakd_powerdown_at = None
        if self._capturing or self.is_teleop_active or not self._oakd_auto_enabled:
            return
        logger.info("OAK-D keep-alive expired — powering down")
        await self.set_oakd_enabled(False)

    # ── Teleop mode (mutually exclusive with recording) ───────────────────────

    async def start_teleop(self) -> None:
        if self._capturing:
            raise RuntimeError("cannot enter teleop while a capture is running; stop capture first")
        if self._teleop is not None and self._teleop.is_running:
            logger.info("teleop already running")
            return

        # Teleop takes over the OAK — cancel any pending auto-power-down and
        # drop ownership so the keep-alive timer never fires into teleop.
        self._cancel_oakd_keepalive()
        self._oakd_auto_enabled = False

        # Release the OAK from recording-mode OakdCapture
        if self._oakd is not None:
            try:
                self._oakd.shutdown()
            except Exception as e:
                logger.warning("OakdCapture shutdown before teleop: %s", e)
            self._oakd = None

        from grabette.hardware.oakd_teleop import OakdTeleop
        self._teleop = OakdTeleop()
        # Always start in "not sending" state — user presses button to begin
        # sending, allowing free repositioning without moving the robot.
        self._teleop_sending = False
        # Run blocking OAK build/start in the executor to keep the event loop free
        import asyncio
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._teleop.init_device)
        await loop.run_in_executor(None, self._teleop.start)
        logger.info("Teleop mode started (sending=False)")

    async def stop_teleop(self) -> None:
        if self._teleop is None:
            return
        import asyncio
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._teleop.shutdown)
        self._teleop = None
        self._teleop_sending = False
        # Re-init the recording-mode OAK pipeline so next capture works
        if self._enable_oakd:
            await loop.run_in_executor(None, self._init_oakd)
        logger.info("Teleop mode stopped")

    @property
    def is_teleop_sending(self) -> bool:
        return self._teleop_sending and self.is_teleop_active

    def set_teleop_send(self, on: bool) -> None:
        if not self.is_teleop_active:
            logger.warning("set_teleop_send ignored — teleop not active")
            return
        self._teleop_sending = bool(on)
        logger.info("Teleop sending = %s", self._teleop_sending)

    @property
    def is_teleop_active(self) -> bool:
        return self._teleop is not None and self._teleop.is_running

    def get_teleop_delta(self) -> dict | None:
        if self._teleop is None:
            return None
        d = self._teleop.latest_delta
        if d is None:
            return None
        return {
            "t_host": d.t_host,
            "dx": d.dx, "dy": d.dy, "dz": d.dz,
            "dqx": d.dqx, "dqy": d.dqy, "dqz": d.dqz, "dqw": d.dqw,
        }

    def get_teleop_pose(self) -> dict | None:
        if self._teleop is None:
            return None
        p = self._teleop.latest_pose
        if p is None:
            return None
        return {
            "t_host": p.t_host,
            "tx": float(p.translation[0]),
            "ty": float(p.translation[1]),
            "tz": float(p.translation[2]),
            "qx": float(p.quaternion[0]),
            "qy": float(p.quaternion[1]),
            "qz": float(p.quaternion[2]),
            "qw": float(p.quaternion[3]),
        }

    def get_teleop_stats(self) -> dict:
        if self._teleop is None:
            return {}
        return self._teleop.stats()

    def get_state(self) -> SensorState:
        angle = None

        if self._capturing:
            # During capture, read from capture buffers (no I2C contention)
            if self._angle and self._angle._samples.samples:
                last = self._angle._samples.samples[-1]
                angle = AngleSample(
                    timestamp_ms=last["cts"],
                    proximal=last["value"][1],
                    distal=last["value"][0],
                )
        else:
            # When idle, read directly from sensors
            a = self._angle
            if a and a._i2c_1 and a._i2c_2:
                # Each sensor read on its own: a failing distal must not stop
                # the proximal read, or it would look unplugged too.
                raws = []
                for i2c in (a._i2c_1, a._i2c_2):
                    try:
                        raws.append(a._read_angle_raw(i2c))
                    except Exception:
                        raws.append(None)
                raw1, raw2 = raws
                if raw1 is not None and raw2 is not None:
                    # Sign source matches AngleCapture._capture_loop — read
                    # from settings (derived from `hand`) rather than the
                    # AS5600 class constants that used to live on the wrapper.
                    cal1 = a._normalize_angle(raw1 - a._offset_1_deg) * settings.distal_sign
                    cal2 = a._normalize_angle(raw2 - a._offset_2_deg) * settings.proximal_sign
                    angle = AngleSample(
                        timestamp_ms=time.time() * 1000,
                        proximal=math.radians(cal2),
                        distal=math.radians(cal1),
                    )
            self._watch_angle_sensors()

        imu = None
        # Prefer the standalone IMU; during capture read its buffer (no I2C
        # contention), when idle read it live. Fall back to the depth camera's
        # built-in IMU only when no standalone one is present.
        if self._imu is not None:
            if self._capturing:
                if self._imu._samples.accel:
                    la = self._imu._samples.accel[-1]
                    lg = (self._imu._samples.gyro[-1] if self._imu._samples.gyro
                          else {"value": (0.0, 0.0, 0.0)})
                    imu = IMUSample(timestamp_ms=la["cts"],
                                    accel=tuple(la["value"]), gyro=tuple(lg["value"]))
            else:
                try:
                    live = self._imu.read_live()
                except Exception:
                    live = None
                if live is not None:
                    imu = IMUSample(timestamp_ms=time.time() * 1000,
                                    accel=live[0], gyro=live[1])
        if imu is None and self._oakd is not None and self._oakd.is_initialized:
            raw_imu = self._oakd.get_latest_imu()
            if raw_imu is not None:
                imu = IMUSample(**raw_imu)

        return SensorState(imu=imu, angle=angle, capture=self.get_capture_status())

    async def prepare_capture(self) -> None:
        """Warm the OAK-D (init if needed + wait until it produces valid,
        post-warmup frames) without starting a recording. Called before a
        synchronized T0 so start_capture at T0 only starts the recording clock
        — the multi-second, variable OAK-D bring-up no longer sits between T0
        and the first frame. Idempotent; fast no-op when already warm."""
        if self._capturing:
            return
        # Keep it warm for the imminent capture (don't let a keep-alive power
        # it down between now and T0).
        self._cancel_oakd_keepalive()
        try:
            busy = self.busy_reason
            if busy:
                raise RuntimeError(busy)
            if not self.is_oakd_initialized:
                await self.set_oakd_enabled(True)
                self._oakd_auto_enabled = True
            if self._needs_reinit:
                self._reinit_hardware()
            elif self._enable_angle and self._angle is None:
                self._init_angle_sensors()  # the retry that can clear the fault below
            # Refuse the warm-up too, not just start_capture: this runs BEFORE a
            # group's shared T0, so failing here lets the peer/fleet learn this
            # device is out before the synchronized start rather than at T0.
            self.raise_if_capture_blocked()
            await self._wait_depth_ready()
        finally:
            # Not every warm-up is followed by a capture (session open, refused
            # start): don't leave an auto-enabled camera on forever.
            if self._oakd_auto_enabled and self.is_oakd_initialized and not self._capturing:
                self._schedule_oakd_keepalive()

    async def start_capture(self, episode_dir: Path) -> None:
        if self._capturing:
            raise RuntimeError("Already capturing")

        # _starting drives the LED (blink = warming up) via ButtonListener's
        # state monitor; the finally below clears it whether the start path
        # succeeds or fails.
        self._starting = True
        import asyncio
        loop = asyncio.get_event_loop()

        try:
            # A new capture cancels any pending OAK-D keep-alive power-down.
            self._cancel_oakd_keepalive()

            # Auto-connect the OAK-D if it's currently off — recording without
            # depth/IMU is rarely what the user wants, and this matches the UI
            # convention that toggling on/off is the "intent" flag. Errors during
            # init are logged inside _init_oakd and leave _oakd=None; the rest
            # of start_capture handles that gracefully. We then own its power and
            # will auto-power-down after the keep-alive window once capture stops.
            # BUSY is refused first, before any hardware work: an OAK-D cold
            # boot is ~10s of CPU, and doing it for a recording we are about to
            # refuse would spend exactly the cycles the busy gate exists to
            # protect (the upload it is competing with).
            busy = self.busy_reason
            if busy:
                raise RuntimeError(busy)

            if not self.is_oakd_initialized:
                await self.set_oakd_enabled(True)
                self._oakd_auto_enabled = True

            # Safety net: the previous stop_capture schedules the camera re-init
            # to run during idle (see stop_capture). If a restart beats it, do
            # it now.
            if self._needs_reinit:
                self._reinit_hardware()
            elif self._enable_angle and self._angle is None:
                # Nothing scheduled a re-init (first start after boot, or an
                # earlier attempt that failed) yet the sensors are missing. Retry
                # here: this bring-up is what clears the fault checked below, and
                # without it a fault latched at boot would refuse every start
                # forever with a reboot as the only way out.
                self._init_angle_sensors()

            # Hard gate: a grabette that cannot produce oakd_calib_offline.json —
            # or no angle data at all — records episodes no one can convert.
            # Refusing here, rather than discovering it on the SLAM Space after
            # the upload, is the whole point: the operator finds out while the
            # take can still be redone.
            #
            # Checked AFTER every bring-up above, never before, for the same
            # reason: the bring-up IS the retry. Reseat the cable, press again,
            # and it clears.
            self.raise_if_capture_blocked()

            # Defer the recording clock until the OAK-D is producing valid frames
            # (autoexposure + depth converged), so t=0 lands on good data instead
            # of cold-boot warmup. No-op/fast if the OAK-D is already warm.
            await self._wait_depth_ready()

            self._episode_dir = episode_dir

            # Set flag BEFORE starting streams so the daemon poll loop
            # (get_state) reads from capture buffers instead of doing
            # direct I2C reads that would contend with the angle capture thread.
            self._capturing = True

            # Start synchronized capture — all streams share the same
            # SyncManager t=0 reference (time.monotonic based).
            self._sync.start()
            # Retry detection if a boot-time probe found nothing (mirrors the
            # angle-sensor retry above); then start it. An IMU failure must not
            # abort the take — drop to no-IMU and keep recording.
            if self._enable_imu and self._imu is None:
                self._init_imu()
            if self._imu is not None:
                try:
                    self._imu.start_capture()
                except Exception as e:
                    logger.warning("IMU start failed — recording without IMU: %s", e)
                    self._imu.close()
                    self._imu = None
            if self._angle:
                self._angle.start_capture()
            if self._oakd and self._oakd.is_initialized:
                self._oakd.start_recording(episode_dir)
            self._camera.start_recording(episode_dir / "raw_video.mp4")

            # Audible cue — HERE, not at the top of start_capture: this is the
            # first moment the recording is genuinely rolling (OAK-D warmed up,
            # sync clock started, all streams recording). On a synchronized
            # group start every member reaches this line at the shared T0, so
            # the rig beeps in unison. Non-blocking and never raises.
            if self._speaker is not None:
                self._speaker.play_start()
        except Exception:
            # One error cue for EVERY trigger: button, dashboard and fleet all
            # come through here, so the hardware failures (camera re-init,
            # OAK-D bring-up, a stream refusing to start) are covered once.
            # Failures that never reach start_capture — a fleet refusal, a
            # scheduled start that doesn't fire — are cued by their own
            # handlers; the debounce keeps overlaps to a single buzz.
            if self._speaker is not None:
                self._speaker.play_error()
            raise
        finally:
            self._starting = False

        logger.info("RpiBackend capture started → %s", episode_dir)

    async def stop_capture(self) -> CaptureStatus:
        # The mux no longer blocks the loop, so a second stop can arrive mid-stop: it joins this one.
        if self._stop_task is None:
            self._stop_task = asyncio.ensure_future(self._stop_capture())
            self._stop_task.add_done_callback(self._clear_stop_task)
        return await asyncio.shield(self._stop_task)

    def _clear_stop_task(self, task) -> None:
        if self._stop_task is task:
            self._stop_task = None

    async def _stop_capture(self) -> CaptureStatus:
        if not self._capturing:
            raise RuntimeError("Not capturing")

        self._starting = False
        # Mark stopping now (before the ~1-2s stream teardown + mux) so the LED
        # fast-blinks from the moment stop begins until the capture is fully down.
        self._stopping = True
        # Keep _capturing = True until ALL streams have stopped, to
        # prevent the daemon poll loop (get_state) from doing direct
        # I2C reads while the angle capture thread is still running.

        # Per-phase timing for a one-line summary at the end. Useful for
        # diagnosing where the "LED-blinks-too-long-on-stop" time goes.
        t_phases: dict[str, float] = {}

        # Grab sync-clock duration before stopping streams (monotonic,
        # same clock used by all stream timestamps — no wall-clock drift).
        duration_ms = self._sync.get_timestamp_ms()

        # Audible cue (descending, mirroring the ascending one at start) — HERE,
        # at the top of the teardown: the stream stops below flip their recording
        # flag at once and only THEN spend ~1-2s muxing, so this is the instant
        # frames stop being saved. Placing it
        # after the muxes instead would report "episode written", a second or two
        # after the take actually ended.
        if self._speaker is not None:
            self._speaker.play_stop()

        # A teardown that raises (the mux fails on a full SD card, picamera2
        # errors out...) must still end the capture: otherwise _stopping stays
        # True (the LED fast-blinks forever) and _capturing too, so only a
        # second press got the device out — with an episode left behind
        # without metadata.json. See _abort_stop. (A FrameAlignmentError is
        # not such a failure: the take is saved, marked invalid, below.)
        oakd_fut = None
        try:
            # Stop angle BEFORE camera. camera.stop() runs ffmpeg muxing
            # which takes ~1-2s — if angle capture is still running during
            # muxing, samples extend past the video duration.
            _t = time.monotonic()
            angle_samples = None
            angle_count = 0
            if self._angle:
                angle_data = self._angle.stop()
                angle_count = len(angle_data.samples)
                angle_samples = angle_data.samples if angle_data.samples else None
            self._note_angle_output(angle_samples)
            t_phases["angle_stop"] = (time.monotonic() - _t) * 1000

            # Stop the IMU here too (before the camera mux), so its samples don't
            # extend past the video duration. Spent on stop(); re-detected next take.
            _t = time.monotonic()
            imu_samples = None
            imu_count = 0
            imu_sensor = self._imu.sensor if self._imu is not None else None
            if self._imu is not None:
                imu, self._imu = self._imu, None
                imu_data = imu.stop()
                imu_count = len(imu_data.accel)
                imu_samples = imu_data if imu_data.accel else None
            t_phases["imu_stop"] = (time.monotonic() - _t) * 1000

            # Finalize OAK and RPi camera concurrently. Both flip their "recording"
            # flag immediately (capture stops at once) and then spend ~1-2s muxing
            # H.264 → mp4. Running both finalizes in executors overlaps the muxes (the OAK also muxes left/right
            # in parallel internally), cutting the stop/save time to ~the single
            # longest mux. Angle is already stopped above, so the "angle must stop
            # before the camera mux" ordering still holds.
            import asyncio
            loop = asyncio.get_event_loop()
            _t_muxes = time.monotonic()
            if self._oakd and self._oakd.is_recording:
                oakd_fut = loop.run_in_executor(None, self._oakd.stop_recording)
            _t_cam = time.monotonic()
            self._needs_reinit = True  # the camera is being closed
            video_valid = True
            try:
                frame_timestamps = await loop.run_in_executor(None, self._camera.stop)
            except FrameAlignmentError as exc:
                # Not a failed stop: the take is kept, marked invalid.
                video_valid = False
                frame_timestamps = self._camera.frame_timestamps
                logger.error("Video timestamp alignment failed: %s", exc)
            frame_provenance = self._camera.frame_provenance
            t_phases["camera_stop"] = (time.monotonic() - _t_cam) * 1000
            oakd_stats = await oakd_fut if oakd_fut is not None else None
            t_phases["muxes_wallclock"] = (time.monotonic() - _t_muxes) * 1000
        except Exception as exc:
            return await self._abort_stop(exc, oakd_fut, duration_ms)

        # NOW safe to clear flag — all streams stopped, no I2C contention.
        self._capturing = False
        self._stopping = False  # teardown done → LED goes off (idle)
        self._disk_checked_at = None  # re-measure: this take used up space

        # If the daemon auto-enabled the OAK-D for this capture, keep it warm
        # for the grace period so a back-to-back recording starts instantly,
        # then power it down to save battery. A user-enabled OAK-D (auto flag
        # cleared) is left on for live view.
        if self._oakd_auto_enabled and self.is_oakd_initialized:
            self._schedule_oakd_keepalive()

        duration = round(duration_ms / 1000.0, 2)

        # Compute actual video FPS from frame timestamps
        actual_fps = float(FPS)
        video_span_ms = 0.0
        if len(frame_timestamps) >= 2:
            video_span_ms = frame_timestamps[-1] - frame_timestamps[0]
            if video_span_ms > 0:
                actual_fps = round((len(frame_timestamps) - 1) / (video_span_ms / 1000.0), 3)

        status = CaptureStatus(
            is_capturing=False,
            episode_id=self._episode_dir.name if self._episode_dir else None,
            duration_seconds=duration,
            frame_count=self._camera.frame_count,
            # Prefer the standalone IMU when one was active this take; otherwise
            # fall back to the depth camera's built-in IMU count (OAK-D).
            imu_sample_count=(imu_count if imu_sensor is not None
                              else (oakd_stats.get("imu_samples", 0) if oakd_stats else 0)),
            angle_sample_count=angle_count,
            valid=video_valid,
        )

        # Build the metadata dict now so all values are captured while state
        # is still live; the actual write is deferred to the finalize task.
        urdf_name = f"grabette_{settings.hand}"
        urdf_path = _URDF_ROOT / urdf_name / "robot.urdf"
        meta = {
            "duration_seconds": status.duration_seconds,
            "frame_count": status.frame_count,
            "imu_sample_count": status.imu_sample_count,
            "angle_sample_count": status.angle_sample_count,
            "fps": actual_fps,
            "video_timestamp_alignment": self._camera.timestamp_alignment,
            "backend": "rpi",
            # Identity + convention tags — let downstream readers know which
            # device + handedness recorded this episode and which sign
            # convention the angle samples follow. Legacy episodes without
            # these fields predate the positive-closing flip; readers should
            # treat absent `angle_convention` as the legacy negative-closing
            # convention.
            "hand": settings.hand,
            "angle_convention": "positive_closing",
            "device_id": settings.device_id,
            # Which URDF was used for frames.json (matches settings.hand;
            # explicit for downstream traceability).
            "urdf": urdf_name,
        }
        if not video_valid:
            meta["valid"] = False
        if oakd_stats:
            # Per-stream capture stats. Key is "dcam" since the camera may be an
            # OAK-D or a Gemini 305; readers accept the legacy "oakd" too.
            meta["dcam"] = oakd_stats

        # A stalled writer loop drops frames and has come with a >1 s
        # Arducam/depth desync — flag it so the take gets redone.
        rgb_max_gap_ms = max((b - a for a, b in zip(frame_timestamps, frame_timestamps[1:])),
                             default=0.0)
        streams = [("rgb", len(frame_timestamps), video_span_ms, rgb_max_gap_ms, FPS)]
        if oakd_stats and oakd_stats.get("left_span_ms") is not None:
            streams.append(("depth", oakd_stats.get("left_frames", 0),
                            oakd_stats["left_span_ms"],
                            oakd_stats.get("left_max_gap_ms", 0.0), self._oakd.fps))
        frame_drops = _dropped_streams(streams)
        if frame_drops:
            meta["frame_drops"] = frame_drops

        meta["depth_camera"] = _camera_metadata(self._depth_camera, self._oakd)

        # Standalone IMU provenance (which chip actually recorded imu_data.json).
        if imu_sensor is not None:
            meta["imu"] = {"sensor": imu_sensor, "hz": self._imu_hz,
                           "sample_count": imu_count}

        # Drain the sync metadata while state is still live — _take_sync_metadata
        # consumes it, so it has to happen here and not in the deferred writer.
        sync_meta = self._take_sync_metadata()
        if sync_meta:
            meta["sync"] = sync_meta

        # Snapshot episode_dir + clear so a fast restart doesn't collide.
        episode_dir = self._episode_dir
        self._episode_dir = None
        self._sync.reset()

        # Defer file writes AND hardware re-init OUT of the stop path. The
        # devices are already stopped and the mp4s already flushed by this
        # point, so persisting JSON sidecars + copying calibration + parsing
        # the URDF for frames.json doesn't need to gate the "LED can go off"
        # moment. call_soon schedules the callback right after this coroutine
        # returns, on the same event loop — the caller (button listener /
        # REST endpoint) sees stop_capture complete immediately.
        self._finalizing = True
        self._finalizing_episode = episode_dir.name if episode_dir else None
        loop.call_soon(
            self._finalize_and_reinit,
            episode_dir, frame_timestamps, angle_samples, meta, urdf_path,
            frame_provenance, imu_samples,
        )

        total_ms = t_phases.get("angle_stop", 0) + t_phases.get("muxes_wallclock", 0)
        logger.info(
            "RpiBackend capture stopped [ms: %s  total_awaited=%.0f]  file writes deferred",
            " ".join(f"{k}={v:.0f}" for k, v in t_phases.items()),
            total_ms,
        )
        return status

    async def _abort_stop(self, exc: Exception, oakd_fut, duration_ms: float) -> CaptureStatus:
        """End a capture whose stream teardown raised.

        The take is lost, but the device must not be: back to idle (the LED stops
        fast-blinking), cameras re-created before the next start, the error cue
        played here — the stop then RETURNS normally, so every caller files the
        episode like any other and the dashboard reports it as failed, with the
        reason in its metadata.json when the card still takes the write. Nothing
        is deferred: there is nothing left to save.
        """
        logger.exception("Capture teardown failed — episode marked as failed")
        # The OAK-D mux runs in an executor and may still be writing: let it
        # finish (or fail) before declaring the device idle.
        if oakd_fut is not None:
            try:
                await oakd_fut
            except Exception:
                logger.exception("Depth camera teardown failed too")
        # The teardown may have raised before the IMU was stopped: stop it
        # here, and clear it so _reinit_hardware re-detects it for the next take.
        imu, self._imu = self._imu, None
        if imu is not None:
            try:
                imu.stop()
            except Exception:
                logger.exception("IMU teardown failed too")
                imu.close()
        self._needs_reinit = True
        self._capturing = False
        self._stopping = False
        if self._oakd_auto_enabled and self.is_oakd_initialized:
            self._schedule_oakd_keepalive()

        episode_dir = self._episode_dir
        self._episode_dir = None
        self._sync.reset()
        self._take_sync_metadata()  # belongs to this episode; never to the next

        reason = _exc_text(exc)
        if len(reason) > 300:  # ffmpeg's stderr: its banner first, the error last
            reason = "…" + reason[-300:]
        self._disk_checked_at = None  # the take may well have filled the card
        if self.disk_space_error:
            reason = f"{self.disk_space_error} ({reason})"
        status = CaptureStatus(
            is_capturing=False,
            episode_id=episode_dir.name if episode_dir else None,
            duration_seconds=round(duration_ms / 1000.0, 2),
            valid=False,
        )
        if episode_dir is not None:
            try:
                write_json_atomic(episode_dir / "metadata.json", {
                    "duration_seconds": status.duration_seconds,
                    "frame_count": 0,
                    "imu_sample_count": 0,
                    "angle_sample_count": 0,
                    "backend": "rpi",
                    "hand": settings.hand,
                    "device_id": settings.device_id,
                    "valid": False,
                    "stop_error": reason,
                })
            except Exception:
                # Typically the full card that broke the teardown in the first
                # place: the episode then reads as "metadata missing".
                logger.exception("Could not write metadata.json for failed episode %s",
                                 episode_dir.name)
        if self._speaker is not None:
            self._speaker.play_error()

        # Same as the deferred finalize of a normal stop: ready the hardware
        # for the next take, off the stop path.
        asyncio.get_event_loop().call_soon(self._reinit_after_failed_stop)
        return status

    def _reinit_after_failed_stop(self) -> None:
        try:
            self._reinit_hardware()
        except Exception:
            logger.exception("Hardware re-init after a failed stop failed")

    def _finalize_and_reinit(
        self,
        episode_dir,
        frame_timestamps,
        angle_samples,
        meta,
        urdf_path,
        frame_provenance=None,
        imu_samples=None,
    ) -> None:
        """Deferred post-stop work: JSON writes + calibration + frames + reinit.

        Runs on the event loop AFTER stop_capture returns (scheduled via
        loop.call_soon). Everything here is best-effort: a failure logs a
        warning but doesn't propagate — the recording is already saved by
        the time we reach this point.
        """
        _t = time.monotonic()
        writes_ok = True
        try:
            if episode_dir:
                (episode_dir / "frame_timestamps.json").write_text(
                    json.dumps(frame_timestamps)
                )
                if angle_samples is not None:
                    (episode_dir / "angle_data.json").write_text(
                        json.dumps({"samples": angle_samples})
                    )
                # Standalone IMU → imu_data.json (UMI/SLAM GoPro-style format).
                if imu_samples is not None:
                    write_imu_json(
                        imu_samples.accel, imu_samples.gyro,
                        meta.get("fps", float(FPS)),
                        episode_dir / "imu_data.json",
                    )
                # Canonical RPi fisheye calibration (KannalaBrandt8).
                if _CAMERA_INTRINSICS_SRC.is_file():
                    (episode_dir / "rpi_camera_intrinsics.json").write_bytes(
                        _CAMERA_INTRINSICS_SRC.read_bytes()
                    )
                else:
                    logger.warning(
                        "Camera intrinsics file missing at %s — episode will lack "
                        "rpi_camera_intrinsics.json", _CAMERA_INTRINSICS_SRC,
                    )
                # URDF-derived frame transforms (incl. T_camera_in_dcam_left).
                if urdf_path.is_file():
                    try:
                        frames_payload = build_frames_payload(urdf_path, meta["hand"])
                        (episode_dir / "frames.json").write_text(
                            json.dumps(frames_payload, indent=2)
                        )
                    except Exception as e:
                        logger.warning("Could not build frames.json from %s: %s", urdf_path, e)
                else:
                    logger.warning(
                        "URDF missing at %s — episode will lack frames.json", urdf_path,
                    )
                if frame_provenance is not None and not frame_provenance.save():
                    meta["valid"] = False
                # metadata.json goes last so its presence signals the episode
                # is fully saved to any watcher.
                write_json_atomic(episode_dir / "metadata.json", meta)
        except Exception:
            logger.exception("Deferred file writes failed")
            writes_ok = False
        writes_ms = (time.monotonic() - _t) * 1000

        # Audible "the episode is on disk" — the mp4 muxes finished back in
        # stop_capture, and metadata.json (written last, on purpose, as the
        # marker that an episode is complete) has just landed. So this is the
        # point where the device can be moved or powered off. Placed BEFORE the
        # hardware re-init below, which is preparation for the NEXT capture and
        # has nothing to do with this episode being saved. A failed write buzzes
        # instead — an episode that didn't persist is exactly what an operator
        # must not learn about later from the journal.
        if self._speaker is not None:
            if writes_ok and meta.get("valid", True) and not meta.get("frame_drops"):
                self._speaker.play_saved()
            else:
                self._speaker.play_error()
        # The episode is on disk and its cue is out: a waiting goal cue may go
        # (see app.main._play_goal_when_saved). The re-init below is for the next take.
        self._finalizing = False
        self._finalizing_episode = None

        _t = time.monotonic()
        try:
            self._reinit_hardware()
        except Exception:
            logger.exception("Deferred hardware re-init failed")
        reinit_ms = (time.monotonic() - _t) * 1000

        logger.info(
            "RpiBackend post-stop finalize: writes=%.0fms reinit=%.0fms",
            writes_ms, reinit_ms,
        )

    def _reinit_hardware(self) -> None:
        """Re-create the RPi camera (picamera2 needs a fresh instance after a
        stop) and re-init angle sensors, readying them for the next capture.
        Deferred out of stop_capture so it never delays the stop/save; normally
        runs during idle (scheduled via loop.call_soon), with start_capture as a
        fast-restart fallback. Idempotent — the flag guards against double-run."""
        if not self._needs_reinit:
            return
        self._init_camera()
        if self._enable_angle:
            self._init_angle_sensors()
        if self._enable_imu and self._imu is None:
            self._init_imu()
        self._needs_reinit = False

    def get_capture_status(self) -> CaptureStatus:
        duration = 0.0
        if self._capturing and self._sync and self._sync.is_started:
            duration = self._sync.get_timestamp_ms() / 1000.0

        frame_count = self._camera.frame_count if self._camera else 0
        angle_count = self._angle.sample_count if self._angle else 0
        imu_count = self._oakd.imu_sample_count if (self._oakd and self._oakd.is_recording) else 0

        # NB: this runs on the daemon's 50 Hz poll loop (get_state builds it), so
        # everything here must stay in-memory and cheap. busy_reason measures
        # ~1 us — keep it that way rather than caching it, since the gate reads
        # the same value and must not answer from a stale one.
        return CaptureStatus(
            is_capturing=self._capturing,
            is_starting=self._starting,
            blocked_reason=self.hardware_error or self.busy_reason,
            needs_calibration=self.needs_calibration,
            storage_error=self.disk_space_error,
            episode_id=self._episode_dir.name if self._episode_dir else None,
            duration_seconds=round(duration, 2),
            frame_count=frame_count,
            imu_sample_count=imu_count,
            angle_sample_count=angle_count,
        )

    @property
    def is_capturing(self) -> bool:
        return self._capturing

    @property
    def is_starting(self) -> bool:
        return self._starting

    @property
    def is_stopping(self) -> bool:
        return self._stopping

    @property
    def is_finalizing(self) -> bool:
        return self._finalizing

    @property
    def busy_episode_id(self) -> str | None:
        if self._capturing and self._episode_dir is not None:
            return self._episode_dir.name
        return self._finalizing_episode if self._finalizing else None

    def _note_angle_output(self, angle_samples) -> None:
        """Record whether the finished recording actually produced angle data.

        The OTHER way a device silently fills its card with unconvertible
        episodes: the sensors came up fine, then produced nothing for the whole
        take — so stop_capture writes no angle_data.json and the episode is
        rejected upstream, exactly as if they had never initialised. This episode
        is already lost, but the SESSION doesn't have to be: latch the fault so
        the next start is refused and the LED says why. Zero samples across an
        entire recording is a dead sensor, not a hiccup.

        Samples present clears the fault: they are proof the sensors work, which
        is the only proof an init alone cannot give."""
        if not self._enable_angle:
            return  # deliberately angle-less setup — nothing to judge
        if angle_samples is None:
            self._set_hw_error(_HW_ANGLE, _ANGLE_FAULT_MSG.format(
                what="produced no samples during the last recording"))
            logger.error("Angle sensors produced no samples for %s — recording "
                         "disabled until they come back",
                         self._episode_dir.name if self._episode_dir else "?")
        else:
            self._clear_hw_error(_HW_ANGLE)

    def _set_hw_error(self, key: str, message: str) -> None:
        self._hw_faults[key] = message

    def _clear_hw_error(self, key: str) -> None:
        """Drop one fault — only ever called by the bring-up that proves it gone.

        Per key, never wholesale: clearing everything on one sensor's success is
        how a live fault on the other silently disappears."""
        self._hw_faults.pop(key, None)

    @property
    def depth_camera_error(self) -> str:
        """The depth camera's own fault, out of hardware_error ("" = none), so
        the dashboard can put it under the depth camera rather than quote every
        fault the device has."""
        return self._hw_faults.get(_HW_OAKD, "")

    @property
    def hardware_error(self) -> str:
        """Why this grabette must not record right now ("" = fine).

        Set by _init_camera (no RGB camera), _init_oakd (no OAK-D offline
        calibration), _init_angle_sensors
        / stop_capture (no gripper angle data) and _check_angle_calibration
        (angle sensors never zeroed). Read by start_capture and
        prepare_capture (which refuse) and by the button listener's LED monitor
        (which blinks the error pattern), so a fault is visible on the device
        itself and not only in the logs. Every live fault is reported, in a fixed
        order: fixing one and still being refused, with no clue about the other,
        is a maddening way to spend an afternoon.

        A nearly full SD card comes first: it is not latched like the others but
        measured live (disk_space_error), and clears as soon as space is freed."""
        faults = [self._hw_faults[k] for k in _HW_ORDER if k in self._hw_faults]
        disk = self.disk_space_error
        if disk:
            faults.insert(0, disk)
        return " / ".join(faults)

    @property
    def disk_space_error(self) -> str:
        """Why the SD card cannot take a recording ("" = enough free space).

        Not reported while a capture runs or stops: crossing the threshold
        mid-take does not stop it from saving, and the error LED would hide the
        recording state. The stop path re-reads it so a take that DID fill the
        card shows the fault straight away."""
        if self._capturing or self._stopping:
            return ""
        now = time.monotonic()
        if self._disk_checked_at is None or now - self._disk_checked_at >= _DISK_CHECK_S:
            self._disk_checked_at = now
            self._disk_error = _disk_space_message(
                _free_bytes(settings.data_dir), settings.min_free_disk_gb)
        return self._disk_error

    def get_frame_jpeg(self) -> bytes | None:
        """Capture a JPEG frame from picamera2.

        Returns None during active capture to avoid competing with the
        H.264 encoder for camera resources (preserves frame timing).
        """
        if self._capturing:
            return None
        if self._camera and self._camera._picam2:
            try:
                import io
                buf = io.BytesIO()
                self._camera._picam2.capture_file(buf, format="jpeg")
                return buf.getvalue()
            except Exception as e:
                logger.debug("Failed to capture JPEG: %s", e)
        return None

    def get_depth_jpeg(self) -> bytes | None:
        """Return latest OAK-D depth frame as a colorized JPEG.

        Available both during capture and at idle (the OAK-D pipeline runs
        continuously after start()). Returns None if OAK-D is not present
        or no depth frame has arrived yet.
        """
        if self._oakd and self._oakd.is_initialized:
            try:
                return self._oakd.get_depth_jpeg()
            except Exception as e:
                logger.debug("Failed to get depth JPEG: %s", e)
        return None
