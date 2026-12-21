"""Real RPi hardware backend using picamera2 + BMI088 IMU."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from casquette.backend.base import Backend
from casquette.config import DEFAULT_IMU_CANDIDATES, settings
from casquette.models import CaptureStatus, IMUSample, SensorState
from casquette.output import _write_json_atomic as write_json_atomic
from casquette.output import write_imu_json

logger = logging.getLogger(__name__)

FPS = 46

# Faults that make this casquette refuse to record, beyond the IMU missing at
# startup and the card being full. Keyed so each is set and cleared only by the
# check that proves it, never wholesale (clearing all on one success is how a
# live fault on another part silently disappears). Reported in this order.
_F_CAMERA = "camera"                # did not open, or opens but gives no frame
_F_CAMERA_OUTPUT = "camera_output"  # the last take recorded 0 frames
_F_IMU_OUTPUT = "imu_output"        # the last take recorded 0 IMU samples
_FAULT_ORDER = (_F_CAMERA, _F_CAMERA_OUTPUT, _F_IMU_OUTPUT)

# A take shorter than this is too short to judge "0 frames / 0 samples" (a
# start immediately followed by a stop): it is not held against the sensor.
_MIN_TAKE_S_TO_JUDGE = 1.0
_IMU_PROBE_S = 0.2

_CAMERA_FAULT_MSG = ("camera {what}: recording is impossible. Check the camera "
                     "ribbon, then power the casquette off and on.")
_OUTPUT_FAULT_MSG = ("{part} recorded nothing during the last recording ({detail}) "
                     "and did not recover: recording is disabled. Power the "
                     "casquette off and on.")


def _exc_text(e: BaseException) -> str:
    return str(e) or type(e).__name__


class RpiBackend(Backend):
    """Backend using real RPi camera and BMI088 IMU hardware."""

    def __init__(
        self, imu_hz: int = 200,
        imu_candidates: list[tuple[str, int, dict]] | None = None,
    ) -> None:
        self._running = False
        self._start_time: float | None = None
        self._capturing = False
        self._capture_session_dir: Path | None = None
        self._imu_hz = imu_hz
        self._imu_candidates = (
            imu_candidates if imu_candidates is not None else DEFAULT_IMU_CANDIDATES
        )
        self._wall_clock_start: str | None = None
        self._imu_init_error: str = ""  # why the IMU failed to init at startup
        self._hw_faults: dict[str, str] = {}  # see _FAULT_ORDER

        self._sync = None
        self._camera = None
        self._imu = None

    async def start(self) -> None:
        from casquette.hardware.sync import SyncManager

        self._sync = SyncManager()

        # Best-effort like the IMU: a missing camera used to raise out of here,
        # leaving the daemon in ERROR — the fleet then saw a healthy casquette
        # (no backend fault) and only learnt at the start ("daemon not ready").
        # Now it is a named fault, and the IMU stream + API stay up.
        logger.info("Initializing camera...")
        self._open_camera()

        # IMU init is best-effort. The HAT IMU may be absent, mis-wired, or a
        # different chip across hardware revisions (older BMI088, newer
        # LSM6DSV16X). Failing here used to kill the whole daemon (and hence the
        # camera stream + REST API). _detect_imu auto-detects whichever is
        # present and returns None otherwise, so bring-up never crashes;
        # get_state() handles imu=None and start_capture() refuses to record
        # without one.
        logger.info("Initializing IMU...")
        self._imu = self._detect_imu()

        self._running = True
        self._start_time = time.time()
        logger.info("RpiBackend started (IMU=%s)",
                    self._imu.sensor if self._imu else "DISABLED")

    def _detect_imu(self):
        """Auto-detect the HAT IMU (LSM6DSV16X or BMI088) on the IMU I2C bus.

        Returns an initialized ImuCapture, or None when no IMU answers — so a
        mixed fleet (old BMI088 units, new LSM6DSV16X ones) and a device with no
        working IMU both bring up cleanly. Never raises.
        """
        from casquette.hardware.imu import detect_imu_capture
        imu = detect_imu_capture(self._sync, self._imu_candidates, self._imu_hz)
        # Remembered for hardware_error, which the fleet shows the operator.
        tried = ", ".join(f"{sensor} on bus {bus}" for sensor, bus, _ in self._imu_candidates)
        self._imu_init_error = "" if imu is not None else f"no IMU answered on I2C; tried {tried}"
        return imu

    async def stop(self) -> None:
        if self._capturing:
            await self.stop_capture()
        self._running = False
        self._start_time = None
        logger.info("RpiBackend stopped")

    def get_state(self) -> SensorState:
        imu = None

        if self._capturing:
            if self._imu and self._imu._samples.accel:
                last_accel = self._imu._samples.accel[-1]
                last_gyro = self._imu._samples.gyro[-1] if self._imu._samples.gyro else {"cts": 0, "value": [0, 0, 0]}
                imu = IMUSample(
                    timestamp_ms=last_accel["cts"],
                    accel=tuple(last_accel["value"]),
                    gyro=tuple(last_gyro["value"]),
                )
        else:
            if self._imu is not None:
                try:
                    live = self._imu.read_live()
                except Exception:
                    live = None
                if live is not None:
                    imu = IMUSample(
                        timestamp_ms=time.time() * 1000,
                        accel=live[0],
                        gyro=live[1],
                    )

        return SensorState(imu=imu, capture=self.get_capture_status())

    def _open_camera(self) -> None:
        """Open the camera and check it delivers a frame; latch _F_CAMERA if not.

        A frame delivered also clears _F_CAMERA_OUTPUT: it is the proof that a
        camera which recorded nothing last time works again."""
        from casquette.hardware.camera import VideoCapture

        cam = VideoCapture(self._sync, fps=FPS, exposure_us=settings.camera_exposure_us,
                           buffer_count=settings.camera_buffer_count)
        try:
            cam.init_camera()
        except Exception as e:  # noqa: BLE001
            cam.close()
            self._camera = None
            self._hw_faults[_F_CAMERA] = _CAMERA_FAULT_MSG.format(
                what=f"not detected ({_exc_text(e)})")
            logger.error("Camera unusable — recording disabled: %s", e)
            return
        self._camera = cam  # kept open even without frames: the preview may say more
        if not cam.probe_frame():
            self._hw_faults[_F_CAMERA] = _CAMERA_FAULT_MSG.format(
                what="opens but delivers no frames")
            logger.error("Camera delivers no frames — recording disabled")
            return
        self._hw_faults.pop(_F_CAMERA, None)
        if self._hw_faults.pop(_F_CAMERA_OUTPUT, None):
            logger.info("Camera delivers frames again — recording re-enabled")

    def _probe_imu_capture(self) -> bool:
        """Whether a short FIFO capture yields samples — the only proof that an
        IMU which recorded nothing works again (it answering a live read is
        not: the take's samples come from the FIFO). The capture closes the
        driver, so the IMU is re-detected afterwards either way."""
        if self._imu is None:
            return False
        try:
            self._sync.start()
            self._imu.start_capture()
            time.sleep(_IMU_PROBE_S)
            got = len(self._imu.stop().accel) > 0
        except Exception as e:  # noqa: BLE001
            logger.warning("IMU probe failed: %s", e)
            got = False
        finally:
            self._sync.reset()
        self._imu = self._detect_imu()
        return got

    def _judge_take(self, duration_s: float, frames: int, imu_samples: int) -> None:
        """Latch a fault for a part that recorded nothing over a real take, so
        the next start is refused instead of losing take after take. The camera
        is cleared by _open_camera's frame probe (run right after this, on the
        reopen), the IMU by a short FIFO probe here."""
        if duration_s < _MIN_TAKE_S_TO_JUDGE:
            return
        if frames == 0:
            self._hw_faults[_F_CAMERA_OUTPUT] = _OUTPUT_FAULT_MSG.format(
                part="the camera", detail=f"0 frames in {duration_s:.1f} s")
        else:
            self._hw_faults.pop(_F_CAMERA_OUTPUT, None)
        if imu_samples == 0:
            self._hw_faults[_F_IMU_OUTPUT] = _OUTPUT_FAULT_MSG.format(
                part="the IMU", detail=f"0 samples in {duration_s:.1f} s")
        else:
            self._hw_faults.pop(_F_IMU_OUTPUT, None)

    @property
    def hardware_error(self) -> str:
        """Why this casquette must not record right now ("" = fine).

        Every live fault, in a fixed order — the full card first (measured
        live), then the camera, the IMU missing at startup, and the parts that
        recorded nothing last time — so fixing one and still being refused never
        comes without a clue about the next."""
        faults = []
        disk = super().hardware_error  # free space on the card
        if disk:
            faults.append(disk)
        if self._running:
            faults += [self._hw_faults[k] for k in _FAULT_ORDER[:1] if k in self._hw_faults]
            if self._imu is None:
                why = f" ({self._imu_init_error})" if self._imu_init_error else ""
                faults.append(f"IMU not detected{why}: recording is impossible. "
                              "Check the IMU wiring, then power the casquette off and on.")
            faults += [self._hw_faults[k] for k in _FAULT_ORDER[1:] if k in self._hw_faults]
        return " / ".join(faults)

    async def start_capture(self, session_dir: Path) -> None:
        if self._capturing:
            raise RuntimeError("Already capturing")
        if self._imu is None:
            raise RuntimeError(
                "Cannot capture: IMU is not available "
                "(init failed at startup — camera stream still works, "
                "but recording requires the IMU)."
            )
        if self._camera is None:
            raise RuntimeError(f"Cannot capture: {self.hardware_error or 'camera not available'}")
        self._refuse_if_disk_full()

        self._capture_session_dir = session_dir
        self._wall_clock_start = datetime.now(timezone.utc).isoformat()

        # Set flag BEFORE starting streams to prevent I2C contention
        self._capturing = True

        self._sync.start()
        self._imu.start_capture()
        self._camera.start_recording(session_dir / "raw_video.mp4")

        logger.info("RpiBackend capture started → %s", session_dir)

    @property
    def recording_started_utc(self) -> datetime | None:
        return self._sync.start_utc

    async def stop_capture(self) -> CaptureStatus:
        if not self._capturing:
            raise RuntimeError("Not capturing")

        duration_ms = self._sync.get_timestamp_ms()

        # Per-phase timing, emitted at DEBUG only (CASQUETTE_LOG_LEVEL=DEBUG).
        t_phases: dict[str, float] = {}

        # Stop IMU before camera (camera stop backgrounds the ffmpeg mux).
        _t = time.monotonic()
        imu_sensor = self._imu.sensor
        imu_samples = self._imu.stop()
        t_phases["imu_stop"] = (time.monotonic() - _t) * 1000
        _t = time.monotonic()
        camera = self._camera
        frame_timestamps = await asyncio.to_thread(camera.stop)
        alignment = camera.timestamp_alignment
        video_valid = camera.valid
        t_phases["camera_stop"] = (time.monotonic() - _t) * 1000

        # Fail LOUD on a wedged camera: 0 frames while the IMU kept running means
        # the camera frontend timed out. Without this the episode silently uploads
        # a 0-frame clip that only fails much later in the dataset build.
        camera_ok = len(frame_timestamps) > 0
        if not camera_ok:
            logger.error(
                "CAMERA PRODUCED 0 FRAMES — likely a frontend-timeout wedge; this "
                "recording is unusable (IMU=%d samples). Check camera / retry.",
                len(imu_samples.accel),
            )

        self._capturing = False

        duration = round(duration_ms / 1000.0, 2)

        # Compute actual video FPS
        actual_fps = float(FPS)
        video_span_ms = 0.0
        if len(frame_timestamps) >= 2:
            video_span_ms = frame_timestamps[-1] - frame_timestamps[0]
            if video_span_ms > 0:
                actual_fps = round((len(frame_timestamps) - 1) / (video_span_ms / 1000.0), 3)

        # Diagnostic: compare video and IMU durations
        imu_span_ms = 0.0
        if len(imu_samples.accel) >= 2:
            imu_span_ms = imu_samples.accel[-1]["cts"] - imu_samples.accel[0]["cts"]
        if video_span_ms > 0 and imu_span_ms > 0:
            drift_pct = abs(video_span_ms - imu_span_ms) / video_span_ms * 100
            logger.info("Sync diagnostic: video=%.1fms (%d frames, %.1f fps), "
                        "IMU=%.1fms (%d samples), drift=%.2f%%",
                        video_span_ms, len(frame_timestamps), actual_fps,
                        imu_span_ms, len(imu_samples.accel), drift_pct)
            if drift_pct > 2.0:
                logger.warning("Video-IMU drift %.2f%% exceeds 2%% threshold", drift_pct)

        status = CaptureStatus(
            is_capturing=False,
            session_id=self._capture_session_dir.name if self._capture_session_dir else None,
            duration_seconds=duration,
            frame_count=len(frame_timestamps),
            imu_sample_count=len(imu_samples.accel),
            valid=video_valid,
        )

        # Write output files
        _t = time.monotonic()
        if self._capture_session_dir:
            write_imu_json(
                imu_samples.accel,
                imu_samples.gyro,
                actual_fps,
                self._capture_session_dir / "imu_data.json",
            )
            # Per-frame video timestamps (ms, relative to recording start), same
            # format grabette writes. The post-process/fusion aligns casquette's
            # POV frames onto the bimanual episode timeline with these.
            (self._capture_session_dir / "frame_timestamps.json").write_text(
                json.dumps(frame_timestamps)
            )
            meta = {
                "duration_seconds": status.duration_seconds,
                "frame_count": status.frame_count,
                "imu_sample_count": status.imu_sample_count,
                "fps": actual_fps,
                "imu_hz": self._imu_hz,
                "imu_sensor": imu_sensor,
                "backend": "rpi",
                "device_id": settings.device_id,
                "wall_clock_start_utc": self._wall_clock_start,
                "camera_ok": camera_ok,
                "video_timestamp_alignment": alignment,
            }
            if not video_valid:
                meta["valid"] = False
            sync_meta = self.get_sync_metadata()
            if sync_meta:
                meta["sync"] = sync_meta
            metadata_path = self._capture_session_dir / "metadata.json"
            write_json_atomic(metadata_path, meta)
            camera.finalize(metadata_path)
        t_phases["file_writes"] = (time.monotonic() - _t) * 1000

        self._sync.reset()

        self._judge_take(duration, len(frame_timestamps), len(imu_samples.accel))

        # Re-initialize hardware for next capture.
        # NOTE: this runs synchronously inside stop_capture, so the caller
        # (and the /api/sync/stop RPC) waits for camera/IMU bring-up. If the
        # DEBUG timing below shows this dominates the stop budget, it could be
        # deferred off the event loop (grabette does this via loop.call_soon).
        _t = time.monotonic()
        self._open_camera()  # never raises; the frame probe may clear camera_output
        t_phases["camera_reinit"] = (time.monotonic() - _t) * 1000
        _t = time.monotonic()
        # Re-detect (already initialized on return); graceful None if it vanished.
        self._imu = self._detect_imu()
        if _F_IMU_OUTPUT in self._hw_faults and self._probe_imu_capture():
            logger.info("IMU records samples again — recording re-enabled")
            self._hw_faults.pop(_F_IMU_OUTPUT, None)
        t_phases["imu_reinit"] = (time.monotonic() - _t) * 1000

        self._capture_session_dir = None
        self._wall_clock_start = None
        logger.info("RpiBackend capture stopped")
        logger.debug(
            "RpiBackend.stop_capture timing ms: %s total=%.0f",
            " ".join(f"{k}={v:.0f}" for k, v in t_phases.items()),
            sum(t_phases.values()),
        )
        return status

    def get_capture_status(self) -> CaptureStatus:
        duration = 0.0
        if self._capturing and self._sync and self._sync.is_started:
            duration = self._sync.get_timestamp_ms() / 1000.0

        frame_count = self._camera.frame_count if self._camera else 0
        imu_count = self._imu.sample_count[0] if self._imu else 0

        return CaptureStatus(
            is_capturing=self._capturing,
            session_id=self._capture_session_dir.name if self._capture_session_dir else None,
            duration_seconds=round(duration, 2),
            frame_count=frame_count,
            imu_sample_count=imu_count,
        )

    @property
    def is_capturing(self) -> bool:
        return self._capturing

    def get_frame_jpeg(self) -> bytes | None:
        """Capture a JPEG frame. Returns None during active capture."""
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

    def get_frame_gray(self):
        """Green channel of the next main-stream frame (see Backend.get_frame_gray).

        Green rather than a luma conversion: it is a plain slice, so the copy is
        all the work done here, in the daemon, next to picamera2's threads."""
        if self._capturing:
            return None
        if self._camera and self._camera._picam2:
            try:
                import numpy as np
                frame = self._camera._picam2.capture_array("main")
                return np.ascontiguousarray(frame[:, :, 1])
            except Exception as e:
                logger.debug("Failed to capture a gray frame: %s", e)
        return None

    def get_camera_exposure_us(self) -> int:
        if self._camera is None:
            return 0
        return int(getattr(self._camera, "exposure_us", 0))

    def set_camera_exposure_us(self, us: int) -> int:
        if self._camera is None:
            raise RuntimeError("Camera not initialized")
        if self._capturing:
            # Changing exposure during a recording would create a
            # discontinuity in the video — refuse and let the caller
            # stop the capture first.
            raise RuntimeError("Cannot change exposure while capturing")
        return self._camera.set_exposure_us(int(us))
