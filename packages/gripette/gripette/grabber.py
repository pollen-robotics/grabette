"""FrameGrabber — one capture thread that always holds the newest frame.

Every camera consumer (StreamState, GetLatestFrame, the dashboard through
them) reads from here instead of capturing for itself. Two reasons:

  - Latency. A server-streaming client that reads slower than the stream rate
    gets an ever-growing backlog (gRPC buffers the unread frames: measured
    3.6 s behind at a 10 Hz reader, 6.7 s at 5 Hz). GetLatestFrame lets a
    client ask for the newest frame when it is ready instead, which needs a
    newest frame to exist independently of any stream.
  - One camera, one encoder. Capturing per stream would encode every frame
    once per client on a Pi Zero 2W.

Freshness is the safety property: the policy must never act on a frozen
image. A frame is only served while it is younger than MAX_FRAME_AGE_S
(publish time, not exposure time, so it does not depend on the sensor clock),
and a camera that keeps failing still kills the process for systemd to
restart it, as before.
"""

import logging
import os
import threading
import time

from .proto import gripper_pb2

logger = logging.getLogger(__name__)

# A wedged camera stack does not recover in-process; a service restart does
# (field-validated). After this many consecutive capture failures, exit so
# systemd (Restart=on-failure) brings the service back on its own.
MAX_CONSECUTIVE_CAMERA_FAILURES = 3

# A frame older than this is refused rather than served. Far above a normal
# frame interval (67 ms at 15 Hz), far below the 5 s capture timeout, so a
# wedged camera shows as an error within a second instead of a frozen image.
MAX_FRAME_AGE_S = 1.0


class FrameGrabber:
    """Captures at `rate_hz` in a thread; serves the newest fresh frame."""

    def __init__(self, camera, motors, sync, rate_hz: float):
        self._camera = camera
        self._motors = motors
        self._sync = sync
        self._interval = 1.0 / rate_hz
        self._cond = threading.Condition()
        self._latest: gripper_pb2.GripperFrame | None = None
        self._published_mono = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="frame-grabber", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def latest(self) -> gripper_pb2.GripperFrame | None:
        """Newest frame, or None if there is no fresh one (camera failing)."""
        with self._cond:
            return self._fresh_latest()

    def wait_newer(self, after_sequence: int, timeout: float = MAX_FRAME_AGE_S):
        """Block until a fresh frame with sequence > after_sequence exists.

        Returns it, or None if none arrives within `timeout`.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                frame = self._fresh_latest()
                if frame is not None and frame.sequence > after_sequence:
                    return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def _fresh_latest(self):
        # Caller holds self._cond.
        if self._latest is None or time.monotonic() - self._published_mono > MAX_FRAME_AGE_S:
            return None
        return self._latest

    def _run(self) -> None:
        sequence = 0
        failures = 0
        next_time = time.monotonic()
        while not self._stop.is_set():
            try:
                jpeg_data, sensor_time_s = self._camera.capture_frame()
            except Exception:
                failures += 1
                self._on_failure(failures)
            else:
                failures = 0
                self._publish(jpeg_data, sensor_time_s, sequence)
                sequence += 1

            # Accumulator-pattern sleep to avoid drift. In video mode the
            # sensor runs at this same rate and the capture itself paces the
            # loop; the sleep matters in still/mock mode.
            next_time += self._interval
            sleep_duration = next_time - time.monotonic()
            if sleep_duration > 0:
                time.sleep(sleep_duration)
            else:
                # Fell behind (slow capture): don't try to catch up in a burst.
                next_time = time.monotonic()

    def _on_failure(self, failures: int) -> None:
        logger.exception("Camera failure %d/%d", failures, MAX_CONSECUTIVE_CAMERA_FAILURES)
        # Readers must see the failure now, not after MAX_FRAME_AGE_S.
        with self._cond:
            self._latest = None
        if failures >= MAX_CONSECUTIVE_CAMERA_FAILURES:
            # os._exit, not sys.exit: sys.exit from a thread only kills the
            # thread, and the graceful shutdown path can itself hang on the
            # wedged pipeline. Hard nonzero exit → systemd restarts. Gripper
            # motors hold their last goal through the ~10 s gap
            # (firmware-side torque).
            logger.critical(
                "Camera wedged (%d consecutive failures) — exiting for systemd restart",
                failures,
            )
            os._exit(1)

    def _publish(self, jpeg_data: bytes, sensor_time_s: float, sequence: int) -> None:
        # Motor state is read right after the frame is delivered, i.e. some
        # tens of ms after the exposure timestamp_ms refers to. The bus loop
        # caches it, so these calls do not touch the serial bus.
        pos1, pos2 = self._motors.read_positions()
        load1, load2 = self._motors.get_present_load()
        frame = gripper_pb2.GripperFrame(
            jpeg_data=jpeg_data,
            motor_state=gripper_pb2.MotorState(
                motor1_position=pos1,
                motor2_position=pos2,
                motor1_load=load1,
                motor2_load=load2,
            ),
            timestamp_ms=self._sync.to_timestamp_ms(sensor_time_s),
            sequence=sequence,
        )
        with self._cond:
            self._latest = frame
            self._published_mono = time.monotonic()
            self._cond.notify_all()
