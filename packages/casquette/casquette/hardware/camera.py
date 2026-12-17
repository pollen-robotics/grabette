"""Video capture using picamera2 with H.264 encoding."""

import functools
import gc
import heapq
import logging
import os
import queue
import subprocess
import threading
from pathlib import Path

from casquette.output import _write_json_atomic as write_json_atomic

from .frame_timing import FrameTiming
from .sync import SyncManager

logger = logging.getLogger(__name__)

OUTPUT_QUEUE_FRAMES = 300
# The hardware encoder sometimes swaps two consecutive pictures.
REORDER_WINDOW = 3


def _slice_type(frame) -> int | None:
    """H.264 slice_type (0 P, 1 B, 2 I) of the first slice, or None."""
    data = bytes(frame)
    pos = 0
    while (pos := data.find(b"\x00\x00\x01", pos)) != -1:
        pos += 3
        if pos < len(data) and data[pos] & 0x1F in (1, 5):
            rbsp = data[pos + 1:pos + 17].replace(b"\x00\x00\x03", b"\x00\x00")
            bits = "".join(f"{b:08b}" for b in rbsp)
            values, i = [], 0
            for _ in range(2):
                zeros = 0
                while i < len(bits) and bits[i] == "0":
                    zeros += 1
                    i += 1
                if i + zeros >= len(bits):
                    return None
                values.append(int(bits[i:i + zeros + 1], 2) - 1)
                i += zeros + 1
            return values[1] % 5
    return None


def _h264_file_output(path: Path, timing: FrameTiming):
    """H.264 file written on its own thread, reporting each picture to `timing`."""
    from picamera2.outputs import Output

    class H264FileOutput(Output):
        def __init__(self):
            super().__init__()
            self.queue_peak = 0
            self.reordered_count = 0
            self._file = open(path, "wb")
            self._have_keyframe = False
            self._held = []
            self._arrivals = 0
            self._max_pts = None
            self._last_written_pts = None
            self._queue = queue.Queue(maxsize=OUTPUT_QUEUE_FRAMES)
            self._writer = threading.Thread(
                target=self._write_queued, name="h264-writer", daemon=True)
            self._writer.start()

        def outputframe(self, frame, keyframe=True, timestamp=None, packet=None, audio=False):
            if audio:
                return
            self._queue.put((frame, keyframe, timestamp))
            self.queue_peak = max(self.queue_peak, self._queue.qsize())

        def _write_queued(self):
            while (item := self._queue.get()) is not None:
                try:
                    self._reorder(item)
                except Exception as exc:
                    timing.record_error(f"Video output reordering failed: {exc}")
                finally:
                    self._queue.task_done()
            self._flush_held()

        def _reorder(self, item):
            pts = item[2]
            if pts is None:
                self._flush_held()
                self._write_safely(item)
                return
            if self._max_pts is not None and pts < self._max_pts:
                self.reordered_count += 1
                logger.warning("H.264 encoder output out of order: PTS %d after %d, "
                               "put back in order", pts, self._max_pts)
                if _slice_type(item[0]) == 1:
                    timing.record_error(f"B-frame in H.264 output at PTS {pts}")
            else:
                self._max_pts = pts
            heapq.heappush(self._held, (pts, self._arrivals, item))
            self._arrivals += 1
            if len(self._held) > REORDER_WINDOW:
                self._write_safely(heapq.heappop(self._held)[2])

        def _flush_held(self):
            while self._held:
                self._write_safely(heapq.heappop(self._held)[2])

        def _write_safely(self, item):
            pts = item[2]
            if pts is not None and self._last_written_pts is not None and pts < self._last_written_pts:
                timing.record_error(f"Encoder output PTS {pts} arrived more than "
                                    f"{REORDER_WINDOW} pictures late")
            if pts is not None:
                self._last_written_pts = pts
            try:
                self._write(*item)
            except Exception as exc:
                timing.record_error(f"Video output write failed: {exc}")

        def _write(self, frame, keyframe, timestamp):
            if not self._have_keyframe:
                if not keyframe:
                    return
                self._have_keyframe = True
            self._file.write(frame)
            self._file.flush()
            timing.written(timestamp)

        def _finish_writes(self):
            if self._writer.is_alive():
                self._queue.put(None)
                self._writer.join()

        def stop(self):
            self._finish_writes()
            super().stop()
            self.close()

        def close(self):
            self._finish_writes()
            if not self._file.closed:
                try:
                    self._file.close()
                except OSError as exc:
                    timing.record_error(f"Video output close failed: {exc}")

    return H264FileOutput()


@functools.cache
def software_versions() -> dict[str, str | None]:
    """picamera2/ffmpeg/ffprobe versions (None: not found)."""
    versions: dict[str, str | None] = {}
    try:
        from importlib.metadata import version
        versions["picamera2"] = version("picamera2")
    except Exception:
        versions["picamera2"] = None
    for tool in ("ffmpeg", "ffprobe"):
        try:
            out = subprocess.run([tool, "-version"], capture_output=True,
                                 text=True, timeout=10).stdout
            words = out.split("\n", 1)[0].split()
            versions[tool] = words[2] if len(words) > 2 and words[1] == "version" else None
        except Exception:
            versions[tool] = None
    return versions


def describe_alignment_errors(alignment: dict) -> str:
    errors = alignment.get("errors") or []
    count = max(alignment.get("error_count") or 0, len(errors))
    if not errors:
        return "video timestamps could not be checked"
    more = count - 1
    return errors[0] + (f" (and {more} more error{'s' if more > 1 else ''})" if more else "")


def _add_error(alignment: dict, message: str) -> None:
    alignment["valid"] = False
    alignment.setdefault("errors", []).append(message)
    alignment["error_count"] = alignment.get("error_count", 0) + 1


class VideoCapture:
    """Captures video from CSI camera using picamera2.

    Default configuration:
        - Resolution: 1296x972 (native OV5647 binned mode)
        - Frame rate: 46 fps requested (CFR)
        - Codec: H.264 at ~5 Mbps
    """

    DEFAULT_RESOLUTION = (1296, 972)
    DEFAULT_FPS = 46
    DEFAULT_BITRATE = 5_000_000
    DEFAULT_BUFFER_COUNT = 10

    # Background mux threads, tracked across all VideoCapture instances so a
    # new capture can detect that a previous clip's ffmpeg mux is still
    # running. RpiBackend builds a fresh VideoCapture per capture, so each
    # background thread keeps its own instance's paths alive — no cross-clip
    # race — but stacked ffmpegs compete for CPU on the Pi Zero 2W, so we warn.
    _live_mux_threads: list[threading.Thread] = []
    _finalizing_dirs: set[Path] = set()
    _finalizing_lock = threading.Lock()

    def __init__(
        self,
        sync_manager: SyncManager,
        resolution: tuple[int, int] = DEFAULT_RESOLUTION,
        fps: int = DEFAULT_FPS,
        bitrate: int = DEFAULT_BITRATE,
        preview: bool = False,
        exposure_us: int = 0,
        buffer_count: int = DEFAULT_BUFFER_COUNT,
    ):
        self.sync = sync_manager
        self.resolution = resolution
        self.fps = fps
        self.bitrate = bitrate
        self.preview = preview
        # 0 = use libcamera auto-exposure. Non-zero = fixed exposure in
        # microseconds (auto-gain still applies). Useful to fight motion
        # blur for ArUco-style detection.
        self.exposure_us = exposure_us
        self.buffer_count = buffer_count

        self._picam2 = None
        self._encoder = None
        self._output = None
        self._output_path: Path | None = None
        self._h264_path: Path | None = None
        self._recording = False
        self._timing = FrameTiming(self.sync)
        self._frame_timestamps: list[float] = self._timing.timestamps
        self.timestamp_alignment: dict = {}
        self._mux_thread: threading.Thread | None = None

    def init_camera(self) -> None:
        """Initialize picamera2 with CFR configuration."""
        from picamera2 import Picamera2, Preview
        from picamera2.encoders import H264Encoder

        self._picam2 = Picamera2()
        frame_duration_us = int(1_000_000 / self.fps)
        software_versions()

        # Build controls dict; FrameDurationLimits forces CFR. Add a
        # fixed ExposureTime if exposure_us > 0; libcamera's auto-gain
        # still adjusts for ambient light at the fixed shutter speed.
        controls: dict = {
            "FrameDurationLimits": (frame_duration_us, frame_duration_us),
        }
        if self.exposure_us > 0:
            controls["ExposureTime"] = int(self.exposure_us)
            logger.info("Camera fixed exposure: %d µs", self.exposure_us)

        streams = {"main": {"size": self.resolution, "format": "YUV420"}}
        if self.preview:
            streams.update(lores={"size": (640, 480), "format": "YUV420"}, display="lores")
        video_config = self._picam2.create_video_configuration(
            **streams,
            controls=controls,
            buffer_count=self.buffer_count,
            queue=False,
        )
        self._picam2.configure(video_config)
        logger.info("Camera configured with %d buffers", self.buffer_count)
        if not hasattr(self._picam2, "post_callback"):
            raise RuntimeError("Incompatible picamera2: Picamera2.post_callback is missing")
        self._encoder = H264Encoder(bitrate=self.bitrate)
        if not hasattr(self._encoder, "firsttimestamp"):
            logger.warning("picamera2 encoder has no firsttimestamp: "
                           "PTS offset will be found by matching alone")

        if self.preview:
            try:
                self._picam2.start_preview(Preview.QTGL)
            except Exception:
                try:
                    self._picam2.start_preview(Preview.DRM)
                except Exception:
                    logger.warning("Could not start preview")

        self._picam2.start()

    @classmethod
    def mux_in_progress(cls) -> bool:
        """Whether a stopped clip is still being muxed from .h264 to .mp4 (a few
        seconds after a stop on the Pi Zero 2W). A power-off then would leave
        the episode without its raw_video.mp4."""
        return any(t.is_alive() for t in cls._live_mux_threads)

    @classmethod
    def is_finalizing(cls, episode_dir: Path) -> bool:
        with cls._finalizing_lock:
            return Path(episode_dir).resolve() in cls._finalizing_dirs

    def probe_frame(self, timeout_s: float = 2.0) -> bool:
        """Whether the open camera actually delivers a frame within timeout_s.

        Opening is not proof: a camera whose frontend timed out opens fine and
        then never produces a frame. Non-blocking job + bounded wait, so a
        wedged camera costs timeout_s, not a hang."""
        if self._picam2 is None:
            return False
        try:
            job = self._picam2.capture_metadata(wait=False)
            job.get_result(timeout=timeout_s)
            return True
        except Exception as e:  # noqa: BLE001 — TimeoutError, libcamera errors
            logger.warning("Camera probe: no frame within %.1fs (%s)", timeout_s, e)
            return False

    def close(self) -> None:
        """Release the camera. Safe after a partial init_camera, and twice."""
        picam2, self._picam2, self._encoder = self._picam2, None, None
        if picam2 is not None:
            try:
                picam2.close()
            except Exception as e:  # noqa: BLE001
                logger.debug("Closing picamera2: %s", e)

    def set_exposure_us(self, us: int) -> int:
        """Set fixed exposure at runtime. Returns the value actually applied.

        us > 0: fixed exposure in microseconds; auto-gain still active.
        us == 0: re-enable libcamera auto-exposure (best-effort — exact
                 behaviour depends on libcamera version, may require a
                 daemon restart to fully unstick a previously fixed value).
        """
        if self._picam2 is None:
            raise RuntimeError("Camera not initialized")
        if us > 0:
            self._picam2.set_controls({"ExposureTime": int(us)})
            self.exposure_us = int(us)
            logger.info("Camera exposure → %d µs (fixed)", us)
        else:
            self._picam2.set_controls({"AeEnable": True})
            self.exposure_us = 0
            logger.info("Camera exposure → AUTO")
        return self.exposure_us

    def start_recording(self, output_path: Path) -> None:
        if self._recording:
            raise RuntimeError("Video capture already running")
        if self._picam2 is None:
            raise RuntimeError("Camera not initialized. Call init_camera() first.")
        if not self.sync.is_started:
            raise RuntimeError("SyncManager must be started before video capture")

        # Sweep finished background mux threads; warn if a previous clip's
        # mux is still running (safe — different files — but ffmpeg will
        # compete for CPU with this recording on the Pi Zero 2W).
        VideoCapture._live_mux_threads = [
            t for t in VideoCapture._live_mux_threads if t.is_alive()
        ]
        if VideoCapture._live_mux_threads:
            logger.warning(
                "start_recording: %d previous mux thread(s) still running; "
                "recording will start fine but ffmpeg competes for CPU until "
                "they finish",
                len(VideoCapture._live_mux_threads),
            )

        self._output_path = Path(output_path)
        self._h264_path = self._output_path.with_suffix(".h264")
        self._timing = FrameTiming(self.sync, pts_origin_us=self._encoder_pts_origin)
        self._frame_timestamps = self._timing.timestamps
        self.timestamp_alignment = {}

        output = _h264_file_output(self._h264_path, self._timing)
        self._output = output

        self._recording = True
        gc.disable()  # a GC pause would stall the camera callback and IMU thread
        self._picam2.post_callback = self._on_camera_frame
        try:
            self._picam2.start_encoder(self._encoder, output)
        except Exception:
            self._picam2.post_callback = None
            self._recording = False
            gc.enable()
            output.close()
            raise

    def _encoder_pts_origin(self):
        # PTS = SensorTimestamp/1000 - firsttimestamp (undocumented, checked by FrameTiming)
        return getattr(self._encoder, "firsttimestamp", None)

    def _on_camera_frame(self, request) -> None:
        try:
            sensor_ns = request.get_metadata().get("SensorTimestamp")
        except Exception as exc:
            self._timing.record_error(f"Cannot read camera frame metadata: {exc}")
            return
        self._timing.camera_frame(sensor_ns)

    def stop(self) -> list[float]:
        """Never raises for an invalid take: see timestamp_alignment."""
        if not self._recording:
            return self._frame_timestamps

        self._recording = False
        try:
            self._picam2.stop_encoder()
        finally:
            self._picam2.post_callback = None
            gc.enable()
        self._timing.finish()

        if self.preview:
            try:
                self._picam2.stop_preview()
            except Exception:
                pass
        self._picam2.stop()
        self._picam2.close()
        self._picam2 = None
        self._encoder = None

        self.timestamp_alignment = self._timing.result(self._timing.written_count)
        self.timestamp_alignment["video_frame_count_source"] = "written"
        self.timestamp_alignment["writer_queue_peak"] = getattr(self._output, "queue_peak", None)
        self.timestamp_alignment["reordered_output_count"] = getattr(self._output, "reordered_count", None)
        self.timestamp_alignment["camera_buffer_count"] = self.buffer_count
        self.timestamp_alignment["software_versions"] = dict(software_versions())
        if not self.timestamp_alignment["valid"]:
            logger.error("Video timestamp alignment failed: %s",
                         describe_alignment_errors(self.timestamp_alignment))
        return self._frame_timestamps

    @property
    def valid(self) -> bool:
        return bool(self.timestamp_alignment.get("valid"))

    def finalize(self, metadata_path: Path | None = None) -> threading.Thread | None:
        """Mux to mp4 in the background, after metadata.json is written."""
        if self._h264_path is None or self._output_path is None:
            return None
        episode_dir = self._output_path.parent.resolve()
        with VideoCapture._finalizing_lock:
            VideoCapture._finalizing_dirs.add(episode_dir)
        self._mux_thread = threading.Thread(
            target=self._finalize_background,
            args=(Path(metadata_path) if metadata_path else None,),
            daemon=True,
            name="mux-to-mp4",
        )
        VideoCapture._live_mux_threads.append(self._mux_thread)
        self._mux_thread.start()
        return self._mux_thread

    def _finalize_background(self, metadata_path: Path | None) -> None:
        import time

        t0 = time.monotonic()
        episode_dir = self._output_path.parent.resolve()
        try:
            self._finalize(metadata_path)
        except Exception:
            logger.exception("Video finalize failed; .h264 left on disk for manual recovery")
        finally:
            with VideoCapture._finalizing_lock:
                VideoCapture._finalizing_dirs.discard(episode_dir)
        logger.info("Video finalized in %.0f ms → %s (valid=%s)",
                    (time.monotonic() - t0) * 1000, self._output_path, self.valid)

    def _finalize(self, metadata_path: Path | None) -> None:
        alignment = self.timestamp_alignment
        was_valid = bool(alignment.get("valid"))
        tmp = self._output_path.with_name(self._output_path.stem + ".muxing.mp4")
        try:
            self._mux_to_mp4(tmp)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            _add_error(alignment, f"ffmpeg mux failed: {exc}"[:300])
        else:
            count = self._count_frames_ffprobe(tmp)
            alignment["video_frame_count"] = count
            alignment["video_frame_count_source"] = "ffprobe"
            if count is None:
                _add_error(alignment, "ffprobe could not count the mp4's frames")
            elif count != alignment.get("written_count"):
                _add_error(alignment, f"Frame counts differ: mp4={count}, "
                                      f"written={alignment.get('written_count')}")

        try:
            write_json_atomic(self._output_path.with_suffix(".frames.json"),
                              {"alignment": alignment, "frames": self._timing.frames})
        except OSError as exc:
            _add_error(alignment, f"Cannot save frame provenance: {exc}")

        if was_valid and not alignment["valid"] and metadata_path is not None:
            self._mark_metadata_invalid(metadata_path, alignment)

        if tmp.exists():
            os.replace(tmp, self._output_path)
        if alignment["valid"]:
            self._h264_path.unlink(missing_ok=True)
        else:
            logger.error("Invalid take, .h264 kept: %s", describe_alignment_errors(alignment))

    @staticmethod
    def _mark_metadata_invalid(metadata_path: Path, alignment: dict) -> None:
        import json
        try:
            meta = json.loads(metadata_path.read_text())
        except (OSError, ValueError) as exc:
            logger.error("Cannot mark %s invalid: %s", metadata_path, exc)
            return
        meta["valid"] = False
        meta["video_timestamp_alignment"] = alignment
        try:
            write_json_atomic(metadata_path, meta)
        except OSError as exc:
            logger.error("Cannot mark %s invalid: %s", metadata_path, exc)

    def _mux_to_mp4(self, out_path: Path) -> None:
        if not self._h264_path.exists():
            raise RuntimeError(f"H.264 file not found: {self._h264_path}")

        actual_fps = self.fps
        if len(self._frame_timestamps) >= 2:
            duration_ms = self._frame_timestamps[-1] - self._frame_timestamps[0]
            if duration_ms > 0:
                actual_fps = (len(self._frame_timestamps) - 1) / (duration_ms / 1000.0)

        cmd = [
            "ffmpeg", "-y", "-fflags", "+genpts",
            "-r", str(actual_fps), "-i", str(self._h264_path),
            "-c", "copy", "-video_track_timescale", "90000",
            "-f", "mp4", str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg muxing failed: {result.stderr.strip()[-200:]}")

    @staticmethod
    def _count_frames_ffprobe(path: Path) -> int | None:
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", "v:0",
                    "-count_packets",
                    "-show_entries", "stream=nb_read_packets",
                    "-of", "csv=p=0",
                    str(path),
                ],
                capture_output=True, text=True, timeout=60,
            )
            result.check_returncode()
            val = result.stdout.strip()
            return int(val) if val.isdigit() else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("ffprobe failed on %s: %s", path, exc)
            return None

    @property
    def frame_timestamps(self) -> list[float]:
        return list(self._frame_timestamps)

    @property
    def frame_count(self) -> int:
        return self._timing.written_count

    @property
    def is_open(self) -> bool:
        """True while the picamera2 device is initialized (not yet closed)."""
        return self._picam2 is not None
