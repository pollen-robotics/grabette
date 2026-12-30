"""Saved pictures, rather than camera callbacks, own their capture times."""
import gc
import json
import random
import sys
import threading
import time
import types

import pytest

from casquette.hardware import camera as camera_module
from casquette.hardware.camera import REORDER_WINDOW, VideoCapture


class FakeSync:
    is_started = True

    def boottime_ns_to_ms(self, sensor_ns):
        return (sensor_ns - 1_000_000_000) / 1_000_000

    def get_timestamp_ms(self):
        raise AssertionError("Do not replace missing capture times with delivery time")


class FakeOutput:
    def __init__(self, pts=None):
        self.recording = False

    def start(self):
        self.recording = True

    def stop(self):
        self.recording = False


class FaultyFile:
    def __init__(self, file):
        self._file = file
        self.writes = 0
        self.gate = None
        self.fail_write = False
        self.fail_flush = False
        self.fail_close = False

    @property
    def closed(self):
        return self._file.closed

    def write(self, frame):
        if self.gate is not None:
            self.gate.wait()
        if self.fail_write:
            self.fail_write = False
            raise OSError("injected write failure")
        self._file.write(frame)
        self.writes += 1

    def flush(self):
        if self.fail_flush:
            self.fail_flush = False
            raise OSError("injected flush failure")
        self._file.flush()

    def close(self):
        self._file.close()
        if self.fail_close:
            raise OSError("injected close failure")


class FakeEncoder:
    def __init__(self, bitrate):
        pass


class FakeCamera:
    post_callback = None

    def create_video_configuration(self, **kwargs):
        return kwargs

    def configure(self, configuration):
        self.configuration = configuration

    def start(self):
        pass

    def start_encoder(self, encoder, output):
        self.output = output
        output.start()

    def stop_encoder(self):
        if hasattr(self, "drain"):
            self.drain()
        self.output.stop()

    def stop(self):
        pass

    def close(self):
        self.closed = True


def _fake_picamera2(monkeypatch, camera_cls=FakeCamera):
    modules = {
        "picamera2": types.SimpleNamespace(Picamera2=camera_cls, Preview=object()),
        "picamera2.encoders": types.SimpleNamespace(H264Encoder=FakeEncoder),
        "picamera2.outputs": types.SimpleNamespace(Output=FakeOutput),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def capture(monkeypatch, tmp_path):
    _fake_picamera2(monkeypatch)
    monkeypatch.setattr(VideoCapture, "_live_mux_threads", [])
    monkeypatch.setattr(VideoCapture, "_finalizing_dirs", set())
    enabled = gc.isenabled()
    camera = VideoCapture(FakeSync(), exposure_us=8000)
    camera.init_camera()
    hardware = camera._picam2
    path = tmp_path / "raw_video.mp4"
    camera.start_recording(path)
    hardware.output._file = FaultyFile(hardware.output._file)
    try:
        yield camera, hardware, path
    finally:
        gc.enable() if enabled else gc.disable()


@pytest.fixture
def fake_mux(monkeypatch):
    state = {"frames": "count", "fail": False}

    def mux(self, out_path):
        if state["fail"]:
            raise RuntimeError("injected mux failure")
        out_path.write_bytes(self._h264_path.read_bytes())

    def count(path):
        if state["frames"] == "count":
            return path.read_bytes().count(b"picture")
        return state["frames"]

    monkeypatch.setattr(VideoCapture, "_mux_to_mp4", mux)
    monkeypatch.setattr(VideoCapture, "_count_frames_ffprobe", staticmethod(count))
    return state


def camera_frame(hardware, sensor_ns):
    hardware.post_callback(types.SimpleNamespace(
        get_metadata=lambda: {"SensorTimestamp": sensor_ns}))


def sensor_times(count):
    rng = random.Random(count)
    return [1_010_000_123 + i * 20_000_000 + round(rng.gauss(0, 5_000)) for i in range(count)]


def pts_of(sensor_ns, first_ns=1_010_000_123):
    return sensor_ns // 1000 - first_ns // 1000


def ms(sensor_ns):
    return (sensor_ns - 1_000_000_000) / 1_000_000


def frame(camera, hardware, pts, sensor_ns, *, keyframe=True):
    camera_frame(hardware, sensor_ns)
    hardware.output.outputframe(b"picture", keyframe=keyframe, timestamp=pts)
    hardware.output._queue.join()



def test_camera_configuration_on_the_pi_zero(capture):
    camera, hardware, _ = capture
    config = hardware.configuration
    assert config["main"]["format"] == "YUV420"
    assert config["buffer_count"] == VideoCapture.DEFAULT_BUFFER_COUNT
    assert config["queue"] is False
    assert config["controls"]["ExposureTime"] == 8000
    frame(camera, hardware, 0, 1_010_000_123)
    camera.stop()
    assert camera.timestamp_alignment["camera_buffer_count"] == VideoCapture.DEFAULT_BUFFER_COUNT


def test_buffer_count_is_a_setting(monkeypatch):
    _fake_picamera2(monkeypatch)
    camera = VideoCapture(FakeSync(), buffer_count=6)
    camera.init_camera()
    assert camera._picam2.configuration["buffer_count"] == 6



def test_written_frames_retain_sensor_times(capture, fake_mux):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    frame(camera, hardware, 25_000, 1_035_000_456, keyframe=False)
    assert camera.stop() == [10.000123, 35.000456]
    assert camera.valid
    assert camera.frame_count == 2
    assert path.with_suffix(".h264").exists() and not path.exists()
    camera.finalize().join()
    assert path.exists() and not path.with_suffix(".h264").exists()
    provenance = json.loads(path.with_suffix(".frames.json").read_text())
    assert [f["sensor_timestamp_ns"] for f in provenance["frames"]] == [
        1_010_000_123, 1_035_000_456]
    assert provenance["alignment"]["video_frame_count"] == 2
    assert provenance["alignment"]["video_frame_count_source"] == "ffprobe"


def test_frames_before_the_encoder_get_no_timestamp(capture):
    camera, hardware, _ = capture
    times = sensor_times(8)
    for ns in times[:3]:
        camera_frame(hardware, ns)
    for ns in times[3:]:
        frame(camera, hardware, pts_of(ns, times[3]), ns)
    hardware.output.close()
    assert camera.stop() == [ms(ns) for ns in times[3:]]
    assert camera.valid
    assert camera.timestamp_alignment["camera_frame_count"] == 8
    assert camera.timestamp_alignment["unwritten_camera_frame_count"] == 0


def test_initial_nonkeyframe_does_not_shift_the_next_timestamp(capture):
    camera, hardware, _ = capture
    times = sensor_times(6)
    for i, ns in enumerate(times):
        frame(camera, hardware, pts_of(ns), ns, keyframe=i == 1)
    assert camera.stop() == [ms(ns) for ns in times[1:]]
    assert camera.timestamp_alignment["unwritten_camera_frame_count"] == 0
    assert camera.timestamp_alignment["camera_frame_count"] == 6


def test_post_callback_is_installed_only_while_recording(capture):
    camera, hardware, _ = capture
    assert hardware.post_callback == camera._on_camera_frame
    frame(camera, hardware, 0, 1_010_000_123)
    camera.stop()
    assert hardware.post_callback is None


def test_gc_is_off_only_while_recording(capture):
    camera, hardware, _ = capture
    assert not gc.isenabled()
    frame(camera, hardware, 0, 1_010_000_123)
    camera.stop()
    assert gc.isenabled()


def test_picamera2_without_post_callback_is_refused_at_init(monkeypatch):
    class OldCamera(FakeCamera):
        def __getattribute__(self, name):
            if name == "post_callback":
                raise AttributeError(name)
            return super().__getattribute__(name)

    _fake_picamera2(monkeypatch, OldCamera)
    with pytest.raises(RuntimeError, match="Incompatible picamera2"):
        VideoCapture(FakeSync()).init_camera()


def test_encoder_drain_records_a_frame_after_recording_flag_is_cleared(capture):
    camera, hardware, _ = capture
    frame(camera, hardware, 0, 1_010_000_123)
    camera_frame(hardware, 1_035_000_456)

    def drain():
        assert not camera._recording
        hardware.output.outputframe(b"last picture", keyframe=False, timestamp=25_000)

    hardware.drain = drain
    assert camera.stop() == [10.000123, 35.000456]


def test_a_stalled_write_neither_blocks_the_encoder_nor_loses_pictures(capture):
    camera, hardware, _ = capture
    hardware.output._file.gate = threading.Event()
    start = time.monotonic()
    times = sensor_times(20)
    for i, ns in enumerate(times):
        camera_frame(hardware, ns)
        hardware.output.outputframe(b"picture", keyframe=i == 0, timestamp=pts_of(ns))
    assert time.monotonic() - start < 0.5
    assert hardware.output._file.writes == 0
    threading.Timer(0.2, hardware.output._file.gate.set).start()
    assert camera.stop() == [ms(ns) for ns in times]
    assert camera.valid
    assert camera.timestamp_alignment["writer_queue_peak"] >= 19


@pytest.mark.parametrize("failure", ["write", "flush"])
def test_write_failure_invalidates_the_take(capture, fake_mux, failure):
    camera, hardware, path = capture
    times = sensor_times(13)
    for i, ns in enumerate(times[:12]):
        frame(camera, hardware, pts_of(ns), ns, keyframe=i == 0)
    setattr(hardware.output._file, f"fail_{failure}", True)
    frame(camera, hardware, pts_of(times[12]), times[12], keyframe=False)
    failed = 12 - REORDER_WINDOW
    assert camera.stop() == [ms(ns) for i, ns in enumerate(times) if i != failed]
    assert not camera.is_open
    assert any("write failed" in e for e in camera.timestamp_alignment["errors"])
    assert not camera.valid
    camera.finalize().join()
    assert path.with_suffix(".h264").exists()


def test_close_failure_invalidates_the_recording(capture):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    hardware.output._file.fail_close = True
    camera.stop()
    assert not camera.valid
    assert "close failed" in camera_module.describe_alignment_errors(camera.timestamp_alignment)


def test_the_h264_file_holds_exactly_the_written_pictures(capture):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123, keyframe=False)
    frame(camera, hardware, 25_000, 1_035_000_456)
    frame(camera, hardware, 50_000, 1_060_000_789, keyframe=False)
    hardware.output.close()
    assert path.with_suffix(".h264").read_bytes() == b"picture" * 2


@pytest.mark.parametrize("call", ["old_three_args", "new_five_args"])
def test_output_accepts_both_picamera2_outputframe_signatures(capture, call):
    camera, hardware, _ = capture
    camera_frame(hardware, 1_010_000_123)
    if call == "old_three_args":
        hardware.output.outputframe(b"picture", True, 0)
    else:
        hardware.output.outputframe(b"picture", True, 0, None, False)
    hardware.output.outputframe(None, True, 0, object(), True)
    assert camera.stop() == [10.000123]


def test_failed_encoder_start_restores_gc_and_closes_output(capture):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    camera.stop()
    camera.init_camera()
    hardware = camera._picam2

    def fail(encoder, output):
        hardware.failed_output = output
        raise RuntimeError("encoder start failed")

    hardware.start_encoder = fail
    with pytest.raises(RuntimeError, match="encoder start"):
        camera.start_recording(path)
    assert not camera._recording
    assert hardware.post_callback is None
    assert hardware.failed_output._file.closed
    assert gc.isenabled()



def output_in_order(camera, hardware, times, order, payload=lambda i: b"picture",
                    slice_payload=None):
    for ns in times:
        camera_frame(hardware, ns)
    for i in order:
        data = slice_payload(i) if slice_payload else payload(i)
        hardware.output.outputframe(data, keyframe=i == 0, timestamp=pts_of(times[i]))


def test_swapped_encoder_output_is_put_back_in_order(capture):
    camera, hardware, path = capture
    times = sensor_times(20)
    order = list(range(20))
    order[6], order[7] = order[7], order[6]
    output_in_order(camera, hardware, times, order, payload=lambda i: b"<%d>" % i)
    hardware.output.close()
    assert path.with_suffix(".h264").read_bytes() == b"".join(b"<%d>" % i for i in range(20))
    assert camera.stop() == [ms(ns) for ns in times]
    assert camera.valid, camera.timestamp_alignment["errors"]
    assert camera.timestamp_alignment["reordered_output_count"] == 1


def test_picture_later_than_the_window_is_invalid(capture):
    camera, hardware, _ = capture
    times = sensor_times(20)
    late = REORDER_WINDOW + 1
    order = [i for i in range(20) if i != 5]
    order.insert(order.index(5 + late) + 1, 5)
    output_in_order(camera, hardware, times, order)
    camera.stop()
    assert not camera.valid
    assert any("pictures late" in e for e in camera.timestamp_alignment["errors"])


def test_b_frames_are_invalid_rather_than_sorted(capture):
    camera, hardware, _ = capture
    times = sensor_times(20)
    order = list(range(20))
    order[6], order[7] = order[7], order[6]
    b_slice = b"\x00\x00\x00\x01\x01\xa0"
    p_slice = b"\x00\x00\x00\x01\x01\xc0"
    output_in_order(camera, hardware, times, order,
                    slice_payload=lambda i: b_slice if i == 6 else p_slice)
    camera.stop()
    assert not camera.valid
    assert any("B-frame" in e for e in camera.timestamp_alignment["errors"])


@pytest.mark.parametrize("failure", ["missing_sensor_time", "metadata_error"])
def test_camera_frame_timestamp_failure_invalidates_the_take(capture, failure):
    camera, hardware, _ = capture
    frame(camera, hardware, 0, 1_010_000_123)

    def metadata():
        if failure == "metadata_error":
            raise RuntimeError("injected metadata failure")
        return {}

    hardware.post_callback(types.SimpleNamespace(get_metadata=metadata))
    camera.stop()
    assert not camera.valid
    assert camera.timestamp_alignment["timestamp_count"] == 1



def _metadata(path, **extra):
    meta_path = path.parent / "metadata.json"
    meta_path.write_text(json.dumps({"frame_count": 2, **extra}))
    return meta_path


def test_mp4_with_a_different_frame_count_marks_the_take_invalid(capture, fake_mux):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    frame(camera, hardware, 25_000, 1_035_000_456, keyframe=False)
    camera.stop()
    meta_path = _metadata(path, video_timestamp_alignment=camera.timestamp_alignment)
    fake_mux["frames"] = 1
    camera.finalize(meta_path).join()
    meta = json.loads(meta_path.read_text())
    assert meta["valid"] is False
    assert meta["video_timestamp_alignment"]["valid"] is False
    assert "mp4=1, written=2" in meta["video_timestamp_alignment"]["errors"][-1]
    assert path.exists() and path.with_suffix(".h264").exists()


def test_ffprobe_failure_reads_as_a_failure_not_as_zero_frames(capture, fake_mux):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    camera.stop()
    meta_path = _metadata(path)
    fake_mux["frames"] = None
    camera.finalize(meta_path).join()
    errors = json.loads(meta_path.read_text())["video_timestamp_alignment"]["errors"]
    assert errors[-1] == "ffprobe could not count the mp4's frames"


def test_failed_mux_keeps_the_h264_and_marks_the_take_invalid(capture, fake_mux):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    camera.stop()
    meta_path = _metadata(path)
    fake_mux["fail"] = True
    camera.finalize(meta_path).join()
    assert json.loads(meta_path.read_text())["valid"] is False
    assert not path.exists()
    assert not path.with_name("raw_video.muxing.mp4").exists()
    assert path.with_suffix(".h264").exists()


def test_the_mp4_appears_only_once_everything_is_settled(capture, monkeypatch, fake_mux):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    camera.stop()
    meta_path = _metadata(path)
    seen = {}
    real = camera_module.write_json_atomic

    def spy(p, payload):
        seen.setdefault(p.name, path.exists())
        real(p, payload)

    monkeypatch.setattr(camera_module, "write_json_atomic", spy)
    fake_mux["frames"] = 5
    camera.finalize(meta_path).join()
    assert seen == {"raw_video.frames.json": False, "metadata.json": False}
    assert path.exists()


def test_an_episode_is_finalizing_until_its_mp4_is_ready(capture, monkeypatch, fake_mux):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    camera.stop()
    gate = threading.Event()
    real_mux = VideoCapture._mux_to_mp4

    def slow_mux(self, out_path):
        gate.wait()
        real_mux(self, out_path)

    monkeypatch.setattr(VideoCapture, "_mux_to_mp4", slow_mux)
    thread = camera.finalize()
    assert VideoCapture.is_finalizing(path.parent)
    assert VideoCapture.mux_in_progress()
    gate.set()
    thread.join()
    assert not VideoCapture.is_finalizing(path.parent)
    assert not VideoCapture.mux_in_progress()


def test_a_take_invalid_at_stop_leaves_its_metadata_alone(capture, fake_mux):
    camera, hardware, path = capture
    frame(camera, hardware, 0, 1_010_000_123)
    hardware.output._file.fail_close = True
    camera.stop()
    meta_path = _metadata(path, valid=False, video_timestamp_alignment={"valid": False})
    before = meta_path.read_text()
    camera.finalize(meta_path).join()
    assert meta_path.read_text() == before
    assert path.with_suffix(".h264").exists()


def test_software_versions_are_saved_with_the_alignment(monkeypatch, capture):
    camera, hardware, path = capture
    import importlib.metadata

    def run(cmd, **kwargs):
        if cmd[0] == "ffprobe":
            raise FileNotFoundError(cmd[0])
        return types.SimpleNamespace(
            stdout="ffmpeg version 7.1.5-0+deb13u1+rpt2 Copyright (c) 2000-2025\nbuilt with gcc\n")

    monkeypatch.setattr(camera_module.subprocess, "run", run)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.3.36")
    camera_module.software_versions.cache_clear()
    try:
        frame(camera, hardware, 0, 1_010_000_123)
        camera.stop()
        expected = {"picamera2": "0.3.36", "ffmpeg": "7.1.5-0+deb13u1+rpt2", "ffprobe": None}
        assert camera.timestamp_alignment["software_versions"] == expected
    finally:
        camera_module.software_versions.cache_clear()
