"""FrameGrabber and the two camera RPCs built on it.

The point of the grabber is that a client gets a FRESH frame whatever its own
pace, and never a frozen one. These tests pin both halves with a fake camera,
and run the RPCs through a real in-process gRPC server.
"""

import sys
import threading
import time
import types
from concurrent import futures

import grpc
import pytest

# Same pyserial stub as test_torque_ceiling.py: gripette.service imports
# hardware.motors, which imports `serial`, absent off the Pi.
if "serial" not in sys.modules:
    import importlib.machinery

    _stub = types.ModuleType("serial")
    _stub.__spec__ = importlib.machinery.ModuleSpec("serial", None)
    _stub.Serial = object
    _stub.SerialException = Exception
    sys.modules["serial"] = _stub

from gripette import grabber as grabber_mod  # noqa: E402
from gripette.grabber import FrameGrabber  # noqa: E402
from gripette.hardware.sync import SyncManager  # noqa: E402
from gripette.proto import gripper_pb2, gripper_pb2_grpc  # noqa: E402
from gripette.service import GripperServicer  # noqa: E402

RATE_HZ = 50.0


class FakeCamera:
    """Delivers a frame stamped 10 ms in the past; can be told to fail or hang."""

    def __init__(self):
        self.fail = False
        self.hang = threading.Event()   # set → captures block (wedged stack)

    def capture_frame(self):
        if self.hang.is_set():
            time.sleep(0.5)
            raise RuntimeError("no frame from sensor")
        if self.fail:
            raise RuntimeError("camera failure")
        return b"jpeg", time.monotonic() - 0.010


class FakeMotors:
    def set_torque_limit(self, values):
        pass

    def read_positions(self):
        return 0.1, 0.2

    def get_present_load(self):
        return 0.0, 0.0


@pytest.fixture
def rig(monkeypatch):
    exits = []
    # A real os._exit would kill pytest; record the call instead.
    monkeypatch.setattr(grabber_mod.os, "_exit", exits.append)
    camera, sync = FakeCamera(), SyncManager()
    sync.start()
    g = FrameGrabber(camera, FakeMotors(), sync, rate_hz=RATE_HZ)
    g.start()
    yield g, camera, sync, exits
    g.stop()


def test_latest_is_fresh_and_stamped_at_exposure(rig):
    g, _camera, sync, _exits = rig
    frame = g.wait_newer(-1)
    assert frame is not None and frame.jpeg_data == b"jpeg"
    assert frame.motor_state.motor2_position == pytest.approx(0.2)
    # timestamp_ms is the exposure time (10 ms before capture returned), not
    # the time the frame was built.
    age_ms = sync.get_timestamp_ms() - frame.timestamp_ms
    assert 10 <= age_ms < 10 + 3 * 1000 / RATE_HZ


def test_sequence_advances_and_wait_newer_skips_seen_frames(rig):
    g, *_ = rig
    first = g.wait_newer(-1)
    second = g.wait_newer(first.sequence)
    assert second.sequence > first.sequence
    assert g.latest().sequence >= second.sequence


def test_camera_failure_is_visible_at_once(rig):
    g, camera, _sync, _exits = rig
    assert g.wait_newer(-1) is not None
    camera.fail = True
    time.sleep(3 / RATE_HZ)
    assert g.latest() is None


def test_repeated_failures_exit_for_systemd_restart(rig):
    g, camera, _sync, exits = rig
    camera.fail = True
    deadline = time.monotonic() + 2
    while not exits and time.monotonic() < deadline:
        time.sleep(0.01)
    assert exits[0] == 1


def test_frozen_frame_is_refused_after_max_age(rig, monkeypatch):
    """A wedged capture blocks instead of failing: the last good frame must
    stop being served once it is older than MAX_FRAME_AGE_S."""
    monkeypatch.setattr(grabber_mod, "MAX_FRAME_AGE_S", 0.2)
    g, camera, *_ = rig
    assert g.wait_newer(-1) is not None
    camera.hang.set()
    time.sleep(0.3)
    assert g.latest() is None


# ---------------------------------------------------------------------------
# Through a real gRPC server
# ---------------------------------------------------------------------------

@pytest.fixture
def stub(rig):
    g, *_ = rig
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    gripper_pb2_grpc.add_GripperServiceServicer_to_server(
        GripperServicer(g, FakeMotors(), SyncManager()), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    yield gripper_pb2_grpc.GripperServiceStub(channel), rig
    channel.close()
    server.stop(grace=None)


def test_get_latest_frame_stays_fresh_for_a_slow_client(stub):
    """The bug this fixes: a 5 Hz reader of StreamState fell seconds behind.
    Polling GetLatestFrame at that pace must still get a current frame."""
    s, (g, _camera, sync, _exits) = stub
    g.wait_newer(-1)
    for _ in range(5):
        frame = s.GetLatestFrame(gripper_pb2.LatestFrameRequest(), timeout=1)
        age_ms = sync.get_timestamp_ms() - frame.timestamp_ms
        assert age_ms < 10 + 3 * 1000 / RATE_HZ
        time.sleep(0.2)


def test_get_latest_frame_errors_when_camera_fails(stub):
    s, (g, camera, _sync, _exits) = stub
    g.wait_newer(-1)
    camera.fail = True
    time.sleep(3 / RATE_HZ)
    with pytest.raises(grpc.RpcError) as e:
        s.GetLatestFrame(gripper_pb2.LatestFrameRequest(), timeout=1)
    assert e.value.code() == grpc.StatusCode.INTERNAL


def test_stream_state_yields_each_frame_once_in_order(stub):
    s, _rig = stub
    call = s.StreamState(gripper_pb2.StreamRequest(), timeout=2)
    seqs = [next(call).sequence for _ in range(5)]
    call.cancel()
    assert seqs == sorted(set(seqs))
