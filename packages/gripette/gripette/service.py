"""GripperServicer — implements the gRPC RPCs defined in gripper.proto."""

import logging

import grpc

from .config import settings
from .grabber import MAX_FRAME_AGE_S, FrameGrabber
from .hardware.motors import MotorController
from .hardware.sync import SyncManager
from .proto import gripper_pb2, gripper_pb2_grpc

logger = logging.getLogger(__name__)


class GripperServicer(gripper_pb2_grpc.GripperServiceServicer):
    """Implements the GripperService RPCs. Camera frames come from the
    FrameGrabber's capture thread; no RPC captures for itself."""

    def __init__(
        self,
        grabber: FrameGrabber,
        motors: MotorController,
        sync: SyncManager,
    ):
        self._grabber = grabber
        self._motors = motors
        self._sync = sync
        # Last torque-limit fractions applied, to dedup the per-command write.
        self._last_torque_limit: tuple[float, float] | None = None
        # Apply the ceiling up front so the guarantee holds from boot, not from
        # the first command: between SetTorque(enable) and the first goal the
        # servo would otherwise hold at whatever limit it had stored.
        ceiling = float(settings.torque_ceiling)
        self._motors.set_torque_limit([ceiling, ceiling])
        self._last_torque_limit = (ceiling, ceiling)
        logger.info("Torque ceiling %.2f applied at startup", ceiling)

    def StreamState(self, request, context):
        """Server-streaming: yields every frame the grabber captures.

        A client reading slower than the capture rate accumulates a backlog
        in gRPC's buffers; such clients should poll GetLatestFrame instead.
        """
        logger.info("StreamState: client connected")
        last_sequence = -1
        count = 0
        while context.is_active():
            frame = self._grabber.wait_newer(last_sequence)
            if frame is None:
                # A dead camera must kill the stream LOUDLY — the client must
                # never keep acting on a frozen or absent image.
                context.abort(grpc.StatusCode.INTERNAL,
                              f"camera failure: no fresh frame within {MAX_FRAME_AGE_S:.0f}s")
            yield frame
            last_sequence = frame.sequence
            count += 1
        logger.info("StreamState: client disconnected after %d frames", count)

    def GetLatestFrame(self, request, context):
        """Unary: the newest captured frame, returned at once."""
        frame = self._grabber.latest()
        if frame is None:
            context.abort(grpc.StatusCode.INTERNAL,
                          f"camera failure: no fresh frame within {MAX_FRAME_AGE_S:.0f}s")
        return frame

    def SendMotorCommand(self, request, context):
        """Unary: send goal positions to motors (and optional torque limit)."""
        try:
            self._apply_torque_limit(request)
            self._motors.write_goal_positions(request.motor1_goal, request.motor2_goal)
            return gripper_pb2.MotorCommandResponse(success=True)
        except Exception as e:
            logger.exception("Motor command failed")
            return gripper_pb2.MotorCommandResponse(success=False, error=str(e))

    def _apply_torque_limit(self, request):
        """Apply the per-command torque limit, capped by settings.torque_ceiling.

        A value of 0 means "unset" (proto default). Unset now resolves to the
        CEILING rather than being left alone: the position limits are the real
        collision angles, so a full close is meant to drive into the stop and be
        halted by torque. Leaving an unset limit untouched meant full torque on a
        fresh boot, which would grind into that collision — the protection
        depended on every client remembering to pass a limit.

        Requests above the ceiling are clamped, not rejected: a caller asking for
        more effort than allowed should still get a working grasp.

        Deduped so a constant per-command value isn't re-deposited at stream rate.
        """
        ceiling = float(settings.torque_ceiling)
        req = (request.motor1_torque_limit, request.motor2_torque_limit)
        tl = tuple(ceiling if v <= 0.0 else min(v, ceiling) for v in req)
        if tl != self._last_torque_limit:
            self._motors.set_torque_limit([tl[0], tl[1]])
            self._last_torque_limit = tl

    def ReadMotors(self, request, context):
        """Unary: read motor positions + load (lightweight, no camera)."""
        pos1, pos2 = self._motors.read_positions()
        load1, load2 = self._motors.get_present_load()
        return gripper_pb2.MotorState(
            motor1_position=pos1,
            motor2_position=pos2,
            motor1_load=load1,
            motor2_load=load2,
        )

    def SetTorque(self, request, context):
        """Unary: enable/disable motor torque."""
        try:
            self._motors.set_torque(request.enable)
            return gripper_pb2.TorqueResponse(success=True)
        except Exception as e:
            logger.exception("Torque command failed")
            return gripper_pb2.TorqueResponse(success=False, error=str(e))

    def CenterServos(self, request, context):
        """Unary: re-centre the servos' own zero on the current (open) pose."""
        try:
            r = self._motors.center_servo_offsets()
        except Exception as e:
            logger.exception("Servo re-centring failed")
            return gripper_pb2.CenterServosResponse(success=False, error=str(e))
        return gripper_pb2.CenterServosResponse(
            success=True,
            changed=r["changed"],
            old_offset_steps=r["old_offsets"],
            new_offset_steps=r["new_offsets"],
        )

    def Ping(self, request, context):
        """Unary: health check."""
        uptime = self._sync.get_timestamp_ms() / 1000.0
        return gripper_pb2.PingResponse(status="ok", uptime_seconds=uptime)
