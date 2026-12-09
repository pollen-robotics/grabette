from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class CenterServosRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class CenterServosResponse(_message.Message):
    __slots__ = ("success", "error", "changed", "old_offset_steps", "new_offset_steps")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    CHANGED_FIELD_NUMBER: _ClassVar[int]
    OLD_OFFSET_STEPS_FIELD_NUMBER: _ClassVar[int]
    NEW_OFFSET_STEPS_FIELD_NUMBER: _ClassVar[int]
    success: bool
    error: str
    changed: bool
    old_offset_steps: _containers.RepeatedScalarFieldContainer[int]
    new_offset_steps: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, success: _Optional[bool] = ..., error: _Optional[str] = ..., changed: _Optional[bool] = ..., old_offset_steps: _Optional[_Iterable[int]] = ..., new_offset_steps: _Optional[_Iterable[int]] = ...) -> None: ...

class StreamRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class LatestFrameRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GripperFrame(_message.Message):
    __slots__ = ("jpeg_data", "motor_state", "timestamp_ms", "sequence")
    JPEG_DATA_FIELD_NUMBER: _ClassVar[int]
    MOTOR_STATE_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_MS_FIELD_NUMBER: _ClassVar[int]
    SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    jpeg_data: bytes
    motor_state: MotorState
    timestamp_ms: float
    sequence: int
    def __init__(self, jpeg_data: _Optional[bytes] = ..., motor_state: _Optional[_Union[MotorState, _Mapping]] = ..., timestamp_ms: _Optional[float] = ..., sequence: _Optional[int] = ...) -> None: ...

class MotorState(_message.Message):
    __slots__ = ("motor1_position", "motor2_position", "motor1_load", "motor2_load")
    MOTOR1_POSITION_FIELD_NUMBER: _ClassVar[int]
    MOTOR2_POSITION_FIELD_NUMBER: _ClassVar[int]
    MOTOR1_LOAD_FIELD_NUMBER: _ClassVar[int]
    MOTOR2_LOAD_FIELD_NUMBER: _ClassVar[int]
    motor1_position: float
    motor2_position: float
    motor1_load: float
    motor2_load: float
    def __init__(self, motor1_position: _Optional[float] = ..., motor2_position: _Optional[float] = ..., motor1_load: _Optional[float] = ..., motor2_load: _Optional[float] = ...) -> None: ...

class MotorCommand(_message.Message):
    __slots__ = ("motor1_goal", "motor2_goal", "motor1_torque_limit", "motor2_torque_limit")
    MOTOR1_GOAL_FIELD_NUMBER: _ClassVar[int]
    MOTOR2_GOAL_FIELD_NUMBER: _ClassVar[int]
    MOTOR1_TORQUE_LIMIT_FIELD_NUMBER: _ClassVar[int]
    MOTOR2_TORQUE_LIMIT_FIELD_NUMBER: _ClassVar[int]
    motor1_goal: float
    motor2_goal: float
    motor1_torque_limit: float
    motor2_torque_limit: float
    def __init__(self, motor1_goal: _Optional[float] = ..., motor2_goal: _Optional[float] = ..., motor1_torque_limit: _Optional[float] = ..., motor2_torque_limit: _Optional[float] = ...) -> None: ...

class MotorCommandResponse(_message.Message):
    __slots__ = ("success", "error")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    success: bool
    error: str
    def __init__(self, success: _Optional[bool] = ..., error: _Optional[str] = ...) -> None: ...

class TorqueCommand(_message.Message):
    __slots__ = ("enable",)
    ENABLE_FIELD_NUMBER: _ClassVar[int]
    enable: bool
    def __init__(self, enable: _Optional[bool] = ...) -> None: ...

class TorqueResponse(_message.Message):
    __slots__ = ("success", "error")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    success: bool
    error: str
    def __init__(self, success: _Optional[bool] = ..., error: _Optional[str] = ...) -> None: ...

class ReadMotorsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class PingRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class PingResponse(_message.Message):
    __slots__ = ("status", "uptime_seconds")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    UPTIME_SECONDS_FIELD_NUMBER: _ClassVar[int]
    status: str
    uptime_seconds: float
    def __init__(self, status: _Optional[str] = ..., uptime_seconds: _Optional[float] = ...) -> None: ...
