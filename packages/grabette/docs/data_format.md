# Grabette — Data format

What a Grabette recording contains and how the streams are aligned. See the
[README](../README.md) for install and usage.

## Organization

Two-level hierarchy: **sessions** (named groups) containing **episodes** (individual captures).

```
~/grabette-data/
├── sessions.json                       # Session registry
└── episodes/
    └── 20260310_143052/                # One episode
        ├── raw_video.mp4               # Primary RPi cam, H.264 (1296x972 @ 46fps)
        ├── frame_timestamps.json       # Per-frame timestamps for raw_video
        ├── raw_video.frames.json       # Primary-video frame provenance and alignment checks
        ├── dcam_imu.json               # depth-cam IMU: accel + gyro + rotation (200Hz, OAK-D only)
        ├── angle_data.json             # AS5600L joint angles (~85–100Hz)
        ├── rpi_camera_intrinsics.json  # Fisheye KB8 calibration for the primary cam
        ├── frames.json                 # URDF-derived frame transforms, incl. T_camera_in_dcam_left
        ├── dcam_left.mp4               # depth-cam left, rectified mono H.264 (default 640×400)
        ├── dcam_right.mp4              # depth-cam right, rectified (OAK-D only; never consumed)
        ├── dcam_depth.mkv              # depth, lossless FFV1 16-bit uint16 mm (PNG dir dcam_depth/ kept only if packing fails)
        ├── dcam_mask.png               # Body mask applied to the depth stream
        ├── dcam_*_timestamps.json      # Per-stream timestamps (left / right / depth)
        ├── dcam_calib.json             # camera calibration dump (OAK-D EEPROM / Orbbec params)
        ├── dcam_calib_offline.json     # Flat fx/fy/cx/cy/baseline (+imu_to_cam if the camera has an IMU)
        ├── dcam_clock_pairs.json       # device ↔ SyncManager clock alignment
        └── metadata.json               # Duration, counts, hand, angle_convention, device_id, urdf, depth_camera
```

The `dcam_*` files are present when the depth camera was enabled for the capture
(it's toggled on demand, default off to save battery); SLAM needs them, so a
recording intended for the pipeline is made with the camera on.

**`dcam_` means "depth camera"**, not any particular model — the same layout is
produced whether the rig carries an OAK-D SR or an Orbbec Gemini 305
(`GRABETTE_DEPTH_CAMERA`). Two things differ by camera rather than by format:
the Gemini has no IMU, so it writes no `dcam_imu.json` and no `imu_to_cam` in
the calibration, and it writes no `dcam_right.mp4` (the OAK-D does, but nothing
downstream consumes it).

> **Legacy names.** Episodes recorded before this rename use `oakd_*` and
> `oak_mask.png`, and are *not* being rewritten — plenty are already on the Hub.
> Every reader resolves through `episode_files.resolve()`, which prefers the
> canonical name and falls back to the legacy one, so both layouts process
> identically. Never hardcode either name in new code.

## Calibration & geometry

Added by the rpi backend at capture stop:

- **Camera intrinsics** — `rpi_camera_intrinsics.json`, copied from `config/rpi_camera_intrinsics.json` (KannalaBrandt8 fisheye model, ~0.32px reproj). Ships as a single canonical file for all devices; per-device calibration is a separate open task.
- **Camera ↔ depth-camera geometry** — `frames.json`, computed from `urdf/grabette_{hand}/robot.urdf` at capture stop. Contains (`"format": 2`) each frame's 4×4 transform in the root link `parent_link` (`r_grip` / `l_grip`), keyed by the side-prefixed model name (`r_camera`, `r_dcam_left`, `r_dcam_right`, `r_gripper_center`, `r_thumb_tip` on a right hand, `l_` on a left one), plus the pre-composed `T_camera_in_dcam_left` (so SLAM poses produced in the depth camera's left-eye frame, the eye recording `dcam_left.mp4`, can be re-expressed in the primary camera frame without URDF parsing on the consumer side). Names come from `grabette/names.py`. The dcam frames sit at the measured optical depth (moved 4.790 mm back along the optical axis by hand, 2026-12-10 rig calibration; see the README Orbbec section). Format 2 was never written by a model without a depth move, so a format-2 `<s>_dcam_*` / `T_camera_in_dcam_left` always means a depth-corrected eye, but episodes recorded between 2026-12-07 and this correction carry the earlier 13.240 mm move (dcam eye y = -0.0371121 m in the grip link instead of -0.0286621 m; the file has no model version): use the transforms recorded in the episode, never re-derive them from the current URDF. Episodes recorded before the side prefixes have format 1 (no `format` key; `frames_in_grip_r` with unprefixed `camera`, `oak_l`, `oak_r`, ... and `T_camera_in_oak_l`, `parent_link` `grip_r` even on a left hand); `grabette.hardware.frames.read_frames_payload(payload, hand=None)` reads both formats into format 2: camera / gripper_center / thumb_tip keep their values under the new names; the OAK-era `oak_l` / `oak_r` / `T_camera_in_oak_l` are the OAK-D CAD eyes even in Orbbec episodes, so they are kept verbatim under `legacy_oak` and the dcam keys are `null`. The side comes from `urdf_source`, else from `hand` (metadata.json), else it raises; an unknown `format` raises.
- **URDF traceability** — `metadata.json.urdf` records which URDF was used (`grabette_left` / `grabette_right`).
- **Which camera recorded it** — `metadata.json.depth_camera`, e.g.
  `{"model": "gemini305", "name": "Orbbec Gemini 305", "serial": "CV275610003C",
  "firmware": "1.0.70", "link": "USB3.2", "imu": null}`. `model` is the
  `GRABETTE_DEPTH_CAMERA` value; the rest is read from the device and is
  best-effort. This exists because the `dcam_*` filenames are deliberately
  vendor-neutral — without it a mixed dataset gives no hint which trajectories
  came from which hardware, and the two cameras differ in IMU availability and
  frame-drop rate. Absent on episodes recorded before it was added; readers get
  `{}` from `episode_files.camera_info()` rather than a guess.
- **Angle sensor offsets** — captured by `scripts/calibrate_angles.py`, stored in `~/.grabette/angle_calibration.json`.

## IMU format

`dcam_imu.json` — the OAK-D SR onboard IMU stream, written as `{"samples": [...]}` with interleaved accelerometer, gyroscope, and rotation-vector packets (accel in m/s², gyro in rad/s), timestamped on the shared capture clock. `convert_episode_to_oak.py` (in [grabette-postprocess](https://github.com/pollen-robotics/grabette-slam/tree/develop/grabette-postprocess)) expands it into `imu_acc.csv` / `imu_gyro.csv` / `imu_rotation.csv` for SLAM.

> The legacy GoPro-style `imu_data.json` (`ACCL`/`GYRO` streams) is the older casquette/V1 format and is **not** produced by the OAK-D recording — the mock backend still emits it for development.

## Capture synchronization

All sensor streams share a common `SyncManager` clock based on `time.monotonic()`:

- **Camera**: SensorTimestamp from picamera2 (same SoC hardware clock — no drift)
- **IMU**: depthai timestamps from the OAK-D pipeline, mapped onto the SyncManager clock at sample arrival
- **Contention prevention**: `_capturing` flag blocks daemon I2C reads during recording
- **Stop order**: IMU/depth first, then camera (camera stop includes ffmpeg muxing)
- **IMU brackets video**: IMU starts before first frame, stops before last — required by the downstream SLAM/VIO pipeline

### Primary-camera frame timestamps

`frame_timestamps.json` remains a list of capture times in milliseconds on the
shared episode clock. Each entry corresponds to a picture written to
`raw_video.mp4`, in presentation order. It is not a list of preview callbacks:
a callback may precede encoder startup, or the encoder may still drain pictures
after capture stops.

The recorder only uses public picamera2 API. `Picamera2.post_callback` records
the `SensorTimestamp` of every camera frame; the output receives each written
picture's PTS. The constant offset between PTS and sensor time is not assumed
(how picamera2 derives the PTS varies between versions). The encoder's own
PTS origin (picamera2's `firsttimestamp`) is used when all of the first 10
written pictures then fall on camera frames, to within 2 µs. Otherwise the
offset is found by matching those pictures against the camera frames, and must
be unique. Each written picture then gets the sensor time at
PTS + offset, published only after the picture is written. Output delivery
time is never substituted for a missing capture time, and missing pictures are
not filled or resampled. A PTS that does not follow the sensor clock, or an
ambiguous offset, makes alignment invalid rather than guessed.

`raw_video.frames.json` stores `frames` with `frame_index`,
`sensor_timestamp_ns`, `encoder_pts_us`, and `timestamp_ms`, plus an `alignment`
summary also available as `metadata.json.video_timestamp_alignment`
(`source`: `encoded_output_pts_matched_sensor_timestamp_v2`).
The summary compares the video picture count, written-output count, and mapped
timestamp count. It also records `camera_frame_count` (frames the camera
delivered during the recording), `pts_offset_us` (the offset found),
`pts_offset_source` (`encoder_first_timestamp` or `matched`),
`pts_offset_candidates` (how many offsets matching alone would accept: above 1,
it could not have decided without the encoder origin), and
`unwritten_camera_frame_count`: camera frames between the first and last
written picture that the encoder never emitted. Frames before the first or
after the last written picture are not counted. None of these add timestamps
to the saved list.
`writer_queue_peak` is the most encoded pictures that waited at once to be
written to disk. Writes go through a queue of 300 pictures (~6 s) so that an
SD-card stall doesn't hold up the camera; a peak at 300 means the queue filled
and the camera may have dropped frames again.
`reordered_output_count` is the number of pictures the hardware encoder handed
back after a later one (seen: 2 in 6934 pictures). The writer holds the 3 most
recent pictures and writes them in PTS order, which is the encoded stream's
order (the encoder makes no B-frames), so these are put back in place and the
video stays decodable and in sync. A picture more than 3 places late, or a
B-frame, makes alignment invalid.
`software_versions` records the `picamera2`, `ffmpeg` and `ffprobe` versions the
take was recorded with (`null` when one could not be read), so that invalid
takes can be traced to an update of one of them.

`errors` keeps the text of the first 10 errors; `error_count` counts them all.

An unknown output PTS, non-increasing mapped times, failed output writes, a
`raw_video.frames.json` that cannot be written, or a count/order mismatch makes
alignment invalid. The take is still a normal stop: every stream is stopped,
the episode is filed in its task, and the deferred finalizer writes its files
with `valid: false` and plays the error cue once. The stop returns a status
with `valid: false` instead of an error, whether it came from the REST API, the
button, the fleet or a scheduled stop. The raw `.h264` is kept for diagnosis
(on a valid take it is deleted once `raw_video.frames.json` is written). The
dashboard shows the episode with the `video_sync` issue, and the upload
screens it out (reported as missing `valid video timestamps`).
This checks frame-to-timestamp correspondence; it does not prevent capture
gaps or turn the MP4 into a variable-frame-rate recording.

## Data pipeline

```
RPi (camera + OAK-D + AS5600L)
  → Grabette service (capture, manage sessions)
  → HuggingFace dataset repo (upload episodes)
  → Cloud SLAM/VIO processing
  → Training dataset + 6DoF trajectories
```

Downstream processing (SLAM → LeRobot dataset) lives in
[grabette-postprocess](https://github.com/pollen-robotics/grabette-slam/tree/develop/grabette-postprocess).
