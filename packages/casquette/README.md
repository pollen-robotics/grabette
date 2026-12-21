# Casquette 🚧 (Work in Progress)

> **Casquette is an experimental subproject, still under active development —
> not ready to build or deploy.** The hardware and software are still changing,
> so we don't recommend building one yet. For data collection today, use
> [grabette](../grabette).

POV (point-of-view) head-mounted capture: the egocentric counterpart to the
handheld [grabette](../grabette) — the same capture idea, worn on the head to
record a first-person view during manipulation tasks.

HTTP service running on a Raspberry Pi Zero 2W: records the camera video and the
IMU, synchronized with the grabettes through each device's clock, and is driven
from its dashboard or the Fleet Space.

## Hardware

- Raspberry Pi Zero 2W
- RPi camera module (1296x972 @ 46fps, fisheye lens, fixed 8 ms exposure)
- BMI088 IMU on I2C bus 1, GPIO 2/3 (200Hz, accel + gyro)
- *Optional:* a PiSugar 3 battery, whose charge is reported to the Fleet Space

**Build the hardware:**

- 📋 **Bill of Materials (BOM)** — *WIP*.
- 🧩 **CAD** — *WIP*.
- 🔩 **Assembly** — *WIP*.

## Install

### Development machine (mock mode, no hardware needed)

> Part of the uv **workspace**: a bare `uv sync` from the repo root builds the
> *entire monorepo* environment. Always pass `--package` (root README → Development).

```bash
uv sync --package casquette
uv run --package casquette python main.py   # → http://localhost:8000
```

### Raspberry Pi Zero 2W

There is **no prebuilt image** for the casquette yet: install it manually on a
stock Raspberry Pi OS, as below.

#### Prerequisites
A Pi Zero 2W running 64-bit Raspberry Pi OS (Bookworm or Trixie), with
[uv](https://docs.astral.sh/uv/) installed and this monorepo cloned (any path):

<details>
<summary> Flash the SD card</summary>

1. Download the latest Raspberry Pi Imager from <a href="https://www.raspberrypi.com/software/">here</a>.
2. Plug in your SD card and select Raspberry Pi OS Lite (64-bit) for Raspberry Pi Zero 2W.
3. Select the storage device then:
    - Set hostname (e.g., `casquette-1`).
    - Set username and password.
    - Set the WiFi SSID and password.
    - Enable SSH.
4. Click "Write" to flash the SD card.
5. Once the flashing is complete, eject the SD card and insert it into your Raspberry Pi Zero 2W
</details>

Install uv and clone the repo (the Pi services don't need the LFS meshes):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
GIT_LFS_SKIP_SMUDGE=1 git clone git@github.com:pollen-robotics/grabette.git
```

#### Install the casquette service

```bash
cd grabette/packages/casquette
make install-rpi        # I2C, NTP, apt deps, venv
sudo reboot             # required if install-rpi enabled I2C
make check              # post-reboot hardware diagnostic (camera + IMU)
```

`make check` validates the camera and the BMI088. It also probes
`casquette-bluetooth.service` and reports a warning if it isn't installed yet —
that's the expected state right after `install-rpi`.

Then start the service manually or install at boot:

```bash
uv run --package casquette python -m casquette   # foreground (Ctrl-C to stop)
# — or —
make install-systemd                              # boot-time start (main + bluetooth)
make check                                        # bluetooth should now report [OK]
```

`make install-rpi` is idempotent — re-running it is safe. Under the hood it:

- runs `make enable-i2c` to enable I2C bus 1 with `raspi-config` (the reboot
  makes `/dev/i2c-1` appear);
- runs `make install-ntp` to pin the clock to the grabettes' time service (see
  [Clock sync](#clock-sync-for-multi-device-recording-make-install-ntp) below);
- installs `python3-libcamera`, `python3-picamera2`, `libcap-dev`, `ffmpeg`,
  `i2c-tools` and `git-lfs` via apt;
- recreates a `--system-site-packages` venv at the workspace root, so apt's
  `libcamera` is visible (otherwise `uv` tries to build `python-prctl` from PyPI);
- runs `uv sync --package casquette --extra rpi` and verifies that `picamera2`,
  `numpy` and `adafruit_extended_bus` all import.

Two optional targets enable dashboard buttons:

- `make install-poweroff` — the **Power off** button (a sudoers rule limited
  to `systemctl poweroff`);
- `make install-webcam` — the **Switch to USB webcam** button: builds
  `uvc-gadget` and adds the `dwc2` overlay, so the Pi becomes a plain UVC webcam
  on its USB data port (reboot once afterwards). Back to normal:
  `sudo casquette-mode normal`, or reboot.

`make help` lists every target.

#### Clock sync for multi-device recording (`make install-ntp`)

The casquette video is matched to the grabettes' poses through each device's
own clock, so a clock offset between them shifts the ArUco cubes in time. On
the default NTP pool it moved by about 55 ms between two sessions of the same
day. `make install-ntp` installs the grabettes' drop-in,
`../grabette/config/timesyncd-grabette.conf`, as
`/etc/systemd/timesyncd.conf.d/grabette.conf`. This pins `systemd-timesyncd` to
the same time service as the grabettes (`time.cloudflare.com`).

`install-rpi` runs it on a fresh install. On a casquette installed before the
target existed, run `make install-ntp` once. Then check that every device
(casquette and grabettes) shows the same `Server:` and a small `Offset:`:

```bash
timedatectl timesync-status
```

## Usage

Browse to `http://<casquette-hostname>.local:8000` (the device IP works too).
The dashboard shows:

- **Device** and **Health** cards (battery, temperature, WiFi signal);
- the **live camera view**;
- the **tasks** and recorded **episodes**, which can be downloaded;
- the **Hugging Face account** sign-in: once signed in, open the Fleet Space to
  start recording organized data and creating datasets;
- **Switch to USB webcam** and **Power off** buttons (see the optional targets
  above).

Settings are environment variables prefixed with `CASQUETTE_` (see
`casquette/config.py`, e.g. `CASQUETTE_CAMERA_EXPOSURE_US`). On the device, put
them in `/etc/casquette/env`, which `make install-systemd` creates with the
Fleet settings (`CASQUETTE_RELAY_URL`, `CASQUETTE_DEVICE_NAME`) commented out,
then `sudo systemctl restart casquette`.

## systemd

`make install-systemd` installs the services (`casquette.service`, the capture
and dashboard server, and `casquette-bluetooth.service`, BLE WiFi setup),
patching the hard-coded workspace path and user in each unit file to this
device's, then enables + starts them. It also sets BlueZ to BLE-only mode and
creates `/etc/casquette/env` if it is missing.

```bash
make install-systemd
journalctl -u casquette -f             # main service logs
journalctl -u casquette-bluetooth -f   # BT WiFi-setup service logs
```

## Documentation

*WIP* — API docs are intentionally omitted while the design is in flux. A
running service lists its HTTP endpoints at `http://<casquette-hostname>.local:8000/docs`.

## Related packages

| Package | Description |
|---|---|
| [grabette](../grabette) | Handheld data-collection device (camera + depth camera + angle sensors) |
| [grabette-postprocess](https://github.com/pollen-robotics/grabette-slam/tree/develop/grabette-postprocess) | SLAM/VIO + LeRobot dataset generation (Docker) |
