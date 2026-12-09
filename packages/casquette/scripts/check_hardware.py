"""Casquette hardware diagnostic — checks camera and IMU.

Run on the Pi:
    uv run python scripts/check_hardware.py
"""

import sys
import time

from casquette.config import settings


def section(name):
    print(f"\n{'=' * 50}")
    print(f"  {name}")
    print(f"{'=' * 50}")


def ok(msg):
    print(f"  [OK]   {msg}")


def fail(msg):
    print(f"  [FAIL] {msg}")


def warn(msg):
    print(f"  [WARN] {msg}")


def check_camera():
    section("Camera (picamera2)")
    try:
        from picamera2 import Picamera2
        cam = Picamera2()
        config = cam.create_still_configuration(main={"size": (1296, 972)})
        cam.configure(config)
        cam.start()
        time.sleep(0.5)
        metadata = cam.capture_metadata()
        cam.stop()
        cam.close()

        exposure = metadata.get("ExposureTime", "?")
        gain = metadata.get("AnalogueGain", "?")
        sensor_ts = metadata.get("SensorTimestamp")
        ok(f"1296x972, exposure={exposure}us, gain={gain:.1f}")
        if sensor_ts:
            ok(f"SensorTimestamp available ({sensor_ts})")
        else:
            warn("SensorTimestamp not available")
        return True
    except ImportError:
        fail("picamera2 not installed")
        return False
    except Exception as e:
        fail(str(e))
        return False


def check_imu():
    """Probe the same IMU candidates as the service (settings.imu_candidates),
    with the same auto-detection, and read one live sample."""
    tried = ", ".join(f"{sensor} on bus {bus}" for sensor, bus, _ in settings.imu_candidates)
    section(f"IMU (auto-detect: {tried})")
    try:
        from casquette.hardware.imu import detect_imu_capture
        from casquette.hardware.sync import SyncManager

        imu = detect_imu_capture(SyncManager(), settings.imu_candidates, settings.imu_hz)
        if imu is None:
            fail(f"no IMU answered on I2C; tried {tried}")
            return False
        try:
            ok(f"{imu.sensor} detected on I2C bus {imu.i2c_bus}")
            live = imu.read_live()
            if live is None:
                fail("IMU detected but returned no sample")
                return False
            (ax, ay, az), (gx, gy, gz) = live
            ok(f"Accel: ({ax:.2f}, {ay:.2f}, {az:.2f}) m/s²")
            ok(f"Gyro:  ({gx:.3f}, {gy:.3f}, {gz:.3f}) rad/s")
            return True
        finally:
            imu.close()
    except ImportError as e:
        fail(f"IMU driver dependency missing: {e}")
        return False
    except Exception as e:
        fail(str(e))
        return False


def check_bluetooth():
    section("Bluetooth Service")
    try:
        import subprocess
        result = subprocess.run(
            ["systemctl", "is-active", "casquette-bluetooth"],
            capture_output=True, text=True,
        )
        status = result.stdout.strip()
        if status == "active":
            ok("casquette-bluetooth.service is running")
            return True
        else:
            warn(f"casquette-bluetooth.service is {status}")
            return False
    except Exception as e:
        fail(str(e))
        return False


def main():
    print("Casquette Hardware Diagnostic")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    results = {}
    results["Camera"] = check_camera()
    results["IMU"] = check_imu()
    results["Bluetooth"] = check_bluetooth()

    section("Summary")
    all_ok = True
    for name, passed in results.items():
        status = "[OK]  " if passed else "[FAIL]"
        print(f"  {status} {name}")
        if not passed:
            all_ok = False

    print()
    if all_ok:
        print("All checks passed.")
    else:
        print("Some checks failed — see details above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
