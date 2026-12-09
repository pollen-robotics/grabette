"""PiSugar 3 UPS over I2C (addr 0x57): battery gauge and power cut.

Battery: same reading as grabette's ``_pisugar_battery``, called by the fleet relay's
battery loop (every 30 s, off the event loop) so the fleet can show the
casquette's charge. Best-effort: with no PiSugar / no I2C (or smbus2 missing,
e.g. on a dev machine) it returns None and the fleet simply shows no gauge.
"""

from __future__ import annotations

import threading
import time

_PISUGAR_ADDR = 0x57
_PISUGAR_BATTERY_REG = 0x2A
_PISUGAR_CTRL1 = 0x02
_PISUGAR_OUTPUT_BIT = 1 << 5  # CTRL1 bit 5: 5V output enabled
_PISUGAR_POWER_PLUGGED_BIT = 1 << 7  # CTRL1 bit 7: external power present
_PISUGAR_COUNTDOWN = 0x09      # shutdown countdown, seconds (protected)
_PISUGAR_WRITE_ENABLE = 0x0B   # write-protect register
_PISUGAR_UNLOCK = 0x29
_I2C_BUS = 1
_EMA_ALPHA = 0.2
# Two callers (the fleet relay's battery loop and the dashboard's system info
# poll): the gauge is slow-moving, so hit I2C at most this often and serve the
# cached value in between. Also keeps the EMA's pace independent of callers.
_READ_INTERVAL_S = 30.0

# The plug state is polled by the dashboard every few seconds, on I2C bus 1
# which it shares with the IMU: one read per this interval at most, so a
# dashboard left open during a recording does not add traffic next to the
# IMU's FIFO drain. Short enough that the charge mark appears quickly.
_PLUGGED_INTERVAL_S = 5.0

_lock = threading.Lock()
_ema: float | None = None
_last: float | None = None
_last_read: float | None = None
_plugged: bool | None = None
_plugged_read: float | None = None


def read_battery_percent() -> float | None:
    """Battery % (0-100), smoothed, or None when it cannot be read.

    Median of 3 rapid reads discards I2C glitches; an EMA (α=0.2) keeps the
    shown percentage from bouncing with fuel-gauge noise and load changes. A
    failed read keeps the previous value rather than blinking to "unknown".
    Throttled to one I2C read per _READ_INTERVAL_S.
    """
    global _ema, _last, _last_read
    with _lock:
        now = time.monotonic()
        if _last is not None and _last_read is not None and now - _last_read < _READ_INTERVAL_S:
            return _last
        try:
            import smbus2

            bus = smbus2.SMBus(_I2C_BUS)
            try:
                readings = sorted(
                    bus.read_byte_data(_PISUGAR_ADDR, _PISUGAR_BATTERY_REG) for _ in range(3)
                )
            finally:
                bus.close()
        except Exception:  # noqa: BLE001 — no PiSugar / no I2C / no smbus2
            return _last
        sample = float(readings[1])
        if not 0 <= sample <= 100:  # garbage byte: keep the last good value
            return _last
        _ema = sample if _ema is None else _EMA_ALPHA * sample + (1 - _EMA_ALPHA) * _ema
        _last = float(round(_ema))
        _last_read = now
        return _last


def read_power_plugged() -> bool | None:
    """Whether external power is plugged into the PiSugar (CTRL1 bit 7), or None
    without a PiSugar. Cached for _PLUGGED_INTERVAL_S (shared I2C bus, see
    above). Same as grabette's ``_pisugar_charging``."""
    global _plugged, _plugged_read
    with _lock:
        now = time.monotonic()
        if _plugged_read is not None and now - _plugged_read < _PLUGGED_INTERVAL_S:
            return _plugged
        try:
            import smbus2

            bus = smbus2.SMBus(_I2C_BUS)
            try:
                ctrl1 = bus.read_byte_data(_PISUGAR_ADDR, _PISUGAR_CTRL1)
            finally:
                bus.close()
            _plugged = bool(ctrl1 & _PISUGAR_POWER_PLUGGED_BIT)
        except Exception:  # noqa: BLE001
            _plugged = None
        _plugged_read = now
        return _plugged


def cut_power(delay_s: int = 30) -> bool:
    """Arm the PiSugar 3 to physically cut its 5V rail after ``delay_s``.

    `systemctl poweroff` only halts the OS: the UPS keeps feeding the board,
    which then drains the battery with its LEDs still lit. Armed before the
    poweroff, the countdown lets the OS halt cleanly, then power really drops.
    Same sequence as grabette's ``_pisugar_cut_power``.

    Best-effort: False with no PiSugar / no I2C; the caller powers off anyway.
    """
    try:
        import smbus2

        bus = smbus2.SMBus(_I2C_BUS)
        try:
            bus.write_byte_data(_PISUGAR_ADDR, _PISUGAR_WRITE_ENABLE, _PISUGAR_UNLOCK)
            bus.write_byte_data(_PISUGAR_ADDR, _PISUGAR_COUNTDOWN, delay_s & 0xFF)
            # Clearing the output-enable bit starts the countdown to the cut.
            ctrl1 = bus.read_byte_data(_PISUGAR_ADDR, _PISUGAR_CTRL1)
            bus.write_byte_data(_PISUGAR_ADDR, _PISUGAR_WRITE_ENABLE, _PISUGAR_UNLOCK)
            bus.write_byte_data(_PISUGAR_ADDR, _PISUGAR_CTRL1, ctrl1 & ~_PISUGAR_OUTPUT_BIT)
        finally:
            bus.close()
        return True
    except Exception:  # noqa: BLE001
        return False
