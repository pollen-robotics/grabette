"""PiSugar 3 battery reader: median + EMA, and None/last-value on failure."""

from __future__ import annotations

import sys
import types

import pytest

from casquette.hardware import pisugar


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    # No throttle by default: each call is a fresh I2C read.
    monkeypatch.setattr(pisugar, "_READ_INTERVAL_S", 0.0)
    pisugar._ema = pisugar._last = pisugar._last_read = None
    pisugar._plugged = pisugar._plugged_read = None
    yield
    pisugar._ema = pisugar._last = pisugar._last_read = None
    pisugar._plugged = pisugar._plugged_read = None


def _fake_smbus(monkeypatch, values):
    it = iter(values)

    class Bus:
        def __init__(self, n): pass
        def read_byte_data(self, addr, reg):
            assert (addr, reg) == (0x57, 0x2A)
            v = next(it)
            if isinstance(v, Exception):
                raise v
            return v
        def close(self): pass

    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=Bus))


def test_no_pisugar_returns_none(monkeypatch):
    _fake_smbus(monkeypatch, [OSError("no device")])
    assert pisugar.read_battery_percent() is None


def test_median_then_ema(monkeypatch):
    _fake_smbus(monkeypatch, [80, 3, 81, 60, 60, 60])
    assert pisugar.read_battery_percent() == 80      # median discards the glitch
    assert pisugar.read_battery_percent() == 76      # 0.2*60 + 0.8*80


def test_failed_read_keeps_last_value(monkeypatch):
    _fake_smbus(monkeypatch, [50, 50, 50, OSError("glitch")])
    assert pisugar.read_battery_percent() == 50
    assert pisugar.read_battery_percent() == 50


def test_out_of_range_is_ignored(monkeypatch):
    _fake_smbus(monkeypatch, [40, 40, 40, 255, 255, 255])
    assert pisugar.read_battery_percent() == 40
    assert pisugar.read_battery_percent() == 40


def test_cut_power_arms_countdown_then_clears_output(monkeypatch):
    writes = []

    class Bus:
        def __init__(self, n): pass
        def write_byte_data(self, addr, reg, val): writes.append((addr, reg, val))
        def read_byte_data(self, addr, reg):
            assert (addr, reg) == (0x57, 0x02)
            return 0b1010_0000  # output enabled + power plugged
        def close(self): pass

    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=Bus))
    assert pisugar.cut_power(30) is True
    assert writes == [
        (0x57, 0x0B, 0x29), (0x57, 0x09, 30),          # unlock, countdown
        (0x57, 0x0B, 0x29), (0x57, 0x02, 0b1000_0000),  # unlock, output bit cleared
    ]


def test_cut_power_without_pisugar_is_false(monkeypatch):
    class Bus:
        def __init__(self, n): raise OSError("no i2c")

    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=Bus))
    assert pisugar.cut_power() is False


def test_reads_are_throttled(monkeypatch):
    monkeypatch.setattr(pisugar, "_READ_INTERVAL_S", 30.0)
    _fake_smbus(monkeypatch, [70, 70, 70])  # a second I2C read would exhaust this
    assert pisugar.read_battery_percent() == 70
    assert pisugar.read_battery_percent() == 70


@pytest.mark.parametrize("ctrl1,plugged", [(0b1010_0000, True), (0b0010_0000, False)])
def test_power_plugged_bit(monkeypatch, ctrl1, plugged):
    class Bus:
        def __init__(self, n): pass
        def read_byte_data(self, addr, reg):
            assert (addr, reg) == (0x57, 0x02)
            return ctrl1
        def close(self): pass

    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=Bus))
    assert pisugar.read_power_plugged() is plugged


def test_power_plugged_without_pisugar_is_none(monkeypatch):
    _fake_smbus(monkeypatch, [OSError("no device")])
    assert pisugar.read_power_plugged() is None


def test_power_plugged_is_cached(monkeypatch):
    """The dashboard polls it often, on the IMU's I2C bus: one read per interval."""
    reads = []

    class Bus:
        def __init__(self, n): pass
        def read_byte_data(self, addr, reg):
            reads.append(reg)
            return 0b1010_0000
        def close(self): pass

    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=Bus))
    assert pisugar.read_power_plugged() is True
    assert pisugar.read_power_plugged() is True
    assert len(reads) == 1
