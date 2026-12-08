"""PiSugar 3 battery reader: median + EMA, and None/last-value on failure."""

from __future__ import annotations

import sys
import types

import pytest

from casquette.hardware import pisugar


@pytest.fixture(autouse=True)
def _reset():
    pisugar._ema = pisugar._last = None
    yield
    pisugar._ema = pisugar._last = None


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
