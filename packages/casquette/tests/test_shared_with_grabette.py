"""The casquette's copies of the grabette's timing code must not drift."""
from pathlib import Path

import pytest

PACKAGES = Path(__file__).resolve().parents[2]
SHARED = ["frame_timing.py", "sync.py"]


@pytest.mark.parametrize("name", SHARED)
def test_module_is_the_grabettes(name):
    grabette = PACKAGES / "grabette" / "grabette" / "hardware" / name
    if not grabette.is_file():
        pytest.skip("grabette package not in this checkout")
    casquette = PACKAGES / "casquette" / "casquette" / "hardware" / name
    assert casquette.read_text() == grabette.read_text(), (
        f"casquette/hardware/{name} differs from grabette/hardware/{name}: copy it over")
