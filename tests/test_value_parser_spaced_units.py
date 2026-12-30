"""A space between a number and its prefix/unit must not drop the prefix."""

import pytest

from src.simulation.value_parser import parse_value


@pytest.mark.parametrize("text,value", [("10 uF", 10e-6), ("10 kΩ", 10e3), ("1 M", 1e6),
                                        ("100 nF", 100e-9), ("4.7 uH", 4.7e-6),
                                        ("10uF 25V", 10e-6), ("4k7", 4700)])
def test_spaced_units(text, value):
    assert parse_value(text) == pytest.approx(value)
