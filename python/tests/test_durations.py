"""Durations: every form of spec/run-config.md §2.2, their rounding, and what is refused.

Every comparison is exact: a duration is one binary64 product, which NumPy and the
specification's own example give to the last bit.
"""

import math

import pytest

from earthsci_integrator import ConfigError
from earthsci_integrator.durations import parse_duration


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        (300, 300.0),
        (40.5, 40.5),
        (5e-324, 5e-324),
        ("30 s", 30.0),
        ("10 min", 600.0),
        ("2 h", 7200.0),
        ("21900 day", 21900 * 86400.0),
        ("1.5min", 90.0),
        ("1e2 s", 100.0),
        ("2.5E-1 h", 900.0),
        ("1e+1 day", 864000.0),
        ("007 s", 7.0),
        ("0.5 s", 0.5),
    ],
)
def test_numbers_and_units(value, seconds):
    parsed = parse_duration(value)
    assert parsed == seconds
    assert type(parsed) is float


def test_the_number_is_rounded_before_the_product():
    # The specification's example: the exact value of 1.1 h rounds to 3960.
    assert parse_duration("1.1 h") == 3960.0000000000005
    assert parse_duration("0.1 day") == 0.1 * 86400.0
    # More digits than binary64 holds give the nearest binary64.
    assert parse_duration("0.1000000000000000055511151231257827 min") == 0.1 * 60.0


def test_a_parameter_gives_its_value():
    parameters = {"chemdt": 60.0, "Slow.dt": 0.1, "s": 7.0, "bad": -1.0, "missing": math.nan}
    assert parse_duration("chemdt", parameters) == 60.0
    assert parse_duration("Slow.dt", parameters) == 0.1
    assert parse_duration("s", parameters) == 7.0
    assert parse_duration("2 s", parameters) == 2.0
    for name in ("bad", "missing"):
        with pytest.raises(ConfigError, match="run_config_invalid"):
            parse_duration(name, parameters)
    for parameters_without_it in (None, {}, parameters):
        with pytest.raises(ConfigError, match=r"name_unresolved.*other"):
            parse_duration("other", parameters_without_it)


@pytest.mark.parametrize(
    "value",
    [
        *(0, -1, 0.0, math.inf, math.nan, True, None, [1]),
        *("0 s", "0.0 h", "1e-400 s", "1e400 s", "1e308 day"),
        *("", "5", "s", "5 m", "10 yr", "5 S", "-5 s", "+5 s", ".5 s", "5. s", "1.2.3 s"),
        *("5  s", " 5 s", "5 s ", "5 s\n", "5\ts", "1_000 s", "٥ s", "nan s", "inf s", "0x1 s"),
        *("auto", "step", "accumulated"),
    ],
)
def test_what_is_not_a_duration(value):
    with pytest.raises(ConfigError):
        parse_duration(value)
