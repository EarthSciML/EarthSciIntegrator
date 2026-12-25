"""Durations of a run configuration, in seconds (spec/run-config.md §2.2)."""

from collections.abc import Mapping

from .errors import UnsupportedError


def parse_duration(value: float | str, parameters: Mapping[str, float] | None = None) -> float:
    """Return the seconds of a duration.

    `value` is a positive number of seconds, a string `"<number> <unit>"` with the unit
    `s`, `min`, `h` or `day`, or the name of one of `parameters`, whose value is in
    seconds. The number is rounded to binary64 before it is multiplied by the unit's
    seconds. Anything else raises `ConfigError`.
    """
    raise UnsupportedError("durations")
