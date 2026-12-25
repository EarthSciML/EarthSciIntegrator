"""Durations of a run configuration, in seconds (spec/run-config.md §2.2)."""

import math
import re
from collections.abc import Mapping

from .errors import ConfigError

_UNIT_SECONDS = {"s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0}
# The run-config schema's pattern. That the number is positive is checked on its value.
_NUMBER_AND_UNIT = re.compile(r"([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?) ?(s|min|h|day)")


def parse_duration(value: float | str, parameters: Mapping[str, float] | None = None) -> float:
    """Return the seconds of a duration.

    `value` is a positive number of seconds, a string `"<number> <unit>"` with the unit
    `s`, `min`, `h` or `day`, or the name of one of `parameters`, whose value is in
    seconds. The number is rounded to binary64 before it is multiplied by the unit's
    seconds. Anything else raises `ConfigError`, whose message starts with the refusal code
    of spec/planner-errors.json.
    """
    if isinstance(value, str):
        literal = _NUMBER_AND_UNIT.fullmatch(value)
        if literal is not None:
            seconds = float(literal[1]) * _UNIT_SECONDS[literal[2]]
        elif parameters is not None and value in parameters:
            seconds = float(parameters[value])
        else:
            raise ConfigError(
                f"name_unresolved: {value!r} is neither a duration such as '10 min' "
                "nor the name of a parameter"
            )
    elif isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"run_config_invalid: {value!r} is not a duration")
    else:
        seconds = float(value)
    if not 0.0 < seconds < math.inf:
        raise ConfigError(
            f"run_config_invalid: the duration {value!r} is {seconds} seconds, "
            "not a positive finite number"
        )
    return seconds
