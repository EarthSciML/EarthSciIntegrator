"""Operators, maps and step limits that read data, made from those of the other tests.

Each formula is multiplied by a `rate`, which comes as two records with an interpolation in time
between them, and has a multiple of a `gain` added, which comes as one record.
"""

from dataclasses import dataclass, fields
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.operators.interface import ok
from plain_schedule import HeldTerm
from plain_split import Term

RATES = np.array([1.0, 1.4, 0.7, 1.2, 0.9])
GAINS = np.array([0.2, -0.3, 0.5])


class FedData:
    """The data, for a program and for plain Python.

    `start` is the start of the step, or the time of the map or of the limit, that plain Python
    evaluates. The gain is that of this time. The rate is a continuous function of the time of
    each call, so no choice of a record is needed for it.
    """

    def __init__(self, hour, gain_times):
        self.hour, self.gain_times = hour, gain_times
        self.start = 0.0

    def buffers(self):
        rate = DataBuffer.of_values(
            "rate",
            self.hour * np.arange(RATES.size - 1),
            [np.array(pair) for pair in pairwise(RATES)],
            records_per_sample=2,
        )
        return rate, DataBuffer.of_values("gain", self.gain_times, GAINS)

    def read(self, t, forcing):
        """Return the rate and the gain in a program, from the buffers of a call."""
        (first, second), gain = forcing
        hours = t / self.hour
        return first + (hours - jnp.floor(hours)) * (second - first), gain

    def rate(self, t):
        """Return the rate in plain Python. A complex `t` gives its derivative."""
        number = int(np.floor(np.real(t) / self.hour + 1e-9))
        weight = t / self.hour - number
        following = RATES[min(number + 1, RATES.size - 1)]
        return RATES[number] + weight * (following - RATES[number])

    def gain(self):
        return GAINS[np.searchsorted(self.gain_times, self.start + 1e-9) - 1]

    def observeds(self):
        return {
            "fed rate": lambda xp, u, p, t, o: self.rate(t),
            "fed gain": lambda xp, u, p, t, o: self.gain(),
        }


class _Reading:
    """A term that finds the rate and the gain among its observeds: in a program from the buffers
    of the call, and in plain Python by their formulas."""

    def _at(self, t, forcing):
        rate, gain = self.data.read(t, forcing)
        return super(_Reading, self.given({"fed rate": rate, "fed gain": gain}))

    def rhs(self, u, p, t, forcing):
        return self._at(t, forcing).rhs(u, p, t, ())

    def jac(self, u, p, t, forcing):
        return self._at(t, forcing).jac(u, p, t, ())

    def ft(self, u, p, t, forcing):
        return ok(jax.jacfwd(lambda t: self.rhs(u, p, t, forcing).value)(t))

    def sample(self, names, u, p, t, forcing):
        if not forcing:
            return super().sample(names, u, p, t, ())
        return self._at(t, forcing).sample(names, u, p, t, ())


@dataclass(frozen=True, eq=False)
class FedTerm(_Reading, Term):
    data: FedData = None


@dataclass(frozen=True, eq=False)
class FedHeldTerm(_Reading, HeldTerm):
    data: FedData = None


def _with_data(formula):
    return lambda xp, u, p, t, o: formula(xp, u, p, t, o) * o("fed rate") + o("fed gain")


def fed(term, data):
    """Return a term whose formula and observeds all read the data."""
    settings = {each.name: getattr(term, each.name) for each in fields(term)}
    settings["value"] = _with_data(term.value)
    settings["formulas"] = {
        **{name: _with_data(formula) for name, formula in term.formulas.items()},
        **data.observeds(),
    }
    kind = FedHeldTerm if isinstance(term, HeldTerm) else FedTerm
    return kind(**settings, data=data)
