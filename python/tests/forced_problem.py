"""A problem whose data changes during the run, and its steps in plain NumPy.

Three states decay at a rate that comes as two hourly records, between which the operator
interpolates in time, and grow by a source that comes as one record:

    u' = -q (F_0 + w (F_1 - F_0)) u + S,    w = t / hour - floor(t / hour)

An "hour" is half a unit of time, so its multiples are exact numbers. The source changes at
other times than the rate.
"""

import math
from itertools import pairwise

import jax.numpy as jnp
import numpy as np

from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.operators.interface import DenseLayout, no_document_fault, ok
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import MacroStep
from earthsci_integrator.tableau import tableau
from hand_built import failing, plain_step
from plain_run import plain_steps, spec_of

HOUR = 0.5
CELLS = 3
SOURCE_TIMES = (0.0, 0.7, 1.9)


def record(hour):
    """Return a record of the rate. Neighbouring records differ by a half and more."""
    return 1.0 + math.sin(2.0 * hour) + 0.1 * np.arange(CELLS)


def source(number):
    return np.array([0.3, -0.2, 0.5]) * (-1.0) ** number


def slope(xp, u, q, t, rate, gain):
    w = t / HOUR - xp.floor(t / HOUR)
    return -q * (rate[0] + w * (rate[1] - rate[0])) * u + gain


class ForcedDecay:
    """The operator, which checks that `t` is not above `last_time`."""

    name = "forced"
    depends_on_t = True
    linear_in_u = False
    writes = np.arange(CELLS)
    reads = writes

    def __init__(self, last_time=None):
        self.layout = DenseLayout(self.writes)
        self.last_time = last_time
        self.traces = 0

    def rhs(self, u, p, t, forcing):
        self.traces += 1
        fault = no_document_fault() if self.last_time is None else failing(t > self.last_time)
        return ok(slope(jnp, u, p[0], t, *forcing))._replace(fault=fault)

    def _rate(self, t, forcing):
        return slope(jnp, jnp.ones(CELLS), 1.0, t, forcing[0], 0.0)

    def jac(self, u, p, t, forcing):
        return ok(jnp.diag(p[0] * self._rate(t, forcing)))

    def ft(self, u, p, t, forcing):
        rate, _ = forcing
        return ok(-p[0] * (rate[1] - rate[0]) / HOUR * u)

    def vjp_u(self, u, p, t, forcing, w):
        return ok(p[0] * self._rate(t, forcing) * w)

    def vjp_p(self, u, p, t, forcing, w):
        return ok(jnp.sum(self._rate(t, forcing) * u * w)[None])


def buffers(end, read=None):
    """Return the problem's data until `end`. `read` replaces that of the rate."""
    hours = np.arange(math.floor(end / HOUR) + 1)

    def both(number):
        return np.stack([record(number), record(number + 1)])

    rate = DataBuffer(
        name="rate",
        times=hours * HOUR,
        read=read or both,
        shape=(2, CELLS),
        records_per_sample=2,
        source="the test",
    )
    gain = DataBuffer.of_values("gain", SOURCE_TIMES, [source(i) for i in range(3)])
    return rate, gain


def forced_run(node, tspan, dt, outputs=None, *, last_time=None, read=None, step=None, **options):
    """Return a run of the problem, whose schedule `node` names the operator `forced`."""
    problem = Problem(
        name="forced",
        layout=StateLayout.of({"u": (CELLS,)}),
        u0=np.array([1.0, 2.0, -1.5]),
        param_names=("q",),
        p=np.array([0.8]),
        tspan=tspan,
        operators={"forced": ForcedDecay(last_time)},
        forcing=buffers(tspan[1], read),
    )
    step = step or MacroStep(dt=dt, hit=("forcing_refresh", "output"))
    return spec_of(problem, node, tspan, dt, outputs, step=step, **options)


def changes(tspan):
    """Return the times after the start of a run at which its data changes."""
    hours = HOUR * np.arange(math.floor(tspan[1] / HOUR) + 1)
    times = np.union1d(hours, SOURCE_TIMES)
    return times[(times > tspan[0]) & (times <= tspan[1])]


class PlainSlope:
    """The right-hand side during the step from `start` to `end`, both set by the caller.

    The rate is that of the hour that a stage's time falls in, where the end of the step is that
    very time and not `t + h`. The source is that of the start of the step.
    """

    def __init__(self, xp=np, q=0.8):
        self.xp, self.q = xp, q
        self.start = self.end = None

    def __call__(self, u, t):
        t = self.end if math.isclose(t, self.end, rel_tol=1e-13) else t
        hour = math.floor(t / HOUR)
        number = int(np.searchsorted(SOURCE_TIMES, self.start, side="right")) - 1
        rate = np.stack([record(hour), record(hour + 1)])
        return slope(self.xp, u, self.q, t, rate, source(number))


def plain_forced(alg, dt, bounds, outputs=(), u0=(1.0, 2.0, -1.5)):
    """Return the time and the state after each step, with macro steps between `bounds`."""
    f, u = PlainSlope(), np.array(u0)
    stops = np.union1d(changes((bounds[0], bounds[-1])), outputs)
    times, states = [bounds[0]], [u]
    for t0, t1 in pairwise(bounds):
        steps, ends = plain_steps(dt, t0, t1, stops)
        for (t, h), end in zip(steps, ends, strict=True):
            f.start, f.end = t, end
            u = plain_step(tableau(alg), f, u, t, h)[0]
            times.append(end)
            states.append(u)
    return np.array(times), np.array(states)
