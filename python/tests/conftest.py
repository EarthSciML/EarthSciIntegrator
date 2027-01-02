"""Settings that must be made before JAX is imported, and shared fixtures."""

import os

# The package refuses to run without 64-bit mode. The platform can be overridden, so that
# the same tests run on an accelerator.
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

SKIPS_FAIL = os.environ.get("EARTHSCI_SKIPS_FAIL", "") not in ("", "0")
"""Whether a test that is skipped fails, which CI asks for where everything is installed."""


def _without_skip(report):
    """Make a skip a failure if `SKIPS_FAIL`, except of a test parametrized over no cases."""
    if SKIPS_FAIL and report.skipped and not hasattr(report, "wasxfail"):
        _, _, reason = report.longrepr
        if "got empty parameter set" not in reason:
            report.outcome = "failed"
            report.longrepr = f"EARTHSCI_SKIPS_FAIL is set, and this was skipped: {reason}"
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport():
    return _without_skip((yield))


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report():
    return _without_skip((yield))


@pytest.fixture
def rng() -> np.random.Generator:
    """A random generator with a fixed seed."""
    return np.random.default_rng(20261224)


@pytest.fixture
def host_callbacks():
    """Skip the test where a program cannot call the host.

    JAX runs a callback of `jax.debug` on the CPU device, which it does not have when
    `JAX_PLATFORMS` names an accelerator alone.
    """
    import jax

    try:
        jax.devices("cpu")
    except RuntimeError:
        pytest.skip("the fixture `host_callbacks` needs a CPU device: add cpu to JAX_PLATFORMS")


@pytest.fixture
def modes(monkeypatch, host_callbacks):
    """Collect the mode at the start of each invocation and after each accepted step."""
    import jax
    import numpy as np

    from earthsci_integrator.program import switching

    seen = []

    def collect(taken, side, sliding):
        if taken:
            seen.append((side.tolist(), np.flatnonzero(sliding).tolist()))

    begin, settle = switching.Watcher.begin, switching.Watcher.settle

    def begun(self, *args):
        watch, hindrance = begin(self, *args)
        jax.debug.callback(collect, True, *watch.mode, ordered=True)
        return watch, hindrance

    def settled(self, watch, ending, u, t, advances, moved):
        after = settle(self, watch, ending, u, t, advances, moved)
        jax.debug.callback(collect, advances, *after[0].mode, ordered=True)
        return after

    monkeypatch.setattr(switching.Watcher, "begin", begun)
    monkeypatch.setattr(switching.Watcher, "settle", settled)
    return seen
