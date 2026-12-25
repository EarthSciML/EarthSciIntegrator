"""Settings that must be made before JAX is imported, and shared fixtures."""

import os

# The package refuses to run without 64-bit mode. The platform can be overridden, so that
# the same tests run on an accelerator.
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """A random generator with a fixed seed."""
    return np.random.default_rng(20261224)
