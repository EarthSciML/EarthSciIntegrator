"""What the tests of plans need from outside this package.

The document compiler is part of EarthSciAST. The planner is a Rust program, the example
`plan_one` of `rust/earthsci-integrator-planner`: `EARTHSCI_PLANNER` is the path of the
compiled program.
"""

import os
import shutil

import pytest

from earthsci_integrator.operators.documents import missing_compiler

needs_compiler = pytest.mark.skipif(
    missing_compiler() is not None,
    reason=f"the installed packages do not have {missing_compiler()}, which compiles documents",
)

PLANNER = os.environ.get("EARTHSCI_PLANNER")

needs_planner = pytest.mark.skipif(
    PLANNER is None or shutil.which(PLANNER) is None,
    reason="EARTHSCI_PLANNER does not name the compiled example plan_one of the Rust planner",
)
