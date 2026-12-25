"""The package as a whole: its imports, its 64-bit check and what is not implemented."""

import ast
import inspect
import pickle
import pkgutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import jax
import pytest

import earthsci_integrator
from earthsci_integrator import ConfigError, PlannerRefusal, UnsupportedError
from earthsci_integrator.numerics import require_64_bit

MODULES = [
    import_module(info.name)
    for info in pkgutil.walk_packages(earthsci_integrator.__path__, "earthsci_integrator.")
    if not info.name.endswith("__main__")
]


def raises_unsupported(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Raise)
        and isinstance(statement.exc, ast.Call)
        and ast.unparse(statement.exc.func) == "UnsupportedError"
    )


def unimplemented_functions():
    """Yield every module-level function whose body does nothing but refuse.

    It may check its preconditions first, so a body counts when its last statement is the
    refusal and it returns nothing.
    """
    for module in MODULES:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or not raises_unsupported(node.body[-1]):
                continue
            if not any(isinstance(inner, ast.Return) for inner in ast.walk(node)):
                yield pytest.param(getattr(module, node.name), id=f"{module.__name__}.{node.name}")


@pytest.mark.parametrize("function", list(unimplemented_functions()))
def test_what_is_not_implemented_says_so(function):
    class Anything:
        """Stands for an argument: the functions read at most a name or an id."""

        name = id = "example"

    required = {
        name: Anything()
        for name, parameter in inspect.signature(function).parameters.items()
        if parameter.default is inspect.Parameter.empty
    }
    with pytest.raises(UnsupportedError) as error:
        function(**required)
    assert error.value.construct


def test_every_public_function_is_documented():
    for module in MODULES:
        for name, member in inspect.getmembers(module, inspect.isfunction):
            if member.__module__ == module.__name__ and not name.startswith("_"):
                assert member.__doc__, f"{module.__name__}.{name}"


def test_public_names():
    documented = {
        "SPEC_VERSION",
        "load_plan",
        "run",
        "toy_problem",
        "build_run",
        "replay",
        "gradient",
        "RunOptions",
        "Capacities",
        "DataOptions",
        "ForwardRun",
        "ConfigError",
        "UnsupportedError",
        "RunError",
        "ReplayMismatchError",
        "PlannerRefusal",
    }
    assert documented <= set(earthsci_integrator.__all__)
    for name in earthsci_integrator.__all__:
        assert hasattr(earthsci_integrator, name)


def test_import_does_not_load_the_document_compiler_or_the_data_reader():
    script = (
        "import sys, earthsci_integrator\n"
        "print(sorted({'earthsci_ast', 'earthsciio'} & set(sys.modules)))"
    )
    # Any attempt to import either is recorded, even where it is not installed.
    refuse = (
        "import sys\n"
        "class Refuse:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        assert name.split('.')[0] not in ('earthsci_ast', 'earthsciio'), name\n"
        "sys.meta_path.insert(0, Refuse())\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", refuse + script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize(
    "call",
    [
        require_64_bit,
        lambda: earthsci_integrator.load_plan("plan"),
        lambda: earthsci_integrator.toy_problem("robertson"),
        lambda: earthsci_integrator.build_run(None, {}),
        lambda: earthsci_integrator.run(None),
        lambda: earthsci_integrator.replay(None, None),
        lambda: earthsci_integrator.gradient(None),
    ],
)
def test_64_bit_mode_is_required_and_not_changed(call):
    with jax.enable_x64(False):
        with pytest.raises(ConfigError, match="JAX_ENABLE_X64=1"):
            call()
        assert not jax.config.jax_enable_x64
    require_64_bit()


def test_errors_carry_their_parts():
    unsupported = UnsupportedError("the relax method", "root.2")
    assert "the relax method" in str(unsupported)
    assert "root.2" in str(unsupported)
    refusal = PlannerRefusal("name_unresolved", "/step/limits/0", "no such name")
    for error in (unsupported, refusal):
        assert str(pickle.loads(pickle.dumps(error))) == str(error)
