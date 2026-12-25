"""The coefficient tables load, and their coefficients are consistent."""

import json
from pathlib import Path

import numpy as np
import pytest

import earthsci_integrator
from earthsci_integrator.errors import ConfigError
from earthsci_integrator.tableau import parse_tableau, tableau, tableau_names

DATA = Path(earthsci_integrator.__file__).parent / "data"
TABLES = [tableau(name) for name in tableau_names()]
# The coefficients are rounded to binary64, so sums of a few of them are off by a few units
# in the last place.
ROUNDING = 1e-14


def with_form(*forms):
    chosen = [table for table in TABLES if table.form in forms]
    return pytest.mark.parametrize("table", chosen, ids=[table.name for table in chosen])


def test_every_method_of_the_run_config_schema_has_a_table():
    schema = json.loads((DATA / "schemas" / "run-config.schema.json").read_text())
    assert set(tableau_names()) == set(schema["$defs"]["alg"]["enum"]) - {"auto"}


@with_form("butcher", "sdirk")
def test_butcher_coefficients(table):
    A, b, c = np.array(table.A), np.array(table.b), np.array(table.c)
    np.testing.assert_allclose(A.sum(axis=1), c, atol=ROUNDING)
    assert b.sum() == pytest.approx(1, abs=ROUNDING)
    if table.btilde is not None:
        assert sum(table.btilde) == pytest.approx(0, abs=ROUNDING)
    if table.stiffly_accurate:
        np.testing.assert_array_equal(A[-1], b)


@with_form("butcher")
def test_explicit_stages_read_only_earlier_ones(table):
    np.testing.assert_array_equal(np.triu(table.A), 0)


@with_form("sdirk")
def test_implicit_stages_share_one_diagonal(table):
    A = np.array(table.A)
    np.testing.assert_array_equal(np.triu(A, 1), 0)
    diagonal = np.diag(A)[1:] if table.explicit_first_stage else np.diag(A)
    np.testing.assert_allclose(diagonal, diagonal[0], atol=ROUNDING)
    assert table.explicit_first_stage == (A[0, 0] == 0)


@with_form("shu_osher")
def test_shu_osher_coefficients(table):
    # The time of each evaluation is that of the same steps on u' = 1 from 0.
    times = [0.0]
    for alpha, beta in zip(table.alpha, table.beta, strict=True):
        assert sum(alpha) == pytest.approx(1, abs=ROUNDING)
        times.append(np.dot(alpha, times) + sum(beta))
    np.testing.assert_allclose(times, [*table.c, 1.0], atol=ROUNDING)


@with_form("rosenbrock_transformed")
def test_rosenbrock_stages_read_only_earlier_ones(table):
    np.testing.assert_array_equal(np.triu(table.A), 0)
    np.testing.assert_array_equal(np.triu(table.C), 0)
    assert len(table.d) == table.stages


@pytest.mark.parametrize("table", TABLES, ids=[table.name for table in TABLES])
def test_estimates_have_their_constants(table):
    needs = {
        "embedded": table.btilde,
        "embedded_smoothed": table.btilde,
        "shu_osher_embedded": table.embedded,
        "residual_control": table.residual_control,
        "divided_difference": table.divided_difference,
    }
    assert needs.get(table.error_estimate, "nothing") is not None
    assert (table.embedded_order is not None) == table.has_error_estimate
    assert (table.kpp is not None) == table.name.startswith("KPP_")


def test_values_are_the_file_s():
    raw = json.loads((DATA / "tableaus" / "Tsit5.json").read_text())
    table = tableau("Tsit5")
    assert [list(row) for row in table.A] == raw["A"]
    assert table.controller.beta1 == raw["controller"]["beta1"]


def test_an_unknown_method_is_refused():
    with pytest.raises(ConfigError, match="Euler4"):
        tableau("Euler4")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra": 1}, "extra"),
        ({"b": None}, "needs 'b'"),
        ({"c": [0.0]}, "'c' has 1 entries"),
        ({"A": [[0.0]]}, "'A' is not a matrix"),
        ({"controller": None}, "controller constants"),
    ],
)
def test_a_malformed_table_is_refused(change, message):
    raw = json.loads((DATA / "tableaus" / "BS3.json").read_text()) | change
    raw = {key: value for key, value in raw.items() if value is not None or key == "controller"}
    with pytest.raises(ConfigError, match=message):
        parse_tableau(raw)
