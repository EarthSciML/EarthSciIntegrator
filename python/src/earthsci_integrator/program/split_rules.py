"""What the specification refuses in a `split_explicit` node (spec/run-config.md §8)."""

from collections.abc import Iterable
from itertools import chain, combinations
from typing import Any

from ..errors import ConfigError, UnsupportedError
from ..operators.interface import Operator
from ..problem import Problem
from ..schedule import SplitExplicitNode

_APART = {
    "fast": ("slow",),
    "scalar": ("slow", "fast"),
    "scalar_last": ("slow", "fast"),
    "finish_last": ("slow", "fast", "frozen", "scalar", "scalar_last"),
    "implicit_after": ("slow", "fast", "frozen", "scalar", "scalar_last", "finish_last"),
    "frozen_first": (
        *("slow", "fast", "frozen", "scalar", "scalar_last", "finish_last", "implicit_after"),
    ),
}
"""For each list of a node, the lists that may not name the same operator."""


def _refusal(node: SplitExplicitNode, code: str, message: str) -> ConfigError:
    return ConfigError(f"schedule node {node.id!r}: {code}: {message}")


def check_lists(node: SplitExplicitNode) -> None:
    """Raise `ConfigError` for a rule of spec/run-config.md §8 that the node alone breaks."""
    fast_alg, roles = node.fast_alg, node.roles
    linearized = fast_alg.implicit_solve == "linearized"
    samplings = ("hold", "lag", "carry", "average", "step_start")
    sampled = {key: getattr(node, key) for key in samplings}
    broken: dict[str, Any] = {
        "substeps must be even": node.substeps < 2 or node.substeps % 2 != 0,
        "slow and fast each need an operator": not node.slow or not node.fast,
        "epssm must be between 0 and 1": not 0.0 <= fast_alg.epssm <= 1.0,
        "implicit_solve 'linearized' needs vertical 'implicit'": (
            linearized and fast_alg.vertical != "implicit"
        ),
        "jacobian 'stage' needs implicit_solve 'linearized'": (
            fast_alg.jacobian == "stage" and not linearized
        ),
        "hold_first names what hold does not": set(node.hold_first) - set(node.hold),
        "an implicit_after entry follows an operator that is not fast": (
            {entry.after for entry in node.implicit_after} - set(node.fast)
        ),
    }
    for key, names in chain(roles.items(), [("stage_map", node.stage_map)], sampled.items()):
        broken[f"{key} names something twice"] = len(set(names)) < len(names)
    for key, others in _APART.items():
        for other in others:
            broken[f"an operator is both {other} and {key}"] = set(roles[key]) & set(roles[other])
    for one, other in combinations(samplings, 2):
        broken[f"an observed is in both {one} and {other}"] = {*sampled[one]} & {*sampled[other]}
    for key, bound, named in (
        ("scalar_bind_dt", node.scalar_bind_dt, node.scalar + node.scalar_last),
        ("finish_bind_dt", node.finish_bind_dt, node.finish_last),
        ("stage_map_bind_dt", node.stage_map_bind_dt, node.stage_map),
        ("implicit_after_bind_dt", node.implicit_after_bind_dt, roles["implicit_after"]),
    ):
        broken[f"{key} names an operator that has no such role"] = set(bound) - set(named)
    for message, present in broken.items():
        if present:
            raise _refusal(node, "split_explicit_invalid", message)


def check_operators(node: SplitExplicitNode, problem: Problem) -> None:
    """Raise `ConfigError` for a rule that the node breaks with the problem's operators.

    Raises `UnsupportedError` if an operator cannot be given the observeds that the node
    names for it.
    """
    for known, others, names in (
        (problem.operators, problem.maps, node.operators),
        (problem.maps, problem.operators, node.stage_map),
    ):
        for name in names:
            if name not in known:
                code = "operator_kind_mismatch" if name in others else "operator_undefined"
                kind = "map" if known is problem.maps else "term operator"
                raise _refusal(node, code, f"the problem has no {kind} {name!r}")
    bindings = chain(
        [node.bind_dt],
        *(
            by_operator.values()
            for by_operator in (
                node.scalar_bind_dt,
                node.finish_bind_dt,
                node.stage_map_bind_dt,
                node.implicit_after_bind_dt,
            )
        ),
    )
    for parameter in chain.from_iterable(bindings):
        if parameter not in problem.param_names:
            raise _refusal(node, "name_unresolved", f"the problem has no parameter {parameter!r}")

    def refuse(message: str) -> ConfigError:
        return _refusal(node, "split_explicit_invalid", message)

    def writes(names: Iterable[str]) -> set[int]:
        return {int(i) for name in names for i in problem.operators[name].writes}

    for i, name in enumerate(node.fast):
        if writes([name]) & writes(node.fast[:i]):
            raise refuse(f"fast operator {name!r} writes a state of an earlier one")
    for name in node.scalar + node.scalar_last:
        if writes([name]) & writes(node.fast):
            raise refuse(f"scalar operator {name!r} writes a state of a fast one")
    if node.scalar_last and writes(node.scalar_last) != writes(node.scalar):
        raise refuse("the scalar_last operators write other states than the scalar ones")
    for entry in node.implicit_after:
        own, followed = writes([entry.operator]), writes([entry.after])
        if not own <= followed:
            raise refuse(f"{entry.operator!r} writes a state that {entry.after!r} does not")
        states = {variable.name for variable in problem.layout.variables}
        for name in entry.reform:
            if name not in states:
                raise _refusal(node, "name_unresolved", f"the problem has no state {name!r}")
            formed = set(problem.layout.positions(name).tolist())
            if not formed <= followed or formed & own:
                raise refuse(
                    f"{name!r} in reform is not a state that {entry.after!r} writes and "
                    f"{entry.operator!r} does not"
                )
    for name in node.stage_map:
        if problem.maps[name].param_writes.size > 0:
            raise refuse(f"stage map {name!r} writes parameters")
    fast = node.fast + node.roles["implicit_after"]
    scalar = node.scalar + node.scalar_last
    for key, readers in (
        ("hold", fast),
        ("lag", fast),
        ("carry", fast),
        ("average", scalar),
        ("step_start", scalar),
    ):
        operators = [problem.operators[name] for name in readers]
        for observed in getattr(node, key):
            if any(observed in observeds_of(operator) for operator in operators):
                continue
            unknown = [o.name for o in operators if not hasattr(o, "observeds")]
            if unknown:
                raise UnsupportedError(
                    f"{key} with operator {unknown[0]!r}, which cannot be given observeds",
                    node.id,
                )
            raise refuse(f"no operator reads the observed {observed!r} of {key}")


def observeds_of(operator: Operator) -> tuple[str, ...]:
    """Return the observeds an operator can be given, none if it is not a `SamplingOperator`."""
    return getattr(operator, "observeds", ())
