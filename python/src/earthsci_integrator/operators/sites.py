"""The comparisons at which a right-hand side switches, and the documents that hold them.

An `ifelse` whose condition compares values that change along a trajectory makes a right-hand
side discontinuous (spec/methods.md §16). `discover` finds these comparisons in an operator's
right-hand-side document. `with_shifts` rewrites a document so that each of them can be held on
one side, and `switching_document` makes the one that evaluates what they compare.
"""

import copy
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import Any, NamedTuple

from ..errors import ConfigError

COMPONENT = "SwitchingEval"
"""The component with the states that a rewritten document has besides its own."""

_COMPARISONS = frozenset({"<", "<=", ">", ">="})
_CONNECTIVES = frozenset({"and", "or", "not"})
_SCALAR_OPERATORS = (
    _COMPARISONS
    | _CONNECTIVES
    | frozenset(
        "+ - * / ^ exp log log10 sqrt abs min max sin cos tan asin acos atan atan2 sinh cosh "
        "tanh sign floor ceil ifelse".split()
    )
)

type Expression = Any
"""An expression as parsed from JSON."""
type Path = tuple[str | int, ...]
"""The keys and indices that lead to a part of a document."""


class _Cells(NamedTuple):
    """The indices of a `faq` that maps cells to cells."""

    names: tuple[str, ...]
    first: tuple[int, ...]
    last: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class Site:
    """A comparison `left OP right`, with one surface per cell where `left - right` is 0."""

    left: Expression
    right: Expression
    zero_side: int
    """The side the comparison takes where its operands are equal: -1 for the value it has
    where `left < right`, and 1 for the other."""
    state_free: bool
    """Whether neither operand reads a state, directly or through observeds."""
    indices: tuple[str, ...]
    """The `faq` indices that its operands read, in the `faq`'s output order."""
    first: tuple[int, ...]
    """The start of the range of each."""
    shape: tuple[int, ...]
    """The extents of its cells, none for a scalar site."""
    index_sets: tuple[str, ...]
    """The shape of the arrays that it compares without indices, if it does."""
    key: str
    """Its operands per cell, with the index names numbered in order of first appearance."""
    numbered: tuple[str, ...]
    """The index names by these numbers."""
    flipped_key: str
    """The key of the same comparison with its operands exchanged."""
    flipped_numbered: tuple[str, ...]

    @property
    def cells(self) -> int:
        return prod(self.shape)

    @property
    def is_elementwise(self) -> bool:
        """Whether it compares whole arrays, written without indices."""
        return bool(self.index_sets)

    def describe(self, cell: int) -> str:
        """Return the comparison as text, with the subscripts of one of its cells."""
        text = f"{_text(self.left)} against {_text(self.right)}"
        if not self.shape:
            return text
        subscripts = []
        for extent in self.shape:
            cell, subscript = divmod(cell, extent)
            subscripts.append(str(subscript + 1))
        return f"{text} at ({', '.join(subscripts)})"


def zero_side(comparison: str) -> int:
    """Return the side that `left comparison right` takes where the operands are equal."""
    return -1 if comparison in (">", "<=") else 1


def shift_name(number: int) -> str:
    """Return the state that shifts the comparisons of the site with this number."""
    return f"{COMPONENT}.shift_{number + 1}"


def function_name(number: int) -> str:
    """Return the state whose derivative is the switching function of a site."""
    return f"{COMPONENT}.g_{number + 1}"


# Finding the sites


class _Names:
    """What a document says of its variables, each by its full name."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.sizes = {
            name: entry["size"]
            for name, entry in (document.get("index_sets") or {}).items()
            if _is_count(entry.get("size"))
        }
        self.shapes: dict[str, tuple[str, ...]] = {}
        self.states: set[str] = set()
        self.observeds: dict[str, Expression] = {}
        undefined = set()
        for component, model in document["models"].items():
            for name, variable in model.get("variables", {}).items():
                full = f"{component}.{name}"
                shape = variable.get("shape") or ()
                self.shapes[full] = tuple(each for each in shape if isinstance(each, str))
                if variable.get("type") != "parameter":
                    undefined.add(full)
            for equation in model.get("equations", ()):
                left = equation["lhs"]
                if isinstance(left, str):
                    self.observeds[left] = equation["rhs"]
                elif _operator(left) == "D" and isinstance(left["args"][0], str):
                    self.states.add(left["args"][0])
        undefined -= self.states | self.observeds.keys()
        self.unbound = undefined
        """The unknowns without an equation, whose values come from outside."""
        self._scalar: dict[str, bool] = {}
        self._varies: dict[str, bool] = {}
        self._reads_state: dict[str, bool] = {}
        self._reads: dict[str, dict[str, bool]] = {}

    def _any(
        self, expression: Expression, holds: Callable[[str], bool], known: dict[str, bool]
    ) -> bool:
        """Whether something holds for a name in an expression or in the observeds it reads."""
        if isinstance(expression, str):
            if holds(expression):
                return True
            if expression not in self.observeds:
                return False
            if expression not in known:
                known[expression] = False  # an observed adds nothing to its own definition
                known[expression] = self._any(self.observeds[expression], holds, known)
            return known[expression]
        parts: Iterable[Any] = ()
        if isinstance(expression, Mapping):
            parts = expression.values()
        elif isinstance(expression, list):
            parts = expression
        return any(self._any(part, holds, known) for part in parts)

    def varies(self, expression: Expression) -> bool:
        """Whether a value can change along a trajectory."""
        return self._any(expression, lambda name: name == "t" or name in self.states, self._varies)

    def reads(self, expression: Expression, variable: str) -> bool:
        """Whether an expression reads a variable that no equation defines."""
        known = self._reads.setdefault(variable, {})
        return self._any(expression, lambda name: name == variable, known)

    def reads_state(self, expression: Expression) -> bool:
        return self._any(
            expression,
            lambda name: name in self.states or name in self.unbound,
            self._reads_state,
        )

    def is_scalar(self, expression: Expression, indices: Sequence[str] = ()) -> bool:
        """Whether an expression is one number, for each cell of a `faq` over `indices`."""
        if isinstance(expression, str):
            if expression == "t" or expression in indices:
                return True
            if self.shapes.get(expression, ("unknown",)):
                return False
            if expression not in self.observeds:
                return True
            if expression not in self._scalar:
                self._scalar[expression] = False
                self._scalar[expression] = self.is_scalar(self.observeds[expression])
            return self._scalar[expression]
        if not isinstance(expression, Mapping):
            return isinstance(expression, int | float) and not isinstance(expression, bool)
        if not _is_plain(expression):
            return False
        arguments = expression["args"]
        if expression["op"] == "index" and indices:
            array, *places = arguments or [None]
            return (
                isinstance(array, str)
                and len(self.shapes.get(array, ())) == len(places) > 0
                and all(_is_count(place) or place in indices for place in places)
            )
        return expression["op"] in _SCALAR_OPERATORS and all(
            self.is_scalar(argument, indices) for argument in arguments
        )

    def shape_of(self, expression: Expression) -> tuple[str, ...] | None:
        """Return the one shape of the arrays that an expression combines element by element.

        It is empty for a scalar, and `None` for any other expression.
        """
        if self.is_scalar(expression):
            return ()
        if isinstance(expression, str):
            return self.shapes.get(expression) or None
        if not _is_plain(expression) or expression["op"] not in _SCALAR_OPERATORS:
            return None
        return _common([self.shape_of(argument) for argument in expression["args"]])

    def cells(
        self, faq: Mapping[str, Any], offsets: bool, reductions: bool = False
    ) -> _Cells | None:
        """Return the indices of a `faq` that maps cells to cells, and `None` for another.

        Its ranges start at 1, or with `offsets` anywhere above it too. With `reductions` any
        `faq` will do, and the indices that it sums over are among those returned.
        """
        ranges, names = faq.get("ranges"), faq.get("output_idx")
        if reductions:
            if not isinstance(ranges, Mapping) or not ranges:
                return None
            names = sorted(ranges)
        elif (
            not faq.keys() <= {"op", "args", "output_idx", "ranges", "expr"}
            or faq.get("args")
            or not isinstance(ranges, Mapping)
            or not isinstance(names, list)
            or not names
            or set(names) != ranges.keys()
            or len(names) != len(ranges)
        ):
            return None
        first, last = [], []
        for name in names:
            match ranges[name]:
                case [start, end] if _is_count(start) and _is_count(end):
                    if start != 1 and not (offsets and 1 <= start <= end):
                        return None
                    first.append(start)
                    last.append(end)
                case {"from": str(index_set)} if index_set in self.sizes:
                    first.append(1)
                    last.append(self.sizes[index_set])
                case _:
                    return None
        return _Cells(tuple(names), tuple(first), tuple(last))

    def site(
        self, comparison: str, left: Expression, right: Expression, cells: _Cells | None
    ) -> Site | None:
        """Return the site of a comparison, or `None` if it is none."""
        if not self.varies(left) and not self.varies(right):
            return None

        def made(
            per_cell: Sequence[Expression],
            numbering: Sequence[str],
            **where: tuple[Any, ...],
        ) -> Site:
            key, numbered = _key(per_cell, numbering)
            flipped, flipped_numbered = _key(per_cell[::-1], numbering)
            return Site(
                left=left,
                right=right,
                zero_side=zero_side(comparison),
                state_free=not self.reads_state(left) and not self.reads_state(right),
                indices=where.get("indices", ()),
                first=where.get("first", ()),
                shape=where.get("shape", ()),
                index_sets=where.get("index_sets", ()),
                key=key,
                numbered=numbered,
                flipped_key=flipped,
                flipped_numbered=flipped_numbered,
            )

        if self.is_scalar(left) and self.is_scalar(right):
            return made((left, right), ())
        if cells is not None:
            if not (self.is_scalar(left, cells.names) and self.is_scalar(right, cells.names)):
                return None
            read = set(_key((left, right), cells.names)[1])
            kept = [place for place, name in enumerate(cells.names) if name in read]
            return made(
                (left, right),
                cells.names,
                indices=tuple(cells.names[place] for place in kept),
                first=tuple(cells.first[place] for place in kept),
                shape=tuple(cells.last[place] for place in kept),
            )
        index_sets = _common([self.shape_of(left), self.shape_of(right)])
        if not index_sets or not all(name in self.sizes for name in index_sets):
            return None
        names = _elementwise_indices(len(index_sets))
        return made(
            (self.at_cell(left, index_sets, names), self.at_cell(right, index_sets, names)),
            names,
            first=(1,) * len(index_sets),
            shape=tuple(self.sizes[name] for name in index_sets),
            index_sets=index_sets,
        )

    def at_cell(
        self, expression: Expression, index_sets: tuple[str, ...], indices: Sequence[str]
    ) -> Expression:
        """Return an expression with every array of a shape read at `indices`."""
        if isinstance(expression, str) and self.shapes.get(expression) == index_sets:
            return {"op": "index", "args": [expression, *indices]}
        if isinstance(expression, Mapping) and "args" in expression:
            arguments = [self.at_cell(each, index_sets, indices) for each in expression["args"]]
            return {**expression, "args": arguments}
        return expression


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _operator(expression: Expression) -> str | None:
    return expression.get("op") if isinstance(expression, Mapping) else None


def _inside(outer: _Cells | None, own: _Cells) -> _Cells:
    """Return the indices of a `faq` with those of the one around it."""
    if outer is None:
        return own
    more = [place for place, name in enumerate(outer.names) if name not in own.names]
    return _Cells(
        own.names + tuple(outer.names[place] for place in more),
        own.first + tuple(outer.first[place] for place in more),
        own.last + tuple(outer.last[place] for place in more),
    )


def _is_plain(expression: Expression) -> bool:
    """Whether an expression is an operator applied to arguments, and nothing else."""
    return isinstance(expression, Mapping) and expression.keys() == {"op", "args"}


def _common(shapes: Iterable[tuple[str, ...] | None]) -> tuple[str, ...] | None:
    """Return the shape of what combines arrays of `shapes` element by element."""
    found = set(shapes)
    arrays = found - {()}
    if None in found or len(arrays) > 1:
        return None
    return arrays.pop() if arrays else ()


def _elementwise_indices(rank: int) -> list[str]:
    return [f"switching_i{number + 1}" for number in range(rank)]


def _key(operands: Sequence[Expression], indices: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """Return a comparison's key, and the names of `indices` that it numbers, in order."""
    numbers: dict[str, int] = {}

    def numbered(expression: Expression) -> Expression:
        if isinstance(expression, str) and expression in indices:
            return f"#{numbers.setdefault(expression, len(numbers) + 1)}"
        if isinstance(expression, Mapping) and isinstance(expression.get("args"), list):
            return {**expression, "args": [numbered(each) for each in expression["args"]]}
        return expression

    named = [numbered(operand) for operand in operands]
    return json.dumps(named, sort_keys=True, separators=(",", ":")), tuple(numbers)


def _text(expression: Expression, most: int = 60) -> str:
    """Return an expression as short text."""
    if isinstance(expression, Mapping) and isinstance(expression.get("args"), list):
        arguments = ", ".join(_text(argument) for argument in expression["args"])
        text = f"{expression.get('op')}({arguments})"
    else:
        text = str(expression)
    return text if len(text) <= most else text[: most - 3] + "..."


def _comparisons(
    document: Mapping[str, Any], offsets: bool = False, reductions: bool = False
) -> Iterator[tuple[Path, Site]]:
    """Yield each comparison that is a cell of a site, in the document's order, with its path.

    With `reductions` those inside a sum over cells are among them.
    """
    names = _Names(document)

    def in_condition(
        condition: Expression, path: Path, cells: _Cells | None
    ) -> Iterator[tuple[Path, Site]]:
        operator = _operator(condition)
        if operator in _COMPARISONS and len(condition["args"]) == 2:
            left, right = condition["args"]
            site = names.site(str(operator), left, right, cells)
            if site is not None:
                yield path, site
        elif operator in _CONNECTIVES:
            for number, argument in enumerate(condition["args"]):
                yield from in_condition(argument, (*path, "args", number), cells)

    def within(
        expression: Expression, path: Path, cells: _Cells | None
    ) -> Iterator[tuple[Path, Site]]:
        operator = _operator(expression)
        if operator == "makearray" and cells is None:
            for number, value in enumerate(expression.get("values", ())):
                yield from within(value, (*path, "values", number), None)
        elif operator == "faq" and (cells is None or reductions):
            own = names.cells(expression, offsets, reductions)
            if own is not None:
                yield from within(expression["expr"], (*path, "expr"), _inside(cells, own))
        elif operator in _SCALAR_OPERATORS:
            arguments = expression.get("args", ())
            for number, argument in enumerate(arguments):
                condition = operator == "ifelse" and len(arguments) == 3 and number == 0
                visit = in_condition if condition else within
                yield from visit(argument, (*path, "args", number), cells)

    # Python orders strings by code point.
    for component in sorted(document["models"]):
        equations = document["models"][component].get("equations", ())
        for number, equation in enumerate(equations):
            path = ("models", component, "equations", number, "rhs")
            yield from within(equation["rhs"], path, None)


def independent_cells(document: Mapping[str, Any], site: Site) -> bool:
    """Prove that all equations act pointwise on the same grid as a single array site."""
    if site.cells <= 1:
        return False
    names = _Names(document)

    def aligned(expression: Expression, indices: tuple[str, ...] = ()) -> bool:
        if not isinstance(expression, Mapping):
            return True
        if _operator(expression) == "index":
            array, *places = expression["args"]
            return bool(indices) and isinstance(array, str) and places == list(indices)
        if _operator(expression) == "faq" and not indices:
            cells = names.cells(expression, offsets=False)
            return bool(
                cells and cells.last == site.shape and aligned(expression["expr"], cells.names)
            )
        return (
            _is_plain(expression)
            and expression["op"] in _SCALAR_OPERATORS
            and all(aligned(argument, indices) for argument in expression["args"])
        )

    for model in document["models"].values():
        for equation in model.get("equations", ()):
            lhs = equation["lhs"]
            if _operator(lhs) == "D":
                lhs = lhs["args"][0]
            rhs = equation["rhs"]
            if _operator(rhs) == "makearray":
                if rhs.get("regions") != _region(site.shape) or len(rhs["values"]) != 1:
                    return False
                rhs = rhs["values"][0]
            if not isinstance(lhs, str) or not aligned(rhs):
                return False
            shape = tuple(names.sizes.get(dim) for dim in names.shapes.get(lhs, ()))
            if shape != site.shape:
                return False
    return True


def discover(document: Mapping[str, Any]) -> list[Site]:
    """Return the sites of a right-hand-side document, each once, in order of appearance."""
    found = Sites()
    for _, site in _comparisons(document):
        found.number(site)
    return found.sites


class _Found(NamedTuple):
    """The site that a comparison belongs to."""

    number: int
    flipped: bool
    """Whether the comparison has the site's operands exchanged."""
    indices: tuple[str, ...] | None
    """The comparison's own names for the site's dimensions, or `None` if it has none."""


@dataclass(frozen=True, eq=False)
class Sites:
    """The sites of a plan, numbered in the order they are met."""

    sites: list[Site] = field(default_factory=list)
    _by_key: dict[str, list[tuple[int, bool]]] = field(default_factory=dict)

    def find(self, comparison: Site) -> _Found | None:
        """Return the first site that has the cells of a comparison among its own."""
        for number, flipped in self._by_key.get(comparison.key, ()):
            site = self.sites[number]
            if not site.shape:
                return _Found(number, flipped, None)
            if comparison.is_elementwise:
                if comparison.index_sets == site.index_sets:
                    return _Found(number, flipped, None)
                continue
            own = site.flipped_numbered if flipped else site.numbered
            dimensions = site.indices or _elementwise_indices(len(site.shape))
            names = tuple(comparison.numbered[own.index(name)] for name in dimensions)
            places = [comparison.indices.index(name) for name in names]
            if all(
                comparison.first[place] >= 1 and comparison.shape[place] <= extent
                for place, extent in zip(places, site.shape, strict=True)
            ):
                return _Found(number, flipped, names)
        return None

    def number(self, comparison: Site) -> int:
        """Return the number of a comparison's site, which is a new one if none has it."""
        found = self.find(comparison)
        if found is not None:
            return found.number
        number = len(self.sites)
        self.sites.append(comparison)
        self._by_key.setdefault(comparison.key, []).append((number, False))
        self._by_key.setdefault(comparison.flipped_key, []).append((number, True))
        return number

    def slots(self) -> list[int]:
        """Return the number of surfaces before each site, and that of all of them."""
        first = [0]
        for site in self.sites:
            first.append(first[-1] + site.cells)
        return first


# Rewriting documents


def with_shifts(
    document: Mapping[str, Any], sites: Sites, own: Sequence[int], *, reductions: bool = False
) -> dict[str, Any] | None:
    """Return a document whose comparisons are shifted by states, one for each of its sites.

    `own` holds the numbers of the sites of the operator. A shift adds to the second operand of
    its site, so 0 leaves a comparison as it is written, infinity holds it on the side where
    the first operand is less, and minus infinity on the other. With `reductions` this is done
    inside sums over cells too, which the products of an adjoint have. Returns `None` for a
    document that has none of the comparisons.
    """
    shifted = copy.deepcopy(dict(document))
    used = False
    for path, comparison in _comparisons(document, True, reductions):
        found = sites.find(comparison)
        if found is None or found.number not in own:
            continue
        used = True
        shift: Expression = shift_name(found.number)
        if found.indices is not None:
            shift = {"op": "index", "args": [shift, *found.indices]}
        node: Any = shifted
        for step in path:
            node = node[step]
        node["args"][1] = {"op": "-" if found.flipped else "+", "args": [node["args"][1], shift]}
    if not used:
        return None
    zero = {number: _zeros(sites.sites[number].shape) for number in own}
    return _with_component(shifted, sites, "shift", zero)


def read_by_sites(
    document: Mapping[str, Any], sites: Sites, own: Sequence[int], candidates: Sequence[str]
) -> list[int]:
    """Return which of `candidates`, by their places, the operands of some sites read."""
    names = _Names(document)
    operands = [
        side for number in own for side in (sites.sites[number].left, sites.sites[number].right)
    ]
    return [
        place
        for place, name in enumerate(candidates)
        if any(names.reads(operand, name) for operand in operands)
    ]


def switching_document(
    document: Mapping[str, Any], sites: Sites, own: Sequence[int]
) -> dict[str, Any]:
    """Return the document that evaluates the switching functions of some sites.

    It is the right-hand-side document with the derivative of each state 0, and for each site
    a state whose derivative is the difference of its operands.
    """
    names = _Names(document)
    made = copy.deepcopy(dict(document))
    for model in made["models"].values():
        for equation in model.get("equations", ()):
            if _operator(equation["lhs"]) == "D":
                shape = names.shapes.get(equation["lhs"]["args"][0], ())
                equation["rhs"] = _zeros([names.sizes[name] for name in shape])
    functions = {}
    for number in own:
        site = sites.sites[number]
        difference: Expression = {"op": "-", "args": [site.left, site.right]}
        indices: Sequence[str] = site.indices
        if site.is_elementwise:
            indices = _elementwise_indices(len(site.shape))
            difference = names.at_cell(difference, site.index_sets, indices)
        functions[number] = _over_cells(difference, indices, site.shape)
    return _with_component(made, sites, "g", functions)


def _region(shape: Sequence[int]) -> list[Any]:
    return [[[1, extent] for extent in shape]]


def _zeros(shape: Sequence[int]) -> Expression:
    if not shape:
        return 0.0
    return {"op": "makearray", "args": [], "regions": _region(shape), "values": [0.0]}


def _over_cells(expression: Expression, indices: Sequence[str], shape: Sequence[int]) -> Expression:
    if not shape:
        return expression
    faq = {
        "op": "faq",
        "args": [],
        "output_idx": list(indices),
        "ranges": {name: [1, extent] for name, extent in zip(indices, shape, strict=True)},
        "expr": expression,
    }
    return {"op": "makearray", "args": [], "regions": _region(shape), "values": [faq]}


def _with_component(
    document: dict[str, Any], sites: Sites, name: str, rates: Mapping[int, Expression]
) -> dict[str, Any]:
    """Return the document with a state for each site in `rates`, which has its derivative."""
    if COMPONENT in document["models"]:
        raise ConfigError(f"a derived document already has a component {COMPONENT!r}")
    index_sets = dict(document.get("index_sets") or {})
    variables, equations = {}, []
    for number, rate in rates.items():
        site = sites.sites[number]
        variable: dict[str, Any] = {"type": "unknown", "default": 0.0}
        shape = list(site.index_sets)
        if not site.is_elementwise:
            for dimension, extent in enumerate(site.shape):
                shape.append(f"switching_{number + 1}_{dimension + 1}")
                if shape[-1] in index_sets:
                    raise ConfigError(f"a derived document already has {shape[-1]!r}")
                index_sets[shape[-1]] = {"kind": "interval", "size": extent}
        if shape:
            variable["shape"] = shape
        own = f"{name}_{number + 1}"
        variables[own] = variable
        equations.append({"lhs": {"op": "D", "args": [own], "wrt": "t"}, "rhs": rate})
    document["models"][COMPONENT] = {"variables": variables, "equations": equations}
    if index_sets:
        document["index_sets"] = index_sets
    return document
