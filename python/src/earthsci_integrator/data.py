"""The data that a plan's operators read (spec/operator-interface.md §8.4).

EarthSciAST and EarthSciIO read it, from the sources that the plan's model declares.
"""

import hashlib
import json
import tempfile
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .errors import ConfigError, UnsupportedError
from .problem import DataOptions

if TYPE_CHECKING:
    from .plan import PlanFiles


def constant_data(files: "PlanFiles", options: DataOptions) -> dict[str, np.ndarray]:
    """Return the array of each data-fed parameter of a plan.

    Only data that is the same during the whole run can be read. Raises
    `UnsupportedError`, naming the parameter, for any other.
    """
    declared: Mapping[str, Any] = files.raw.get("forcing", {})
    if not declared:
        return {}
    changing = sorted(name for name, entry in declared.items() if entry["cadence"] != "const")
    if changing:
        raise UnsupportedError(f"data that changes during a run ({', '.join(changing)})")
    if find_spec("earthsciio") is None:
        raise UnsupportedError(
            "reading data without earthsciio: install the 'plan' extra of this package"
        )
    from earthsci_ast import load_path, to_json
    from earthsci_ast.data_sources.esio_provider import providers_from_document

    model = json.loads(to_json(load_path(str(_model_path(files, options)))))
    with tempfile.TemporaryDirectory() as unkept:
        providers = providers_from_document(
            model,
            cache_root=str(options.cache_dir or unkept),
            loaders=sorted({entry["source"] for entry in declared.values()}),
            url_overrides=dict(options.url_overrides),
            window=files.tspan,
        )
        return {name: np.asarray(providers[name].sample(files.tspan[0])) for name in declared}


def _model_path(files: "PlanFiles", options: DataOptions) -> Path:
    """Return the plan's model file, whose hash is the one the plan records."""
    model = files.raw["inputs"]["model"]
    path = options.model or files.directory / model["path"]
    try:
        found = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as error:
        raise ConfigError(
            f"cannot read the model {model['path']!r}, which says where the plan's data is: "
            f"{error.strerror}. Give its path as DataOptions.model"
        ) from error
    if found != model["sha256"]:
        raise ConfigError(f"the model {model['path']!r} has changed since the plan was made")
    return Path(path)
