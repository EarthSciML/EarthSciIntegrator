# EarthSciIntegrator for Python

The Python runtime of [EarthSciIntegrator](../README.md). It runs the schedule of a plan as compiled
[JAX](https://docs.jax.dev) programs on one device, as [`spec/device.md`](../spec/device.md) describes:
the state stays on the device, and Python acts only at outputs, forcing updates and other stops.

**Status:** under construction. The hand-written toy problems of
[`spec/toy-problems.md`](../spec/toy-problems.md) run under schedules of explicit, Rosenbrock and implicit methods, at
fixed steps or steps they choose from an error estimate, `split_explicit` nodes, and maps. With
`RunOptions(history=True)` a run keeps its tape and its checkpoints. `replay` repeats a run from its tape, and
`Spans` runs any part of it again from a checkpoint.
A construct that is not implemented yet raises `UnsupportedError`, which names it.

## Requirements

Python 3.12 or newer and JAX 0.12.2 or newer. JAX's 64-bit mode must be on, because times, parameters and
error norms are 64-bit. The package checks this and never changes the setting itself:

```sh
export JAX_ENABLE_X64=1
```

## Development

```sh
cd python
python -m pip install -e '.[test,dev]'
JAX_PLATFORMS=cpu python -m pytest -q -n auto
mypy src
ruff check . && ruff format --check .
```

The conformance cases run from anywhere in a checkout of the repository. `check` makes the checks each case
lists, and compares what ran with `tests/conformance_expected.json`:

```sh
python -m earthsci_integrator.conformance run --suite m1 --out DIR
python -m earthsci_integrator.conformance check --suite m1 --out DIR
```

`src/earthsci_integrator/data/` holds copies of the method tables and schemas in `spec/`. After changing one
there, run `tools/sync-package-data.sh` from the repository root.
