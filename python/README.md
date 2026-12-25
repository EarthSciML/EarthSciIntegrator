# EarthSciIntegrator for Python

The Python runtime of [EarthSciIntegrator](../README.md). It runs the schedule of a plan as compiled
[JAX](https://docs.jax.dev) programs on one device, as [`spec/device.md`](../spec/device.md) describes:
the state stays on the device, and Python acts only at outputs, forcing updates and other stops.

**Status:** under construction. The interfaces are in place. Loading plans and running schedules is not
implemented yet and raises `UnsupportedError`.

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

`src/earthsci_integrator/data/` holds copies of the method tables and schemas in `spec/`. After changing one
there, run `tools/sync-package-data.sh` from the repository root.
