# EarthSciIntegrator for Python

The Python runtime of [EarthSciIntegrator](../README.md). It runs the schedule of a plan as compiled
[JAX](https://docs.jax.dev) programs on one device, as [`spec/device.md`](../spec/device.md) describes:
the state stays on the device, and Python acts only at outputs, forcing updates and other stops.

**Status:** under construction. The hand-written toy problems of [`spec/toy-problems.md`](../spec/toy-problems.md) run
under schedules of explicit, Rosenbrock and implicit methods, at fixed steps or steps they choose from an error
estimate, `split_explicit`, `subcycle`, `every` and `solve` nodes, step limits, frozen operators and maps. So do plans
of the same constructs, whose data may change during the run. Running a plan needs the `plan` extra: EarthSciAST,
whose `jax` compiler builds the operators from the plan's documents, EarthSciIO, which reads the data and writes the
output streams, and MessagePack, for restart files. With `RunOptions(history=True)` a run keeps its tape and its
checkpoints. `replay` repeats a run from its tape, and `Spans` runs any part of it again from a checkpoint. `gradient`
returns the derivative of the functional that the run configuration's `adjoint` names, by the discrete adjoint, for
schedules of every one-step method and for `sequence`, `strang` and `subcycle` nodes, and for maps over the
hand-written operators. The derivatives of a plan's operators come from the documents that the planner derived, never
from JAX. A plan without output streams does not keep the `adjoint` it was made with, so `load_plan(directory,
adjoint=...)` takes it. Plans hold no derivatives of maps, by gridded fields or by data yet.

The run of a plan writes the Zarr streams of `output.sinks` and the files of `restart`, and `restart.from` resumes it.
A restart file is read by the runtime that wrote it, and needs `step.dt` or `step.limits`. A run with `restart` has no
gradient. If a macro step fails, its state is dropped, but the outputs that it reached stay, both those that the
run reports in memory and the records of streams.

A construct that is not implemented yet raises `UnsupportedError`, which names it.

## Requirements

Python 3.12 or newer and JAX 0.12.2 or newer. JAX's 64-bit mode must be on, because times, parameters and
error norms are 64-bit. The package checks this and never changes the setting itself:

```sh
export JAX_ENABLE_X64=1
```

## Bits and tolerances

The same compiled program gives the same bits every time, and so does a run resumed from a restart file. Two
different programs of one run, such as the run and its replay, round differently, and agree to the tolerances of
`spec/device.md` §15. `RunOptions(rounding="reproducible")` compiles the steps of a run and of its replay to the
same machine code, so that on the CPU they agree bit for bit too. Loops over small arrays may be slower with
it. It fuses multiplications and additions and orders sums as the default, `"fast"`, does, so it is not the
reference-order configuration of `spec/device.md` §6.3. `ForwardRun.device` and `ForwardRun.rounding` say what a
result was computed with. A restart file records both, and is refused under others.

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

`run --rounding fast` runs the cases with a run's default instead of `reproducible` (see above). The file
`<case>.configuration.jsonl` beside each result says which it was, and on what kind of device.

The result file of a case that asks for a gradient has one, unless the adjoint is not implemented.
`tests/conformance/m1/compare_results.py` compares the files with those of the other implementations.

The cases of suite `m2` run from plans, which the Rust planner makes. One whose case of suite `m1` asks for a
gradient takes the same gradient of its plan. The tests of plans find the planner through
the environment variable `EARTHSCI_PLANNER`, and are skipped without it or without the `plan` extra:

```sh
cargo build --manifest-path rust/Cargo.toml --release -p earthsci-integrator-planner --example plan_one
export EARTHSCI_PLANNER=$PWD/rust/target/release/examples/plan_one
python -m earthsci_integrator.conformance plan --suite m2 --planner $EARTHSCI_PLANNER --plans PLANS
python -m earthsci_integrator.conformance run --suite m2 --plans PLANS --out DIR
python -m earthsci_integrator.conformance check --suite m2 --plans PLANS --out DIR
```

Suite `output` is one plan that writes Zarr streams, in the directory of its plans. The Julia and Rust runtimes
write the same streams, and each compares its own with `tests/conformance/output/expected.json`. It takes the same
three commands as `m2`.

`src/earthsci_integrator/data/` holds copies of the method tables and schemas in `spec/`. After changing one
there, run `tools/sync-package-data.sh` from the repository root.
