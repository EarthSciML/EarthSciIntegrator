# EarthSciIntegrator for Python

The Python runtime of [EarthSciIntegrator](../README.md). It runs the schedule of a plan as compiled
[JAX](https://docs.jax.dev) programs on one device, as [`spec/device.md`](../spec/device.md) describes:
the state stays on the device, and Python acts only at outputs, forcing updates and other stops.

**Status:** under construction. The hand-written toy problems of [`spec/toy-problems.md`](../spec/toy-problems.md) run
under schedules of explicit, Rosenbrock and implicit methods, at fixed steps or steps they choose from an error
estimate, `split_explicit`, `subcycle`, `every`, `solve` and `coupled` nodes, step limits, frozen operators and maps.
So do plans of the same constructs, whose data may change during the run. Running a plan needs the `plan` extra:
EarthSciAST, whose `jax` compiler builds the operators from the plan's documents, EarthSciIO, which reads the data and
writes the output streams, and MessagePack, for restart files. With `RunOptions(history=True)` a run keeps its tape
and its checkpoints. `replay` repeats a run from its tape, and `Spans` runs any part of it again from a checkpoint.
`gradient` returns the derivative of the functional that the run configuration's `adjoint` names, by the discrete
adjoint, for schedules of every one-step method and for `sequence`, `strang`, `solve` and `coupled` nodes, for
`subcycle` nodes with a fixed count or whose limits choose it, and for maps over the hand-written operators. Steps that
limits chose, clips at a fixed step, parameters that `bind_dt` sets and located switching surfaces are held as the run
recorded them. The derivatives of a plan's operators come from the documents that the planner derived, never from JAX.
They can be with respect to the initial state, the parameters, whole array parameters (`fields:`) and the records of
data (`forcing:`), which `adjoint.output` has written to Zarr stores, and they include what acts through the equations
of the initial state. A plan without output streams does not keep the `adjoint` it was made with, so
`load_plan(directory, adjoint=...)` takes it. Without a gradient are `every` and `split_explicit` nodes, a subcycle
with `tolerance` or `group`, a solve by `relax`, a step that slides along a switching surface, `frozen` operators,
`uses_increment`, observeds that are held, kept or handed on, maps of plans and maps that set parameters.

A `coupled` node without algebraic operators is a leaf. One with them integrates an index-1 system, and solves for
its unknowns at the start of each of its invocations. No `coupled` node takes `frozen` operators yet, and one with
algebraic operators needs `step.dt` or `step.limits`. It has no gradient if `initialize` recovers with `scale_param`.
With a Rosenbrock method the gradient also needs second derivatives of the residual, which a plan does not hold: such
a plan has no gradient by parameters, and one by the initial state only if the residual is linear.

The run of a plan writes the Zarr streams of `output.sinks` and the files of `restart`, and `restart.from` resumes it.
A restart file is read by the runtime that wrote it, and needs `step.dt` or `step.limits`. A run with `restart` has no
gradient. If a macro step fails, its state is dropped, but the outputs that it reached stay, both those that the
run reports in memory and the records of streams.

The linear systems of an implicit or Rosenbrock leaf may be solved by `gmres`, with `precond` and `fallback` either
`none` or `bjacobi_ilu0`, and `block_lu` may keep its factors in single precision (`precision.<leaf>.factors: f32`)
and take `refine` sweeps of iterative refinement. Gradients go through both. Only this runtime has these options: the
Julia and Rust runtimes refuse them, and have `gmres` in `solve` nodes alone. Refused by name are the preconditioners
`column_bjacobi` and `asm_lu`, the solvers `bicgstab` and `matrix_free`, `gmres` and factors in f32 in a
`coupled` node, `refine` with factors in f64, factors in f32 with a solver other than `block_lu` or with a classical
Rosenbrock method, such as Rodas4, and every other precision.

The weighted norms of error control, the sums over cells of an integrated functional, and the dot products, norms and
matrix products of `gmres`, in leaves and in `solve` nodes, are summed as balanced trees: adjacent terms are added in
pairs, a last one without a partner is kept, and the sums are added in the same way. The order depends only on the
number of terms (`spec/device.md` §6.1). It is not the order of the Julia and Rust runtimes, whose results agree at a
tolerance.

A `subcycle` with `tolerance.locate` ends its substeps where the regimes that it names switch, and `ForwardRun.locations`
counts what that took. Refused by name are its replay, as in the Julia and Rust runtimes, its gradient and
`reuse_jacobian: "trial"`.

A `subcycle` with `group` advances every group by substeps of its own (`spec/methods.md` §18). The groups are the lanes
of one compiled loop, and a lane whose group has reached the end takes the next group, so the program does not grow
with the groups and nothing goes to the host between stops. `Capacities.lanes` says how many groups are advanced
together: 16 on a CPU and 256 on another device unless it is set. A group's documents are evaluated at its cells with
EarthSciAST's programs for one cell. Where a document has none, it is evaluated over the whole domain, and a
`RuntimeWarning` names it with the reason. Refused by name are the replay and the gradient of such a node, as in the
Julia and Rust runtimes. Refused too is what those runtimes fail at or do differently from each other: a `solve` whose
Jacobian reads frozen observeds of other groups while its residual has a program for one cell, and most located regimes
of which the regime or a switching function does not have each of the group's index sets. Such a regime is supported if
no leaf holds it and it has none of these sets, or if a leaf holds it, no switching function of it has one of them, and
it is not read at every element beside a located regime that no leaf holds.
`underrelax_frozen` of an observed that a Jacobian reads of other groups is not implemented.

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

From the root of the repository, as CI does:

```sh
pip install -e "./python[plan,test,dev]"
cargo build --manifest-path rust/Cargo.toml --locked -p earthsci-integrator-planner --example plan_one
export EARTHSCI_PLANNER=$PWD/rust/target/debug/examples/plan_one
export JAX_PLATFORMS=cpu
(cd python && python -m pytest -q -n auto)
(cd python && mypy src)
ruff check . && ruff format --check .
```

`EARTHSCI_PLANNER` is the example `plan_one` of the Rust planner, which makes the plans. Without the `plan` extra or
the planner, the tests of plans are skipped. CI sets `EARTHSCI_SKIPS_FAIL=1`, which makes a skipped test fail.

The whole suite takes long, so CI divides the test files into parts of about equal duration, one job each. A new file
goes into one of them by itself. To run the first part of six, from `python/`:

```sh
python -m pytest -q -n auto $(python tests/shards.py files 0 6)
```

When the parts have become too unequal, record the durations again with
`python -m pytest -q -n 4 --junitxml=report.xml` and `python tests/shards.py record report.xml`.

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
gradient takes the same gradient of its plan:

```sh
python -m earthsci_integrator.conformance plan --suite m2 --planner $EARTHSCI_PLANNER --plans PLANS
python -m earthsci_integrator.conformance run --suite m2 --plans PLANS --out DIR
python -m earthsci_integrator.conformance check --suite m2 --plans PLANS --out DIR
```

Suite `output` is one plan that writes Zarr streams, in the directory of its plans. The Julia and Rust runtimes
write the same streams, and each compares its own with `tests/conformance/output/expected.json`. It takes the same
three commands as `m2`.

`src/earthsci_integrator/data/` holds copies of the method tables and schemas in `spec/`. After changing one
there, run `tools/sync-package-data.sh` from the repository root.
