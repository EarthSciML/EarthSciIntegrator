"""
    EarthSciIntegrator

Julia implementation of the EarthSciIntegrator spec (`spec/` at the repository
root).

M1: the operator interface (spec/operator-interface.md), the six
hand-written toy problems (spec/toy-problems.md), the coefficient tables
(spec/tableaus), every v1 method family (explicit Runge–Kutta, Rosenbrock,
SDIRK and ESDIRK, IMEX Euler and the θ-method) with the Newton iteration and
the controllers (spec/methods.md §3–§12), `dense_lu` and batched `block_lu`
linear solves, the schedule interpreter for `leaf`, `sequence`, `strang`,
`subcycle` and `map`, the tape with replay and checkpoints (spec/tape.md),
functionals at the final time, at output times and integrated over time
(single-leaf schedules), and the discrete adjoint of all of these
(spec/adjoint.md §4.1–§4.5, §5, §6).

M2: the planner (spec/plan.md). [`plan`](@ref) reads and flattens the model
with EarthSciAST and runs the passes: terms, owners and selection, locality
from EarthSciASTDiff's bands, DOF sets, structure, the resolved schedule,
time, step, partition, precision, the checkpoint placeholder, stiffness and
strategies, the derived documents and validation; [`write_plan`](@ref)
writes the plan directory. What needs EarthSciASTDiff goes through the
[`PlanBackend`](@ref) interface, whose production form is
[`DiffBackend`](@ref). [`build_plan_run`](@ref) executes a plan: it builds
each operator the schedule names from its derived documents with
EarthSciAST's reentrant `rhs_program` (spec/operator-interface.md §8) and
runs the resolved schedule.
"""
module EarthSciIntegrator

using JSON
using LinearAlgebra: dot
using DataStructures: SortedDict
using OrderedCollections: OrderedDict
using Serialization: serialize, deserialize
using SHA: sha256
import TOML
import EarthSciAST
import EarthSciASTDiff
import ForwardDiff
# EarthSciAST's providers from an esm document (`providers_from_document`, its
# EarthSciIO extension) are what a plan that reads data runs on
# (spec/operator-interface.md §8.4.2).
import Blosc
import EarthSciIO
# DiffEqCallbacks and SciMLBase are loaded so that EarthSciAST's data-refresh
# extension (EarthSciASTCallbacksExt) is active in every session: building a
# model with its data providers, as the runtime does for an initial state that
# reads data (spec/operator-interface.md §8.4.5), needs it. SciMLBase also gives
# `odefunction` its method (src/odefunction.jl).
import DiffEqCallbacks
import SciMLBase
using EarthSciAST: ASTExpr, NumExpr, IntExpr, VarExpr, OpExpr, Equation, TermOrigin, Contribution

"""Version of the integrator spec (the run config's `esm_integrator` key) this package implements."""
const SPEC_VERSION = v"0.1.0"

"""The version of a run config with `lifts` and of a plan of a recorded lift (spec/run-config.md §7.7, spec/plan.md §7.8)."""
const LIFTS_VERSION = v"0.2.0"

"""
    UnsupportedError(msg)

Raised when a run config asks for something this implementation does not
support yet (spec/run-config.md §8 rule 16): a method family not implemented
in this stage, a combinator not yet interpreted, and the like.
"""
struct UnsupportedError <: Exception
    msg::String
end
Base.showerror(io::IO, e::UnsupportedError) = print(io, "UnsupportedError: ", e.msg)

"""
    ConfigError(msg)

Raised when a run config is invalid for a reason the schema cannot check
(spec/run-config.md §8).
"""
struct ConfigError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ConfigError) = print(io, "ConfigError: ", e.msg)

"""
    ReplayMismatchError(msg)

Raised when a tape does not fit the run it is replayed for (spec/tape.md §3):
a record missing or of the wrong kind, an interval other than the one the
schedule gives the invocation, a map decision that flips, or clips outside the
leaf's steps or its clip domain.
"""
struct ReplayMismatchError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ReplayMismatchError) = print(io, "ReplayMismatchError: ", e.msg)

include("operators.jl")
include("toys.jl")
include("tableaus.jl")
include("control.jl")
include("kept_steps.jl")
include("erk.jl")
include("static_block.jl")
include("linsolve.jl")
include("sparse_block.jl")
include("rosenbrock.jl")
include("sdirk.jl")
include("schedule.jl")
include("named_abstol.jl")
include("profile.jl")
include("parameter_scope.jl")
include("switching.jl")
include("tape.jl")
include("leaf.jl")
include("output.jl")
include("kept_chord.jl")
include("interpreter.jl")
include("adjoint.jl")
include("results.jl")

# The planner (spec/plan.md). What needs EarthSciASTDiff goes through
# `PlanBackend` (planner/bands.jl), implemented by `DiffBackend`
# (planner/backend.jl).
include("planner/jcs.jl")
include("planner/refusal.jl")
include("planner/schema.jl")
include("planner/bands.jl")
include("planner/inputs.jl")
include("planner/operator_refs.jl")
include("planner/model.jl")
include("planner/terms.jl")
include("planner/passes.jl")
include("planner/dofsets.jl")
include("planner/derived.jl")
include("planner/forcing_box.jl")
include("planner/algebraic.jl")
include("planner/evaluate.jl")
include("planner/backend.jl")
include("planner/sumcheck.jl")
include("planner/time.jl")
include("planner/output.jl")
include("planner/schedule_plan.jl")
include("planner/groups.jl")
include("planner/abstol.jl")
include("planner/held.jl")
include("planner/locate.jl")
include("planner/outputs.jl")
include("planner/settings.jl")
include("planner/build_time.jl")
include("planner/kept.jl")
include("planner/invariant.jl")
include("planner/handed.jl")
include("planner/instances.jl")
include("planner/planner.jl")
include("planner/cache.jl")

# Executing a plan (spec/operator-interface.md §8): operators built from the
# plan's derived documents, run by the schedule interpreter above.
include("pass_switches.jl")
include("forcing_runtime.jl")
include("plan_runtime.jl")
include("forcing_adjoint.jl")
include("initial_condition.jl")
include("sensitivities.jl")
include("split_explicit.jl")
include("scope.jl")
include("algebraic_runtime.jl")
include("trials.jl")
include("group_runtime.jl")
include("group_lanes.jl")
include("group_trials.jl")
include("handed_runtime.jl")
include("serve.jl")

"""
    odefunction(ops::OperatorSum; inplace=true)
    odefunction(leaf::LeafNode; inplace=true)

The sum of a leaf's operators as a `SciMLBase.ODEFunction`. The adapter
supplies `jac` and `tgrad`, and in-place `vjp` and `jvp`, when the operators
provide the corresponding derivatives (operator-interface.md §5, D33).
"""
function odefunction end

include("odefunction.jl")

export SPEC_VERSION, UnsupportedError, ConfigError, ReplayMismatchError
export rhs!, jvp_u!, vjp_u!, vjp_p!, jac!, ft!, hess_u!, hess_p!, ft_vjp_u!, ft_vjp_p!
export apply!, map_vjp!, map_jvp!
export toy_problem, TABLEAUS, build_run, forward!, replay, gradient, sensitivities, Sensitivities, odefunction
export plan_problem, build_plan_run, PlannedOperator, serve_plan, pass_summary, pass_builds, PassSummary
export plan, plan_into, plan_dict, plan_json, write_plan, PlannerRefusal, PlannerStageError, PlanBackend, PendingBackend, DiffBackend, BandEntry, jcs
export observed_document, ObservedDocument, observed_values, observed_names
export profile_enable!, profile_enabled, profile_reset!, profile_report, profile_table, profile_write_json
export check_parameter_scopes!

# The checking mode of parameter scopes (D261), switched on at load by the
# environment variable `ESI_CHECK_PARAMETER_SCOPES`.
function __init__()
    haskey(ENV, "ESI_CHECK_PARAMETER_SCOPES") && check_parameter_scopes!(true)
    return nothing
end

end
