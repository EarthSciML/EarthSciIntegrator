# Parameter scopes and the array parameters of a forward run (D261,
# spec/operator-interface.md §8.7).
#
# A document's forcing set holds its array parameters' slots and the kept
# observeds (D218, D250), both functions of the parameter vector `p`. Finding
# the set a call needs used to compare every array parameter of `p`, and every
# parameter the kept document watches, bit for bit on every call. Two rules
# replace most of that work:
#
# - A forward run has an id of its own ([`RunArrays`](@ref)). Within it, every
#   parameter vector holds the run's values of every array parameter that no
#   node changes: a node writes only a parameter it binds (`bind_dt`), sets
#   (a map's parameter target), scales (`scale_param`) or feeds from an
#   increment (`uses_increment`), and only the last can be an array; each of
#   them writes into a new vector. So a value cached within the run, for an
#   array parameter that no increment feeds, is the value of every vector of
#   the run, and is not compared again. Outside a forward run, and for the
#   arrays an increment feeds, the values are compared bit for bit, in place.
# - Each macro step enters a scope of its parameter vector
#   ([`ParamScope`](@ref)). Within it, a call at that very vector (`===`) takes
#   the forcing set built first under the scope for the document and the base
#   forcing set, with no comparison at all.
#
# Both rest on one convention: nothing writes into a parameter vector while a
# run evaluates documents at it. The checking mode ([`check_parameter_scopes!`],
# on in the test suite) verifies it at every lookup that relies on it.

"""
    check_parameter_scopes!(on = true)

Switch the checking mode of parameter scopes (D261) on or off. When on, each
lookup that takes a forcing set, kept values or Jacobian band values without
comparing the parameters (a call at a macro step's scoped vector, or an array
parameter identified by its forward run) verifies that the parameters are, bit
for bit, those the cached values were made from, and throws an `ErrorException`
otherwise. The environment variable `ESI_CHECK_PARAMETER_SCOPES` (any value)
switches it on when the package is loaded. Off, a lookup pays one load of a
flag.
"""
check_parameter_scopes!(on::Bool = true) = (_PARAM_CHECKS[] = on; nothing)
const _PARAM_CHECKS = Ref(false)

const _NEXT_PARAM_ID = Threads.Atomic{UInt64}(0)
_next_param_id() = Threads.atomic_add!(_NEXT_PARAM_ID, UInt64(1)) + UInt64(1)

_bits(x) = reinterpret(UInt64, Float64(x))

"""
    RunArrays

A forward run's identity for its array parameters (D261): an id no other run
has, and the indices of `p` that a node of the run may write and that an
array parameter can take (those an increment feeds, `uses_increment`).
"""
struct RunArrays
    id::UInt64
    # At each index, the last increment-fed index at or before it, or zero.
    last_changeable::Vector{Int}
end

"""Whether the elements `r` of `p` hold, within the run `ra`, the run's values in every vector of it."""
@inline function run_fixed(ra::RunArrays, r::UnitRange{Int})
    ch = ra.last_changeable
    i = min(last(r), length(ch))
    return i < first(r) || ch[i] < first(r)
end

current_run_arrays() = get(task_local_storage(), :esi_run_arrays, nothing)::Union{Nothing, RunArrays}

"""`f()` as the forward run with the array identity `ra`, on this task (and, through [`param_context`](@ref), on the tasks it starts)."""
with_run_arrays(f, ra::Union{Nothing, RunArrays}) = task_local_storage(f, :esi_run_arrays, ra)

"""
    ParamScope

A macro step's parameter vector (D261): the vector, an id no other scope has,
in the checking mode the vector's bits at entry, and the forcing sets the
documents built under the scope. Base sets are keyed by the document's cache
and forcing key, and filled sets by the array inputs and the base set's epoch.
"""
struct ParamScope
    p::Vector{Float64}
    id::UInt64
    bits::Union{Nothing, Vector{UInt64}}
    base_sets::Dict{Tuple{Base.RefValue, NTuple{2, Int}}, EarthSciAST.ForcingSet}
    sets::Dict{Tuple{UInt64, UInt64}, EarthSciAST.ForcingSet}
    lock::ReentrantLock
end

function ParamScope(p::Vector{Float64})
    bits = _PARAM_CHECKS[] ? UInt64[_bits(x) for x in p] : nothing
    return ParamScope(
        p, _next_param_id(), bits, Dict{Tuple{Base.RefValue, NTuple{2, Int}}, EarthSciAST.ForcingSet}(),
        Dict{Tuple{UInt64, UInt64}, EarthSciAST.ForcingSet}(), ReentrantLock()
    )
end

current_param_scope() = get(task_local_storage(), :esi_param_scope, nothing)::Union{Nothing, ParamScope}

"""
`f()` under a scope of the parameter vector `p` (a macro step's, D261); a
vector of another element type (dual numbers) gets none.
"""
with_param_scope(f, p::Vector{Float64}) = task_local_storage(f, :esi_param_scope, ParamScope(p))
with_param_scope(f, p) = task_local_storage(f, :esi_param_scope, nothing)

"""
The calling task's run identity and parameter scope, for a task it starts
([`enter_param_context`](@ref)): the starting task waits for it, so the scope
outlives it.
"""
param_context() = (current_run_arrays(), current_param_scope())

"""`f()` on a started task with the context its starter took ([`param_context`](@ref))."""
enter_param_context(f, (ra, sc)) = with_run_arrays(() -> task_local_storage(f, :esi_param_scope, sc), ra)

"""
The scope of `p`, when a live one holds that very vector, else `nothing`. In
the checking mode, a vector written in place since the scope was entered
throws.
"""
@inline function scope_of(p)
    sc = current_param_scope()
    (sc === nothing || sc.p !== p) && return nothing
    _PARAM_CHECKS[] && _check_scope(sc)
    return sc
end

@noinline function _check_scope(sc::ParamScope)
    bits = sc.bits
    bits === nothing && return nothing
    p = sc.p
    length(p) == length(bits) || error("parameter scope $(sc.id): its vector changed length from $(length(bits)) to $(length(p)) while the scope was live (D261)")
    for i in eachindex(p, bits)
        _bits(p[i]) == bits[i] ||
            error("parameter scope $(sc.id): element $i of its vector was written in place while the scope was live (D261)")
    end
    return nothing
end

"""In the checking mode, throw unless `p[r]` holds `vals` bit for bit (an array identified by its run, D261)."""
@noinline function _check_run_values(vals, p, r, what)
    for (k, i) in enumerate(r)
        _bits(vals[k]) == _bits(p[i]) ||
            error("$what: element $i of the parameter vector differs from the value its forward run gave it (D261)")
    end
    return nothing
end

"""Whether `p[r]` holds `vals` bit for bit."""
@inline function same_bits(vals, p, r::UnitRange{Int})
    length(vals) == length(r) || return false
    @inbounds for (k, i) in enumerate(r)
        _bits(vals[k]) == _bits(p[i]) || return false
    end
    return true
end

"""Enter a scope of the macro step's parameter vector `p` on this task (D261); returns the scope it replaces, for [`leave_step_scope!`](@ref)."""
function enter_step_scope!(p)
    tls = task_local_storage()
    prev = get(tls, :esi_param_scope, nothing)
    tls[:esi_param_scope] = p isa Vector{Float64} ? ParamScope(p) : nothing
    return prev
end

"""Leave the macro step's scope, putting back `prev`."""
function leave_step_scope!(prev)
    task_local_storage()[:esi_param_scope] = prev
    return nothing
end

"""
    StoredArray

An array parameter a loaded plan holds apart from the parameter vector
(spec/operator-interface.md §8.2, D218, D261): its values, column-major,
and their version. The values are never written in place: a set that changes
them bit for bit replaces the vector and raises the version, so a forcing
set's slot may hold the vector itself, and a value found current at a version
is current until the version moves.
"""
mutable struct StoredArray
    values::Vector{Float64}
    version::UInt64
end
StoredArray(values::Vector{Float64}) = StoredArray(values, _next_param_id())

"""
The array parameters a loaded plan holds apart from its parameter vector,
by name: every one a derived document reads, when runs of the loaded plan
may set them (D218), except those an increment feeds or a gradient field
holds, which are in the parameter vector (§8.2).
"""
const ArrayStore = Dict{String, StoredArray}

"""
    set_array!(a::StoredArray, values) -> Bool

Give `a` the values `values` (column-major, of `a`'s length), raising its
version when they differ from its values bit for bit. Returns whether they did.
"""
function set_array!(a::StoredArray, values::AbstractVector{<:Real})
    length(values) == length(a.values) || throw(DimensionMismatch("$(length(values)) values for $(length(a.values)) elements"))
    all(i -> _bits(Float64(values[i])) == _bits(a.values[i]), eachindex(a.values)) && return false
    a.values = collect(Float64, values)
    a.version = _next_param_id()
    return true
end

current_store() = get(task_local_storage(), :esi_array_store, nothing)
