# The authored names of an operator model's intermediates in the run config
# (spec/run-config.md §2.1).

"""The keys of a schedule node whose array is a list of observeds."""
const OBSERVED_LISTS = ("hold", "hold_first", "lag", "carry", "average", "step_start", "freeze", "locate")

"""
    name_instances!(config, instances) -> Dict{String, String}

Put the instances flatten recorded for the authored name of an intermediate
that depends on `_var` (esm-spec §6.4) in its place, in the order of the states,
in every list of observeds of the schedule. An observed stays in a list once. A
name without an instance stays, and is refused as any name the model does not
have. Returned: the entry as written that each entry of a changed list comes
from, by their pointers.
"""
function name_instances!(config::AbstractDict, instances::AbstractDict)
    written = Dict{String, String}()
    haskey(config, "schedule") && _name_instances!(config["schedule"], "/schedule", instances, written)
    return written
end

_name_instances!(_, at, instances, written) = nothing
function _name_instances!(a::AbstractVector, at, instances, written)
    return foreach(((i, x),) -> _name_instances!(x, jptr(at, i - 1), instances, written), enumerate(a))
end
function _name_instances!(o::AbstractDict, at, instances, written)
    for key in collect(keys(o))
        x, here = o[key], jptr(at, key)
        if !(x isa AbstractVector && key in OBSERVED_LISTS)
            _name_instances!(x, here, instances, written)
        elseif any(n -> !isempty(get(instances, n, ())), x)
            named = Any[]
            for (i, name) in enumerate(x)
                of = get(instances, name, String[])
                for n in (isempty(of) ? (name,) : of)
                    n in named && continue
                    written[jptr(here, length(named))] = jptr(here, i - 1)
                    push!(named, n)
                end
            end
            o[key] = named
        end
    end
    return nothing
end

"""`f()`, a refusal at an entry of a changed list being at the entry as written."""
function at_written(f, written::AbstractDict)
    try
        return f()
    catch e
        e isa PlannerRefusal && haskey(written, e.at) || rethrow()
        refuse(e.code, written[e.at], e.msg)
    end
end
