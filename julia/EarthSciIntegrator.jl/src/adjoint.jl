# The reverse pass (spec/adjoint.md §5, §6; architecture §10).
#
# Per macro step in reverse: restore the checkpoint, replay the macro step on
# the tape recording the input state of every leaf and map invocation and the
# start state of every leaf step, then run the adjoints of those invocations in
# reverse execution order: within a leaf invocation the method's adjoint step
# is applied for n = N-1 … 0 (§5.1). The reverse of `sequence`, `strang` and `subcycle` is the
# reverse execution order (§5.2–§5.4); `bind_dt` parameters get no cotangent
# (§5.8).

"""
    leaf_adjoint!(entry, λ, p̄, seeds) -> λ

Reverse one leaf invocation. `seeds` maps output times to `∇φ`; the point
terms at the invocation's interior stops are added, each once, at the state
the forward pass reached it with (the last step that ends at it).
"""
function leaf_adjoint!(entry, λ, p̄, seeds)
    leaf = entry[2]
    any(holds, leaf.ops.ops) &&
        throw(UnsupportedError("adjoint: a leaf has operators with held inputs, whose adjoint is not implemented (spec/plan.md §5.4.1)"))
    leaf.state === nothing && return _leaf_adjoint!(entry, λ, p̄, seeds)
    # A leaf that advances part of the model state is reversed over its own
    # state vector. The states it does not advance are unchanged by it, and
    # (as build_run checks) none of its operators reads them, so their
    # cotangents pass through, with the point terms at its interior stops.
    # Only the seeds at those stops matter (`_leaf_adjoint!` adds no other).
    S = leaf.state
    stops, states = entry[6], entry[7]
    tb = last(stops)
    λo = copy(λ)
    sx = Dict{Float64, Vector{Float64}}()
    for τ in stops
        (τ != tb && haskey(seeds, τ) && any(st -> st[6] == τ, states)) || continue
        sx[τ] = seeds[τ][S.dofs]
        λo .+= seeds[τ]
    end
    λo[S.dofs] = _leaf_adjoint!(entry, λ[S.dofs], p̄, sx)
    return held_cotangent!(λo, leaf, entry[3].dt)
end

"""
The integrand's part over states the leaf does not advance, w·uⱼ·(t₁ − t₀)
per invocation over `span`, adds w·(t₁ − t₀) to their cotangents
(spec/adjoint.md §2.1).
"""
function held_cotangent!(λ, leaf, span)
    ψ = leaf.ψ
    ψ === nothing && return λ
    for j in ψ.held
        λ[j] += ψ.weight * span
    end
    return λ
end

function _leaf_adjoint!(entry, λ, p̄, seeds)
    _, leaf, _, _, _, stops, states = entry
    tb = last(stops)
    seeded = Set{Float64}()
    while !isempty(states)
        # Taken off the list, so that what the step kept is freed after it.
        u, t, h, pp, mask, tnew, tk1, kept = pop!(states)
        # The first step met in reverse that ends at an interior output time
        # is the last forward step to it; a later zero-length step at that
        # stop (methods.md §10) does not add the point term again.
        if tnew != tb && haskey(seeds, tnew) && !(tnew in seeded)
            λ = λ .+ seeds[tnew]
            push!(seeded, tnew)
        end
        ts = next_stop(stops, t)
        _, isstop = stop_rule(t, h, ts)
        # The step evaluates with its recorded shifts, which receive no cotangent.
        λ, pc = with_step_params(pp) do q
            leaf_step_adjoint(leaf, u, q, t, h, mask, λ, isstop && h < eps(abs(t)), tk1; np = length(p̄), kept)
        end
        p̄ .+= pc
    end
    return λ
end

"""
Reverse one `solve` invocation (spec/adjoint.md §4.6) or one index-1 DAE's
consistent initialization (§5.10), recorded on the replay.
"""
function algebraic_adjoint!(run, entry, λ, p̄)
    if entry[1] === :solve
        _, node, rec, uin, p, t = entry
        held, up = held_set(node.info, rec.active)
        pp, s = recorded_scaling(node.method, rec.recover, run.prob.pnames, p)
        return solve_adjoint(node.ops, node.info, uin, rec.z, pp, t, held, up, λ, p̄; s)
    end
    _, node, z, uin, p, t = entry
    d = node.dae
    # Only the leaf's own state is the leaf's: the initialization reads the
    # model state at the invocation's start (the trace's `uin`).
    nz = length(z)
    return solve_adjoint(d.ops, d.info, uin, z, p, t, falses(nz), falses(nz), λ, p̄)
end

"""Reverse one map invocation (spec/adjoint.md §5.7)."""
function map_adjoint!(entry, λ, p̄)
    _, node, rec, uin, p, t = entry
    λb = zeros(length(λ))
    map_vjp!(node.op, λb, p̄, uin, p, t, rec.dt, rec.mask, λ)
    return λb
end

"""
    macro_adjoint(run, k, λ; seeds=Dict()) -> (λₖ, p̄ₖ)

The adjoint of macro step `k`: `λ` is the cotangent of the state at its end;
returns the cotangent at its start and its contribution to `p̄` (all
parameters, bound ones included; [`gradient`](@ref) drops those).
"""
function macro_adjoint(run::Run, k::Integer, λ::Vector{Float64}; seeds = Dict{Float64, Vector{Float64}}())
    has_increments(allnodes(run.root)) && throw(UnsupportedError("the adjoint through uses_increment is not implemented"))
    cp = run.checkpoints[k + 1]
    trace = Any[]
    with_kept_steps(() -> replay_macro(run, k, copy(cp.u), run.p; trace))
    p̄ = zeros(length(run.p))
    λ = copy(λ)
    for entry in Iterators.reverse(trace)
        λ = entry[1] === :leaf ? leaf_adjoint!(entry, λ, p̄, seeds) :
            entry[1] === :shards ? scoped_adjoint!(entry, λ, p̄, seeds) :
            entry[1] === :map ? map_adjoint!(entry, λ, p̄) : algebraic_adjoint!(run, entry, λ, p̄)
    end
    return λ, p̄
end

"""
    gradient(run) -> (J, ū₀, p̄)
    gradient(run) -> (J, ū₀, p̄, F̄)      # with `forcing:` entries in wrt

The discrete adjoint gradient of the run's functional on the frozen tape
(spec/adjoint.md §2.2): `ū₀ = λ(t₀)` (§6.2) and `p̄` over every parameter,
with NaN for every parameter `wrt` does not match, bind_dt-bound ones
included (§6.1, §5.8). Needs [`forward!`](@ref) first. Point terms are added on reaching their output times (§2.1).
"""
function gradient(run::Run)
    return task_local_storage(:esi_profile_layout, nothing) do
        # The buffer of `with_step_params`, dropped when the pass ends.
        task_local_storage(STEP_PARAMS_KEY, nothing) do
            _gradient(run)
        end
    end
end

function _gradient(run::Run)
    run.retcode == "Success" || error("gradient needs a successful forward run (retcode $(run.retcode))")
    F = run.functional
    F === nothing && error("the run config has no adjoint.functional")
    N, P = length(run.u0), length(run.p)
    g = phi_gradient(F, N)
    # Over time, J = q(t_f) and q̄ ≡ 1 is carried by the integrating leaf's
    # adjoint steps (spec/adjoint.md §2.1); there are no point terms.
    saveat = run.planned_output === nothing ? run.output_times : run.planned_output.times
    seedtimes = F.over === :final ? [run.tspan[2]] : F.over === :time ? Float64[] : saveat
    seeds = Dict{Float64, Vector{Float64}}(τ => g for τ in seedtimes)
    λ = zeros(N)
    p̄ = zeros(P)
    K = length(run.bounds) - 1
    A = isempty(run.wrt_forcing) ? nothing : start_forcing_adjoint(run)
    try
        for k in (K - 1):-1:0
            tb = run.bounds[k + 2]
            haskey(seeds, tb) && (λ = λ .+ seeds[tb])
            λ, pk = macro_adjoint(run, k, λ; seeds)
            p̄ .+= pk
            # The records the reverse pass has passed are complete (§6.3).
            A === nothing || complete_records!(A, run.bounds[k + 1])
        end
        # §6.2 (D287): through the initial condition, when the run's initial
        # state is the one its `ic` equations give.
        starts_from_ic(run) && initial_cotangent!(p̄, A, run, λ)
        A === nothing || complete_records!(A, -Inf)
    finally
        A === nothing || (A.F.adjoint = nothing)
    end
    # A parameter `wrt` does not match, bind_dt-bound ones included, has the
    # entry NaN (spec/adjoint.md §6.1).
    inwrt = falses(P)
    inwrt[run.wrt_p] .= true
    for i in 1:P
        inwrt[i] || (p̄[i] = NaN)
    end
    J = functional_value(run, run.u, run.outputs)
    A === nothing && return J, λ, p̄
    # The forcing gradients (D286): in memory, or written to the stores.
    if A.sink === nothing
        return J, λ, p̄, forcing_result(A)
    end
    close_gradient_sink!(A.sink)
    return J, λ, p̄, Dict{String, Vector{Tuple{Float64, Vector{Float64}}}}()
end
