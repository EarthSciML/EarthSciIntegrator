# Gradients through the initial condition (spec/adjoint.md §6.2, D287): when
# a model's `ic` equations read a parameter, field or data-fed parameter of
# the gradient, the run's initial state depends on it, and the gradient with
# respect to it includes ū₀ᵀ ∂u₀/∂θ. The plan gives the products of the
# initial-condition document (spec/plan.md §6.15).

"""
    InitialProducts

A plan's initial-condition products (spec/plan.md §6.15): the initial-condition
document `doc` bound to the model layout (its right-hand side is the initial
state the `ic` equations give, for the tangent of a replay with dual numbers),
its parameter product `vjp` (the parameters and fields it reads) and forcing
product `forcing` (the data-fed parameters), each `nothing` when the plan
gives none, and the data layer `F`.
"""
struct InitialProducts
    doc::Any
    vjp::Union{Nothing, ParamProduct}
    forcing::Union{Nothing, ForcingProduct}
    F::Any
    fs::EpochSetRef
end

const INITIAL_CONDITION = "initial-condition"
const INITIAL_CONDITION_DOCUMENT = "derived/$INITIAL_CONDITION.rhs.esm"

"""
The flattened names of the parameters a derived document (`doc`, parsed)
declares as data (`update.kind` `"data"`), in its models and their
subsystems.
"""
function declared_data(doc)
    out = Set{String}()
    function walk(prefix, m)
        for (v, d) in get(m, "variables", Dict())
            u = get(d, "update", nothing)
            u isa AbstractDict && get(u, "kind", nothing) == "data" && push!(out, prefix * "." * v)
        end
        for (k, sub) in get(m, "subsystems", Dict())
            walk(prefix * "." * k, sub)
        end
        return
    end
    for (k, m) in get(doc, "models", Dict())
        walk(k, m)
    end
    return out
end

function initial_products(entry, L::DofLayout, pnames, doc, F)
    d = bind_document(doc(INITIAL_CONDITION, "rhs"), L, pnames, INITIAL_CONDITION)
    vj = haskey(entry, "vjp") ? param_product(INITIAL_CONDITION, "vjp", entry, L, pnames, doc) : nothing
    haskey(entry, "vjp_forcing") && F === nothing &&
        throw(ConfigError("plan.json: initial_condition has vjp_forcing, but the plan reads no data"))
    fp = haskey(entry, "vjp_forcing") ? forcing_product(INITIAL_CONDITION, "vjp_forcing", entry, L, pnames, doc, F) : nothing
    return InitialProducts(d, vj, fp, F, EpochSetRef())
end

_fs(I::InitialProducts, prog, t) = I.F === nothing ? nothing : forcing_set_for(I.F, prog, t, I.fs)

"""
    starts_from_ic(run, u0 = run.u0, p = run.p)

Whether a run from `u0` with parameters `p` starts from the initial state its
plan's `ic` equations give (spec/adjoint.md §6.2, D287): the plan gives
initial-condition products, and `u0` and `p` are the plan's initial state and
parameters, value for value, bit for bit. A run from a caller's initial state
or parameters takes that state as given: its gradient has no term through the
initial condition. (The Julia runtime does not resume from restart files.)
"""
function starts_from_ic(run, u0 = run.u0, p = run.p)
    run.prob.initial === nothing && return false
    v(x) = x isa ForwardDiff.Dual ? ForwardDiff.value(x) : x
    same(a, b) = length(a) == length(b) && all(i -> reinterpret(UInt64, Float64(v(a[i]))) == reinterpret(UInt64, b[i]), eachindex(a))
    return same(u0, run.prob.u0) && same(p, run.prob.p)
end

"""
    initial_cotangent!(p̄, A, run, ū0)

Adds ū₀ᵀ ∂u₀/∂θ (spec/adjoint.md §6.2) at the run's `t₀`: into `p̄` for the
parameters and fields the `ic` equations read, and into the forcing
gradient `A` (when the run takes one) for the data-fed parameters, at the
records of the epoch in effect at `t₀`.
"""
function initial_cotangent!(p̄, A, run, ū0)
    I = run.prob.initial
    t0 = run.tspan[1]
    u0, p = run.u0, run.p
    if I.vjp !== nothing
        fs = _fs(I, I.vjp.doc.prog, t0)
        product!(I.vjp, p̄, u0, p, t0, ū0, fs)
    end
    FP = I.forcing
    if FP !== nothing && A !== nothing
        U = zeros(FP.n)
        U[FP.src] = u0
        for j in eachindex(ū0)
            FP.mu[1][j] > 0 && (U[FP.mu[1][j]] = ū0[j])
        end
        fs = _fs(I, FP.doc.prog, t0)
        evaluate(FP.doc, U, p, t0, fs) do du
            perm = FP.doc.perm
            for (n, off, len, bx) in FP.outs
                insorted(n, A.names) || continue
                try
                    accumulate_forcing!(A, n, t0, du, perm, off, 1.0, len, bx)
                catch e
                    e isa ConfigError || rethrow()
                    throw(ConfigError("the initial condition's " * e.msg))
                end
            end
        end
    end
    return p̄
end

"""
    initial_tangent(run, u0, p)

The initial state of a replay from `u0` with parameters `p` (spec/adjoint.md
§6.2, §7.1): when the run starts from its plan's `ic` equations
([`starts_from_ic`](@ref)), `u0` with the tangent the `ic` equations give it
added, ∂u₀/∂θ δθ, from the directions dual numbers carry in `p` and, under
[`with_forcing_tangent`](@ref), in the forcing records; otherwise `u0`.
"""
function initial_tangent(run, u0, p)
    T = promote_type(eltype(u0), eltype(p))
    T <: ForwardDiff.Dual || return u0
    starts_from_ic(run, u0, p) || return u0
    I = run.prob.initial
    t0 = run.tspan[1]
    x = convert(Vector{T}, copy(u0))
    pv = convert(Vector{T}, p)
    g = evaluate(I.doc, convert(Vector{T}, ForwardDiff.value.(x)), pv, t0, _fs(I, I.doc.prog, t0)) do du
        copy(du[I.doc.perm])
    end
    for i in eachindex(x)
        x[i] = T(ForwardDiff.value(x[i]), ForwardDiff.partials(x[i]) + ForwardDiff.partials(T(g[i])))
    end
    return x
end
