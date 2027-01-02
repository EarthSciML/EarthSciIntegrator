# The whole-run dot product with directions in the forcing records, shared by
# m4_forcing.jl and shard_adjoint.jl. It needs `direction` and `dual`.

using EarthSciIntegrator: replay, functional_value

"""
The whole-run dot-product mismatch (spec/adjoint.md §7.1) with random
directions in u₀, the parameters of `wrt` and the records `F̄` holds.
"""
function forcing_dot_mismatch(id, run, grad)
    rng = Random.MersenneTwister(hash(id))
    _, ū0, p̄, F̄ = grad
    F = EarthSciIntegrator.problem_forcing(run.prob)
    δu = run.wrt_u0 ? direction(rng, run.u0) : zeros(length(run.u0))
    δp = zeros(length(run.p))
    δp[run.wrt_p] .= direction(rng, run.p[run.wrt_p])
    δF = Dict{String, Dict{Float64, Vector{Float64}}}()
    rhs = dot(ū0, δu) + dot(p̄[run.wrt_p], δp[run.wrt_p])
    scale = sum(abs, ū0 .* δu) + sum(abs, p̄[run.wrt_p] .* δp[run.wrt_p])
    for n in sort!(collect(keys(F̄)))
        δF[n] = Dict{Float64, Vector{Float64}}()
        for (a, v) in F̄[n]
            d = randn(rng, length(v))
            δF[n][isnan(a) ? EarthSciIntegrator.CONST_RECORD : a] = d
            rhs += dot(v, d)
            scale += sum(abs, v .* d)
        end
    end
    J = EarthSciIntegrator.with_forcing_tangent(F, δF) do
        functional_value(run, replay(run, dual(run.u0, δu), dual(run.p, δp))...)
    end
    δJ = ForwardDiff.partials(J)[1]
    return abs(δJ - rhs) / max(abs(δJ), scale, floatmin())
end
