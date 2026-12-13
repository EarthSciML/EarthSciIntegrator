# EqWeFiC's MOSAIC solves through the planner and runtime, opt-in: set
# EQWEFIC_DIR to an EqWeFiC checkout (M4b, Q6). Without it nothing runs.
# The cases are those of rust/earthsci-integrator/tests/mosaic_eqwefic.rs:
# Kelvin, the kelvin_root_* tests of aerosol_phase_state.esm (the root
# Kelvin.aw against ah2o_a); MESA, the converged_* tests of
# mosaic_mesa_salt_rates.esm (Mesa.e_salt against elec_s[.., .., 1:15]).
#
# Kelvin was marked broken in Julia while EarthSciAST 0.17's Julia binding
# refused an elementwise observed in a field ic over size-1 index sets (the
# M4b notes, issue earthsci-ast-ic-elementwise-observed). With EarthSciAST
# 0.20 the Kelvin cases solve, so they are plain tests, as in Rust.

using EarthSciIntegrator
using Test
using JSON

if haskey(ENV, "EQWEFIC_DIR")
    const MQ = EarthSciIntegrator
    const MQ_SRC = ENV["EQWEFIC_DIR"]

    """A case directory with EqWeFiC's components/ and couplings/, `rel` replaced by `doc`."""
    function mq_case(kind, id, rel, doc)
        dir = joinpath(mktempdir(), kind, id)
        mkpath(dir)
        for d in ("components", "couplings")
            cp(joinpath(MQ_SRC, d), joinpath(dir, d))
        end
        write(joinpath(dir, rel), JSON.json(doc))
        return dir
    end

    """Plan `rc`, run it, and return `var` at the end."""
    function mq_solve(rc, var)
        out = mktempdir()
        MQ.write_plan(MQ.plan(rc), out)
        run, pp = MQ.build_plan_run(out)
        MQ.forward!(run)
        run.retcode == "Success" || error("retcode $(run.retcode): $(run.failure)")
        return run.outputs[end][2][MQ.layout_dofs(pp, [var])]
    end

    flatnum(x) = x isa AbstractVector ? reduce(vcat, map(flatnum, x); init = Float64[]) : [Float64(x)]

    @testset "MOSAIC from EqWeFiC (EQWEFIC_DIR)" begin
        rel = "components/aerosol/mosaic/aerosol_phase_state.esm"
        ps = JSON.parsefile(joinpath(MQ_SRC, rel))
        @testset "kelvin $(t["id"])" for t in filter(t -> startswith(t["id"], "kelvin_root"), ps["models"]["MosaicAerosolPhaseState"]["tests"])
            doc = deepcopy(ps)
            ov = t["parameter_overrides"]
            for (k, v) in ov
                k == "ah2o_a" || (doc["models"]["MosaicAerosolPhaseState"]["variables"][k]["default"] = v)
            end
            dir = mq_case("kelvin", t["id"], rel, doc)
            z = mq_solve(joinpath(dir, "couplings", "mosaic_kelvin_equilibrium.run.json"), "Kelvin.aw")
            want = flatnum(ov["ah2o_a"])
            @test length(z) == length(want)
            @test maximum(abs.(z .- want)) <= 1.0e-10
        end
        rates = JSON.parsefile(joinpath(MQ_SRC, "couplings", "mosaic_mesa_salt_rates.esm"))
        rel = "couplings/mosaic_mesa_equilibrium.esm"
        eq = JSON.parsefile(joinpath(MQ_SRC, rel))
        @testset "mesa $(t["id"])" for t in filter(t -> startswith(t["id"], "converged"), rates["models"]["MesaRates"]["tests"])
            doc = deepcopy(eq)
            mv = doc["models"]["Mesa"]["variables"]
            want = Float64[]
            for (k, v) in t["parameter_overrides"]
                name = split(k, "."; limit = 2)[end]
                if name == "elec_s"
                    mv["elec_s_fixed"]["default"] = [[[e <= 15 ? 0.0 : x for (e, x) in enumerate(row)] for row in lev] for lev in v]
                    for lev in v, row in lev
                        append!(want, Float64.(row[1:15]))
                    end
                else
                    mv[name]["default"] = v
                end
            end
            dir = mq_case("mesa", t["id"], rel, doc)
            z = mq_solve(joinpath(dir, "couplings", "mosaic_mesa_equilibrium.run.json"), "Mesa.e_salt")
            @test length(z) == length(want)
            @test maximum(abs.(z .- want)) <= 1.0e-7 * max(1.0, maximum(abs, want))
        end
    end
end
