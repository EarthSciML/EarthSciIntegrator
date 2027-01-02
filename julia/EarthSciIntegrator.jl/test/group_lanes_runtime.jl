# The groups of a grouped subcycle under `tolerance` as lanes of a batch
# (spec/partitioning.md §3.5): the result, tape and statistics of every group
# run alone, bit for bit, however the calls are made; and what a failure
# leaves.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const GL = EarthSciIntegrator

# As in runtests.jl: a node of a group writes only its targets.
GL.GROUP_WRITE_CHECK[] = true

function _gl_plan(toy, case)
    dir = joinpath(PFIX, toy)
    c = JSON.parsefile(joinpath(dir, "$case.run.json"))
    model = JSON.parsefile(joinpath(dir, c["model"]))
    tmp = mktempdir()
    write(joinpath(tmp, "model.esm"), JSON.json(model))
    c["model"] = "model.esm"
    rc = joinpath(tmp, "run.json")
    write(rc, JSON.json(c))
    out = joinpath(tmp, "plan")
    mkpath(out)
    GL.write_plan(GL.plan(rc), out)
    return out
end

"""Run `f` with the calls of `on`, `sizes` and `masked`; the counts of calls, evaluations and resumed lanes it made beside its value."""
function _gl_calls(f; on = true, sizes = [4, 8], masked = false)
    c, before = GL.LANE_CALLS, [x[] for x in GL.LANE_STATS]
    old = (c.on, c.sizes, c.masked)
    c.on, c.sizes, c.masked = on, sizes, masked
    try
        r = f()
        return r, [x[] for x in GL.LANE_STATS] .- before
    finally
        c.on, c.sizes, c.masked = old
    end
end

function _gl_run(out)
    run, _ = GL.build_plan_run(out)
    GL.forward!(run; history = true)
    return run
end

function _gl_same(a, b)
    @test a.retcode == b.retcode && a.failure == b.failure
    @test reinterpret(UInt64, a.u) == reinterpret(UInt64, b.u)
    @test (a.accepted, a.rejected, a.nf) == (b.accepted, b.rejected, b.nf)
    @test length(a.tape.records) == length(b.tape.records)
    return @test all(zip(a.tape.records, b.tape.records)) do (x, y)
        typeof(x) == typeof(y) && all(f -> isequal(getfield(x, f), getfield(y, f)), fieldnames(typeof(x)))
    end
end

_gl_node(run) = only(n for n in GL.allnodes(run.root) if n isa GL.GroupedSubcycleNode)

@testset "groups as lanes are the groups one after another" begin
    for (toy, case) in (("toy_regime_switch", "hold"), ("toy_regime_locate", "locate"), ("toy_subcycle_groups", "tolerance"))
        @testset "$toy $case" begin
            out = _gl_plan(toy, case)
            alone, counts = _gl_calls(() -> _gl_run(out); on = false)
            @test alone.retcode == "Success"
            @test counts == [0, 0, 0]
            found = nothing
            for sizes in ([1], [2], [64], [4, 8]), masked in (false, true)
                run, counts = _gl_calls(() -> _gl_run(out); sizes, masked)
                _gl_same(run, alone)
                # More evaluations than calls, and the same calls every time.
                @test counts[2] > counts[1] > 0
                found === nothing && (found = counts)
                @test counts == found
            end
        end
    end
end

struct _GLCountedLane
    number::Int
    reads::Base.RefValue{Int}
end

function Base.getproperty(l::_GLCountedLane, name::Symbol)
    name === :index || return getfield(l, name)
    l.reads[] += 1
    return l.number
end

@testset "interleaved arrivals take linear index reads" begin
    n = 16384
    reads = Ref(0)
    lanes = [_GLCountedLane(i, reads) for i in [2:2:n; 1:2:n]]
    GL._order_lanes!(lanes)
    @test [l.number for l in lanes] == 1:n
    # At most two reads for the order check, one for the maximum and
    # two per byte for these two-byte indices.
    @test reads[] <= 7n
end

struct _GLError <: Exception end
_gl_raise() = throw(_GLError())

"""A step limit that throws at its call `at`."""
struct _GLLimit
    at::Int
    calls::Base.RefValue{Int}
end
function GL.frozen_values(l::_GLLimit, u, p, t)
    (l.calls[] += 1) == l.at && _gl_raise()
    return [[0.1]]
end

"""The error of group `group`, which its step limit throws at its call `at`."""
struct _GLGroupError <: Exception
    group::Int
end
struct _GLGroupLimit
    group::Int
    at::Int
    calls::Base.RefValue{Int}
end
function GL.frozen_values(l::_GLGroupLimit, u, p, t)
    (l.calls[] += 1) == l.at && throw(_GLGroupError(l.group))
    return [[0.1]]
end

"""A program of one state per cell, `du = 2 u`, that refuses a call with one of the cells `bad`, or, with `together`, any call at several cells."""
struct _GLProgram
    bad::Vector{Int}
    together::Bool
    calls::Vector{Vector{Int}}
end
GL.EarthSciAST.rhs_workspace(::_GLProgram) = nothing
function GL.EarthSciAST.rhs!(du, p::_GLProgram, work, u, aux, P, t, set, cells; inputs = nothing)
    c = Int.(vec(cells))
    push!(p.calls, c)
    any(in(p.bad), c) && _gl_raise()
    p.together && length(c) > 1 && _gl_raise()
    du[c] = 2 .* u[c]
    return du
end

"""A node of a group that writes its element `own` before and after an evaluation `f`, and the elements `before` and `after`, if any, which are not its own."""
struct _GLNode <: GL.Node
    id::String
    own::Int
    before::Int
    after::Int
    f::Any
end
GL.node_targets(node::_GLNode) = [node.own]
function GL.advance!(run, ctx, node::_GLNode, u, ta::Float64, tb::Float64)
    u[node.own] = node.own
    node.before > 0 && (u[node.before] = -5.0)
    node.f()
    node.after > 0 && (u[node.after] = -5.0)
    u[node.own] += node.own
    return u
end

@testset "a lane's failure" begin
    out = _gl_plan("toy_subcycle_groups", "tolerance")
    run, _ = GL.build_plan_run(out)
    node = _gl_node(run)
    n = length(node.children)
    programs, bound = node.cells[1].programs, Set{Int}()
    entry = only(node.limits[2].entries)
    d = node.probs[2].limits[entry].inner.resid

    @testset "the group's own error reaches the caller, with its stack, from the middle of its run" begin
        kept = node.probs[2].limits[entry]
        node.probs[2].limits[entry] = _GLLimit(2, Ref(0))
        try
            ctx = GL.ExecCtx(1, 1.0, Dict{String, Int}(), GL.ForwardMode(run.tape, Dict{String, GL.ControllerState}()))
            stack = try
                GL.advance!(run, ctx, node, copy(run.u0), 0.0, 1.0)
                nothing
            catch
                current_exceptions()
            end
            @test stack !== nothing && last(stack).exception isa _GLError
            @test any(e -> occursin("_gl_raise", sprint(showerror, e.exception)), stack)
        finally
            node.probs[2].limits[entry] = kept
        end
    end

    @testset "the error is the first group's, also where a later group fails before it" begin
        kept = [p.limits[entry] for p in node.probs]
        try
            for on in (false, true)
                calls = [Ref(0), Ref(0)]
                node.probs[1].limits[entry] = _GLGroupLimit(1, 2, calls[1])
                node.probs[2].limits[entry] = _GLGroupLimit(2, 1, calls[2])
                ctx = GL.ExecCtx(1, 1.0, Dict{String, Int}(), GL.ForwardMode(GL.Tape(), Dict{String, GL.ControllerState}()))
                err, _ = _gl_calls(; on) do
                    try
                        GL.advance!(run, ctx, node, copy(run.u0), 0.0, 1.0)
                        nothing
                    catch e
                        e
                    end
                end
                @test err == _GLGroupError(1)
                # As lanes the second group has failed by then; alone it never starts.
                @test [c[] for c in calls] == [2, on ? 1 : 0]
            end
        finally
            for (p, l) in zip(node.probs, kept)
                p.limits[entry] = l
            end
        end
    end

    @testset "a run that ends early is the run of the groups alone" begin
        runs = map((false, true)) do on
            r, _ = GL.build_plan_run(out)
            r.u0[last(GL.variable_dofs(r.prob, "Box.x"))] = Inf
            _gl_calls(() -> GL.forward!(r; history = true); on)
            r
        end
        @test runs[1].retcode != "Success"
        _gl_same(runs...)
    end

    # Three lanes that each evaluate a program at their own cell, `around` that evaluation: what each gives, and the program's calls.
    function served(around, bad, together)
        p = _GLProgram(bad, together, Vector{Int}[])
        w = GL.DocWorkspace(d.prog, 3, 1)
        w.U .= [1.0, 2.0, 3.0]
        c = GL.SharedCall([GL.PassProgram(64, p, nothing)], nothing, w, Int[], [[0.5] for _ in 1:3], false)
        shared = GL.SharedCellProgram(p, Any[], ReentrantLock())
        set = Ref(0)
        outcomes = Vector{Any}(nothing, 3)
        GL.run_lanes(3, bound, programs) do i
            outcomes[i] = try
                gc = GL.GroupCellProgram(shared, ["cell"], fill(Int32(i), 1, 1), Tuple{Vector{Int}, Union{Nothing, Vector{Int}}, Vector{Tuple{Int, Int}}}[])
                around(() -> GL.lane_rhs!(c, gc, 0.0, set), i)
                w.du[i]
            catch e
                e
            end
        end
        return outcomes, p.calls
    end

    @testset "compatibility keeps identity, signed zeros and first-seen order" begin
        lanes = [GL.GroupLane(nothing, i) for i in 1:4]
        lanes[1].set = lanes[2].set = lanes[4].set = Ref(0)
        lanes[3].set = Ref(0)
        c = GL.SharedCall(
            GL.PassProgram[], nothing, GL.DocWorkspace(d.prog, 3, 1),
            [2], [[0.0, 1.0], [-0.0, 1.0], [0.0, 1.0], [0.0, 2.0]], false
        )
        @test GL._lane_parts(c, lanes) == [lanes[[1, 4]], lanes[[2]], lanes[[3]]]
        c.uniform = true
        @test GL._lane_parts(c, lanes) == [[l] for l in lanes]

        fragmented = [GL.GroupLane(nothing, i) for i in 1:512]
        resize!(c.P, length(fragmented))
        for l in fragmented
            c.P[l.index] = [1.0]
            l.time = mod(l.index, 256)
        end
        @test GL._lane_parts(c, fragmented) == [[fragmented[i], fragmented[i + 256]] for i in 1:256]
    end

    @testset "later arrivals rejoin in lane order before a long tail" begin
        order = Int[]
        values, calls = served(Int[], false) do evaluate, i
            if i == 1
                GL.at_position!(1)
                evaluate()
            end
            GL.at_position!(2)
            evaluate()
            push!(order, i)
            if i == 2
                for _ in 1:20
                    evaluate()
                end
            end
        end
        @test values == [2.0, 4.0, 6.0]
        @test order == [1, 2, 3]
        @test calls == [[1], [1, 2, 3], fill([2], 20)...]
    end

    @testset "suspended lanes exclude another lane's work" begin
        old = GL.profile_enabled()
        GL.profile_enable!()
        try
            GL._profile_forward(run) do
                layout = GL._profile_context()
                delay = Ref(0.0)
                start = time_ns()
                values, _ = served(Int[], false) do evaluate, i
                    if i == 3
                        before = time_ns()
                        sleep(0.05)
                        delay[] = (time_ns() - before) / 1.0e9
                    end
                    t = GL._profile_node_start(layout, "lane_test")
                    doc_start = GL._profile_document_start()
                    evaluate()
                    GL._profile_document_stop(doc_start, "lane_test", :cells, 1)
                    GL._profile_node_stop(layout, "lane_test", t)
                end
                budget = (time_ns() - start) / 1.0e9 - delay[]
                @test values == [2.0, 4.0, 6.0]
                doc = GL._PROFILE[].documents[("lane_test", :cells)]
                @test doc.evaluations == 3
                @test 0 < doc.seconds <= layout.nodes["lane_test"].seconds <= budget
            end
        finally
            GL.profile_enable!(old)
            GL.profile_reset!()
        end
    end

    @testset "a failed call" begin
        values, calls = served((f, i) -> f(), Int[], false)
        @test values == [2.0, 4.0, 6.0] && calls == [[1, 2, 3]]
        # Each alone, then the others together, then the one at fault again.
        values, calls = served((f, i) -> f(), [2], false)
        @test values[[1, 3]] == [2.0, 6.0] && values[2] isa _GLError
        @test calls == [[1, 2, 3], [1], [2], [3], [1, 3], [2]]
        # No lane fails alone: neither result is taken.
        values, calls = served((f, i) -> f(), Int[], true)
        @test all(e -> e isa GL.ConfigError && occursin("the run takes neither", e.msg), values)
        @test calls == [[1, 2, 3], [1], [2], [3]]

        # The check that a node of a group writes only its targets. The other
        # lanes change their own elements while one waits, which is no fault.
        # A stray write is the writer's fault, whether it comes before or after
        # its own wait and although the lane whose element it is waits then or
        # writes the element again, and the error is the one without lanes.
        checked(node, u) = GL._checked_group_advance!(nothing, nothing, node, u, 0.0, 1.0)
        none = (0, 0)
        for (before, after, at) in ((none, none, 0), (none, (2, 3), 3), ((2, 1), none, 1), ((2, 4), none, 4))
            node(i, f) = _GLNode("lane $i", i, before[1] == i ? before[2] : 0, after[1] == i ? after[2] : 0, f)
            u = zeros(4)
            values, _ = served((f, i) -> checked(node(i, f), u), Int[], false)
            @test values[[1, 3]] == [2.0, 6.0]
            if at == 0
                @test values[2] == 4.0 && u == [2.0, 4.0, 6.0, 0.0]
            else
                alone = @test_throws ErrorException checked(node(2, () -> nothing), zeros(4))
                @test values[2] isa ErrorException && values[2].msg == alone.value.msg
                @test occursin("lane 2", values[2].msg) && occursin("DOF $at,", values[2].msg)
            end
        end
    end

    @testset "the lanes share a bound parameter vector, and each finds its own step length after a wait" begin
        shared = Dict{Tuple{String, Bool}, Tuple{Any, Any}}()
        ctx = GL.ExecCtx(1, 1.0, Dict{String, Int}(), GL.ForwardMode(GL.Tape(), Dict{String, GL.ControllerState}()))
        p, seen, vectors = [7.0, 0.0, 0.0], Dict(i => Any[] for i in 1:3), Any[]
        served(Int[], false) do evaluate, i
            tls = task_local_storage()
            tls[:esi_group_owned], tls[:esi_group_params] = true, shared
            at(h; step) = GL.group_bound_params(ctx, "leaf", p, [(2, :leaf), (3, :node)], h, 10.0 * i, 1.0; step)
            held, step = at(1.0 * i; step = false), at(0.5 * i; step = true)
            push!(vectors, held, step)
            evaluate()
            push!(seen[i], copy(held), copy(step))
            # A new step length takes the place of the one before.
            at(0.25 * i; step = true)
            evaluate()
            push!(seen[i], copy(held), copy(step))
        end
        @test length(unique(objectid, vectors)) == 2
        @test p == [7.0, 0.0, 0.0]
        for i in 1:3
            held = [7.0, 1.0 * i, 10.0 * i]
            @test seen[i] == [held, [7.0, 0.5 * i, 10.0 * i], held, [7.0, 0.25 * i, 10.0 * i]]
        end
    end

    @testset "no lane is left when the driver fails" begin
        ended = Int[]
        @test_throws TypeError GL.run_lanes(3, bound, programs) do i
            try
                l = GL.current_lane()
                l.call = nothing                  # nothing the driver can serve
                put!(l.batch.back, nothing)
                take!(l.resume) === :stop && throw(GL.LaneStopped())
            catch e
                e isa GL.LaneStopped || rethrow()
            finally
                push!(ended, i)
            end
        end
        @test ended == [1, 2, 3]
    end

    @testset "lanes run one at a time, in order, on one thread" begin
        order = Int[]
        GL.run_lanes(i -> push!(order, i, Threads.threadid()), n, bound, programs)
        @test order[1:2:end] == 1:n
        @test all(==(Threads.threadid()), order[2:2:end])
    end
end
