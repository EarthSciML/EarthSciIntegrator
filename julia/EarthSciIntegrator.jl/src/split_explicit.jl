# Wicker–Skamarock RK3 with ordered forward–backward substeps (spec/methods.md §17).
const SPLIT_OPERATOR_PARTS = ("slow", "fast", "scalar", "scalar_last", "finish_last")
const SPLIT_SAMPLE_KEYS = ("hold", "lag", "carry", "average", "step_start")
const SPLIT_SAMPLE_FIELDS = ("held", "lagged", "carried", "averaged", "step_start")

split_names(body, part) = _as_list(get(body, part, String[]))
split_fast_algorithm(body) = get(get(body, "fast_alg", Dict()), "forward_backward", Dict())
frozen_name(f) = f isa AbstractString ? String(f) : String(f["every"])

"""Check the roles against the named states (planner) or their DOFs (runtime)."""
function check_split_roles(invalid, body, writes_of)
    ns = get(body, "substeps", nothing)
    (ns isa Integer && !(ns isa Bool) && ns > 0 && iseven(ns)) ||
        invalid("substeps must be a positive even integer so that ns/2 substeps span Δ/2", "substeps")
    for part in ("slow", "fast")
        isempty(split_names(body, part)) && invalid("$part needs at least one operator", part)
    end
    names(part) = split_names(body, part)
    pointer_keys(part, i) = body[part] isa AbstractString ? (part,) : (part, i - 1)
    slow = Set(names("slow"))
    fast = Set(names("fast"))
    fast_writes = Set()
    for part in SPLIT_OPERATOR_PARTS
        seen = Set{String}()
        for (i, name) in enumerate(names(part))
            at = pointer_keys(part, i)
            name in seen && invalid("operator $name appears twice in $part", at...)
            push!(seen, name)
            if part == "fast"
                name in slow && invalid("operator $name is both slow and fast", at...)
                w = writes_of(name)
                any(in(fast_writes), w) && invalid("two fast operators write the same state", at...)
                union!(fast_writes, w)
            elseif part in ("scalar", "scalar_last")
                (name in slow || name in fast) && invalid("operator $name is both $part and slow or fast", at...)
                any(in(fast_writes), writes_of(name)) && invalid("$part operator $name writes a fast state", at...)
            elseif part == "finish_last"
                others = (slow, fast, names("scalar"), names("scalar_last"), frozen_name.(get(body, "frozen", [])))
                any(o -> name in o, others) && invalid("finish_last operator $name already has another role", at...)
            end
        end
    end
    written(part) = Set(d for name in names(part) for d in writes_of(name))
    isempty(names("scalar_last")) || written("scalar_last") == written("scalar") ||
        invalid("scalar_last and scalar must write the same states", "scalar_last")
    return nothing
end

struct SplitNode <: Node
    id::String
    substeps::Int
    slow::LeafNode
    fast::Vector{LeafNode}
    scalar::Vector{Tuple{AbstractOperator, Bindings}}
    scalar_last::Vector{Tuple{AbstractOperator, Bindings}}
    finish_last::Vector{Tuple{AbstractOperator, Bindings}}
    fast_dofs::Vector{Int}
    slow_only::Vector{Int}
end

children(::SplitNode) = Node[]
nodekind(::SplitNode) = "split_explicit"
split_dofs(l::LeafNode, N) = l.state === nothing ? (1:N) : l.state.dofs

function build_split(body, prob, id, pools)
    keys_allowed = (SPLIT_OPERATOR_PARTS..., SPLIT_SAMPLE_KEYS..., "frozen", "alg", "substeps", "fast_alg", "bind_dt", "scalar_bind_dt", "finish_bind_dt")
    for key in keys(body)
        key in keys_allowed || throw(ConfigError("split_explicit $id: unknown key $key"))
    end
    get(body, "alg", nothing) == "WRF_RK3" || throw(ConfigError("split_explicit $id requires WRF_RK3"))
    fb = split_fast_algorithm(body)
    vertical, epssm = get(fb, "vertical", "implicit"), get(fb, "epssm", 0.1)
    vertical in ("implicit", "explicit") || throw(ConfigError("split_explicit $id: unknown vertical mode $vertical"))
    (epssm isa Real && !(epssm isa Bool) && 0 <= epssm <= 1) ||
        throw(ConfigError("split_explicit $id: epssm must be in [0, 1]"))
    function term(name)
        haskey(prob.operators, name) && !haskey(prob.algebraic, name) ||
            throw(ConfigError("split_explicit $id: $name is not a term operator"))
        return prob.operators[name]
    end
    if any(key -> !isempty(get(body, key, [])), SPLIT_SAMPLE_KEYS) && !all(o -> o isa PlannedOperator, values(prob.operators))
        throw(ConfigError("split_explicit $id: observed sampling requires planned operators"))
    end
    N = prob.N
    check_split_roles(body, name -> writes(term(name), N)) do message, keys...
        throw(ConfigError("split_explicit $id ($(join(keys, '/'))): $message"))
    end
    slow_spec = Dict{String, Any}("leaf" => split_names(body, "slow"), "alg" => "ForwardEuler", "dt" => "step")
    haskey(body, "frozen") && (slow_spec["frozen"] = body["frozen"])
    slow = build_leaf(slow_spec, prob, "$id.slow", pools; split = true)
    fast = LeafNode[]
    fast_dofs = Int[]
    for name in split_names(body, "fast")
        op = term(name)
        w = writes(op, N)
        r = reads(op, N)
        spec = Dict{String, Any}("leaf" => name, "alg" => "ForwardEuler", "dt" => "step")
        if vertical == "implicit" && (r === nothing || !isdisjoint(r, w))
            spec["alg"] = "Theta"
            spec["theta"] = (1 + epssm) / 2
        end
        push!(fast, build_leaf(spec, prob, "$id.fast.$name", pools; split = true))
        append!(fast_dofs, w)
    end
    function operators(part, binds, defaults)
        own = get(body, binds, Dict())
        names = split_names(body, part)
        return Tuple{AbstractOperator, Bindings}[
            (term(name), _bindings(Dict("bind_dt" => merge(defaults, get(own, name, Dict()))), prob))
                for name in names
        ]
    end
    defaults = get(body, "bind_dt", Dict())
    scalar = operators("scalar", "scalar_bind_dt", defaults)
    last = operators("scalar_last", "scalar_bind_dt", defaults)
    finish = operators("finish_last", "finish_bind_dt", Dict())
    slow_writes = collect(split_dofs(slow, N))
    for (op, _) in scalar
        append!(slow_writes, writes(op, N))
    end
    slow_only = sort!(setdiff(slow_writes, fast_dofs))
    return SplitNode(id, Int(body["substeps"]), slow, fast, scalar, last, finish, sort!(fast_dofs), slow_only)
end

"""Freeze an additive tendency while preserving the fast leaf's Jacobian structure."""
function split_fast_step(leaf, y, p, a, h, tendency)
    bound = with_background(leaf, y)
    dofs = split_dofs(bound, length(y))
    x = y[dofs]
    if bound.method isa ThetaMethod
        ctx = implicit_context(bound)
        constant = FrozenTendency(OperatorSum(()), tendency[dofs], ctx.structure)
        ops = OperatorSum((ctx.ops.ops..., constant))
        forced = ImplicitContext(ops, nothing, ops, ctx.ls, ctx.structure, ctx.tol)
        step = one_stage_step(bound.method, forced, x, p, a, h)
        step.singular && throw(RunFailure("Singular", "split_explicit fast operator $(only(leaf.opnames)) at t = $a"))
        step.newton_fail && throw(RunFailure("ConvergenceFailure", "split_explicit fast operator $(only(leaf.opnames)) at t = $a"))
        place!(y, dofs, step.u)
        return step.nf
    end
    dx = rhs!(bound.ops, tendency[dofs], x, p, a)
    for (i, d) in enumerate(dofs)
        y[d] = x[i] + h * dx[i]
    end
    return 1
end

function split_step(node, yn, p, t, Δ, macro_dt)
    return with_held_inputs() do
        _split_step(node, yn, p, t, Δ, macro_dt)
    end
end

function _split_step(node, yn, p, t, Δ, macro_dt)
    N, ns = length(yn), node.substeps
    slow = with_background(node.slow, yn)
    sd = split_dofs(slow, N)
    with_step_start(() -> freeze!(slow.ops, yn[sd], p, t, Δ), t)
    frozen = zeros(length(sd))
    for op in slow.ops.ops
        op isa FrozenTendency && (frozen .+= op.c)
    end
    starts = split_start_samples(node, yn, p, t, Δ, macro_dt)
    carry = IdDict()
    predictor = yn
    r = zeros(N)
    nf = 0
    for (k, (dk, count, τ, offset)) in enumerate(((Δ / 3, 1, Δ / 3, 0.0), (Δ / 2, ns ÷ 2, Δ / ns, Δ / 3), (Δ, ns, Δ / ns, Δ / 2)))
        tk = t + offset
        scalar = k == 3 && !isempty(node.scalar_last) ? node.scalar_last : node.scalar
        params = [apply_bindings(p, b, dk, dk, macro_dt) for (_, b) in scalar]
        averages = IdDict()
        sample = any(o -> split_averages(o[1]), scalar) ? copy(predictor) : nothing
        bound = with_background(node.slow, predictor)
        rs = copy(frozen)
        with_step_start(tk) do
            for op in bound.ops.ops
                op isa FrozenTendency || rhs!(op, rs, predictor[sd], p, tk)
            end
        end
        nf += 1
        all(isfinite, rs) || throw(RunFailure("Unstable", "split_explicit $(node.id): nonfinite slow tendency at t = $tk"))
        fill!(r, 0)
        place!(r, sd, rs)
        held = split_predictor_samples(node, predictor, p, tk)
        lag = IdDict()
        y = copy(yn)
        for j in 1:count
            a = t + (j - 1) * τ
            b = j == count ? t + dk : t + j * τ
            with_step_start(a) do
                split_lag_samples!(held, lag, carry, y, p, a, j == 1)
                for leaf in node.fast
                    nf += split_fast_step(leaf, y, p, a, b - a, r)
                end
                all(isfinite, view(y, node.fast_dofs)) ||
                    throw(RunFailure("Unstable", "split_explicit $(node.id): nonfinite fast state at t = $b"))
                split_carry_samples!(held, carry, y, p, b)
                if sample !== nothing
                    for d in node.fast_dofs
                        sample[d] = y[d]
                    end
                    split_average_samples!(averages, scalar, params, sample, b)
                end
            end
        end
        with_step_start(tk) do
            for ((op, _), pp) in zip(scalar, params)
                split_scalar_samples!(op, starts, averages, count)
                rhs!(op, r, predictor, pp, tk)
                nf += 1
            end
            for d in node.slow_only
                y[d] = yn[d] + dk * r[d]
            end
            if k == 3 && !isempty(node.finish_last)
                fill!(r, 0)
                for (op, b) in node.finish_last
                    rhs!(op, r, predictor, apply_bindings(p, b, dk, dk, macro_dt), tk)
                    nf += 1
                end
                y .+= dk .* r
            end
        end
        all(isfinite, y) || throw(RunFailure("Unstable", "split_explicit $(node.id): nonfinite stage result at t = $tk"))
        predictor = y
    end
    commit_frozen!(slow.ops)
    return predictor, nf
end

function advance!(run::Run, ctx::ExecCtx, node::SplitNode, u, ta::Float64, tb::Float64)
    y, nf = split_step(node, u, _params(run, ctx), ta, tb - ta, ctx.Δmacro)
    if ctx.mode isa ForwardMode && ctx.mode.tape === run.tape
        run.accepted += 1
        run.nf += nf
    end
    return y
end

function split_sample_policy(h, entry, name, docs, layout, pnames)
    function indices(key)
        return Int[
            something(findfirst(==(o), h.names)) for o in get(entry, key, String[])
        ]
    end
    lagged, carried = indices("lagged"), indices("carried")
    averaged, started = indices("averaged"), indices("step_start")
    earlier = vcat(lagged, carried)
    prior = if !isempty(earlier)
        names = h.names[setdiff(eachindex(h.names), earlier)]
        observed_eval(name, "lagged", docs[(name, "lagged")], layout, pnames; held = h, names)
    else
        nothing
    end
    return SplitSamples(lagged, carried, averaged, started, prior)
end

split_held(::AbstractOperator) = nothing
split_held(op::PlannedOperator) = op.held
function split_averages(op)
    h = split_held(op)
    return h !== nothing && !isempty(h.split.averaged)
end
set_split_samples!(h, values) = (task_local_storage(:esi_held_inputs)[h] = values)

function split_start_samples(node, u, p, t, Δ, macro_dt)
    values = IdDict()
    with_step_start(t) do
        for (op, bindings) in Iterators.flatten((node.scalar, node.scalar_last))
            h = split_held(op)
            (h === nothing || isempty(h.split.started) || haskey(values, h)) && continue
            pp = apply_bindings(p, bindings, Δ, Δ, macro_dt)
            values[h] = held_values(h, u, pp, t)
        end
    end
    return values
end

function split_predictor_samples(node, u, p, t)
    held = IdDict()
    with_step_start(t) do
        for leaf in node.fast
            op = only(leaf.ops.ops)
            h = split_held(op isa LeafOperator ? op.op : op)
            h === nothing || (held[h] = held_values(h, u, p, t))
        end
    end
    return held
end

function split_lag_samples!(held, lag, carry, y, p, t, first)
    for (h, predictor) in held
        policy = h.split
        values = copy(predictor)
        # Lagged evaluation reads only the predictor-held slots. Use a new
        # slot vector for every substep so the Jacobian cache sees the change.
        set_split_samples!(h, values)
        if !isempty(policy.lagged)
            current = held_values(h, y, p, t, policy.prior)[1:length(policy.lagged)]
            values[policy.lagged] = first ? current : lag[h]
            lag[h] = current
        end
        if !isempty(policy.carried)
            values[policy.carried] = get(() -> [zero(predictor[i]) for i in policy.carried], carry, h)
        end
    end
    return nothing
end

function split_carry_samples!(held, carry, y, p, t)
    for h in keys(held)
        isempty(h.split.carried) && continue
        values = held_values(h, y, p, t, h.split.prior)
        carry[h] = values[(length(h.split.lagged) + 1):end]
    end
    return nothing
end

function split_average_samples!(sums, scalar, params, u, t)
    for ((op, _), p) in zip(scalar, params)
        h = split_held(op)
        (h === nothing || isempty(h.split.averaged)) && continue
        samples = held_values(h, u, p, t)[h.split.averaged]
        if haskey(sums, h)
            for (sum, value) in zip(sums[h], samples)
                sum .+= value
            end
        else
            sums[h] = samples
        end
    end
    return nothing
end

function split_scalar_samples!(op, starts, sums, count)
    h = split_held(op)
    h === nothing && return nothing
    policy = h.split
    values = isempty(policy.started) ? Vector{Float64}[Float64[] for _ in h.names] : copy(starts[h])
    isempty(policy.averaged) || (values[policy.averaged] = [s ./ count for s in sums[h]])
    return set_split_samples!(h, values)
end


function split_forcing_epochs(n)
    epochs = forcing_epochs(n.slow.ops)
    for leaf in n.fast
        append!(epochs, forcing_epochs(leaf.ops))
    end
    for (op, _) in Iterators.flatten((n.scalar, n.scalar_last, n.finish_last))
        append!(epochs, forcing_epochs(op))
    end
    return epochs
end
