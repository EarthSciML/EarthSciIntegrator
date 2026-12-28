# Wicker–Skamarock RK3 with ordered forward–backward substeps (spec/methods.md §17).
const SPLIT_OPERATOR_PARTS = ("slow", "fast", "scalar", "scalar_last", "finish_last")
const SPLIT_SAMPLE_KEYS = ("hold", "lag", "carry", "average", "step_start")
const SPLIT_SAMPLE_FIELDS = ("held", "lagged", "carried", "averaged", "step_start")

split_names(body, part) = _as_list(get(body, part, String[]))
split_fast_algorithm(body) = get(get(body, "fast_alg", Dict()), "forward_backward", Dict())
split_after(body) = get(body, "implicit_after", [])
frozen_name(f) = f isa AbstractString ? String(f) : String(f["every"])

"""Check the roles against the named states (planner) or their DOFs (runtime)."""
function check_split_roles(invalid, body, writes_of; state_dofs = name -> (name,))
    ns = get(body, "substeps", nothing)
    (ns isa Integer && !(ns isa Bool) && ns > 0 && iseven(ns)) ||
        invalid("substeps must be a positive even integer so that ns/2 substeps span Δ/2", "substeps")
    # D199: a linearized θ-step needs the implicit vertical, and a stage
    # Jacobian a linearized θ-step.
    fb = split_fast_algorithm(body)
    get(fb, "implicit_solve", nothing) == "linearized" && get(fb, "vertical", nothing) == "explicit" &&
        invalid("implicit_solve \"linearized\" applies to vertical \"implicit\" only", "fast_alg", "forward_backward", "implicit_solve")
    get(fb, "jacobian", nothing) == "stage" && get(fb, "implicit_solve", nothing) != "linearized" &&
        invalid("jacobian \"stage\" needs implicit_solve \"linearized\"", "fast_alg", "forward_backward", "jacobian")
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
    used = Set(name for part in SPLIT_OPERATOR_PARTS for name in names(part))
    union!(used, frozen_name.(get(body, "frozen", [])))
    after_names = Set(entry["op"] for entry in split_after(body))
    for (i, name) in enumerate(names("frozen_first"))
        (name in used || name in after_names) &&
            invalid("frozen_first operator $name already has another role", pointer_keys("frozen_first", i)...)
        push!(used, name)
    end
    for (i, entry) in enumerate(split_after(body))
        at = ("implicit_after", i - 1)
        op, after = entry["op"], entry["after"]
        after in fast || invalid("implicit_after follows $after, which is not a fast operator", at..., "after")
        op in used && invalid("implicit_after operator $op already has another role", at..., "op")
        push!(used, op)
        own, followed = writes_of(op), writes_of(after)
        issubset(own, followed) || invalid("$op may write only states of the fast operator $after", at..., "op")
        for (k, name) in enumerate(get(entry, "reform", String[]))
            dofs = state_dofs(name)
            issubset(dofs, followed) || invalid("$after does not write reformed state $name", at..., "reform", k - 1)
            isdisjoint(dofs, own) || invalid("$op writes reformed state $name", at..., "reform", k - 1)
        end
    end
    return nothing
end

struct SplitImplicitAfter
    leaf::LeafNode
    reform::Vector{Int}
end

struct SplitNode <: Node
    id::String
    substeps::Int
    slow::LeafNode
    fast::Vector{LeafNode}
    scalar::Vector{Tuple{AbstractOperator, Bindings}}
    scalar_last::Vector{Tuple{AbstractOperator, Bindings}}
    finish_last::Vector{Tuple{AbstractOperator, Bindings}}
    frozen_first::Union{Nothing, LeafNode}
    hold_first::Vector{String}           # D197: hold entries zero after stage 1
    stage_maps::Vector{Tuple{AbstractMapOperator, Bindings}}
    implicit_after::Vector{Vector{SplitImplicitAfter}}
    reform_fast::Vector{Bool}
    fast_dofs::Vector{Int}
    slow_only::Vector{Int}
end

children(::SplitNode) = Node[]
nodekind(::SplitNode) = "split_explicit"
split_dofs(l::LeafNode, N) = l.state === nothing ? (1:N) : l.state.dofs

function build_split(body, prob, id, pools)
    keys_allowed = (
        SPLIT_OPERATOR_PARTS..., SPLIT_SAMPLE_KEYS..., "hold_first", "frozen", "frozen_first", "alg", "substeps", "fast_alg", "bind_dt",
        "scalar_bind_dt", "finish_bind_dt", "stage_map", "stage_map_bind_dt", "implicit_after", "implicit_after_bind_dt",
    )
    for key in keys(body)
        key in keys_allowed || throw(ConfigError("split_explicit $id: unknown key $key"))
    end
    get(body, "alg", nothing) == "WRF_RK3" || throw(ConfigError("split_explicit $id requires WRF_RK3"))
    fb = split_fast_algorithm(body)
    vertical, epssm = get(fb, "vertical", "implicit"), get(fb, "epssm", 0.1)
    vertical in ("implicit", "explicit") || throw(ConfigError("split_explicit $id: unknown vertical mode $vertical"))
    (epssm isa Real && !(epssm isa Bool) && 0 <= epssm <= 1) ||
        throw(ConfigError("split_explicit $id: epssm must be in [0, 1]"))
    # D199: the linearized θ-step and the stage Jacobian are Rust's only so
    # far; refuse them rather than run the converged θ-step in their place.
    isolve, jacobian = get(fb, "implicit_solve", "converged"), get(fb, "jacobian", "substep")
    isolve in ("converged", "linearized") ||
        throw(ConfigError("split_explicit $id: implicit_solve $(repr(isolve)) (\"converged\" or \"linearized\")"))
    jacobian in ("substep", "stage") ||
        throw(ConfigError("split_explicit $id: jacobian $(repr(jacobian)) (\"substep\" or \"stage\")"))
    isolve == "linearized" && vertical == "implicit" &&
        throw(UnsupportedError("split_explicit $id: implicit_solve \"linearized\" is implemented in Rust only (D199)"))
    function term(name)
        haskey(prob.operators, name) && !haskey(prob.algebraic, name) ||
            throw(ConfigError("split_explicit $id: $name is not a term operator"))
        return prob.operators[name]
    end
    if any(key -> !isempty(get(body, key, [])), SPLIT_SAMPLE_KEYS) && !all(o -> o isa PlannedOperator, values(prob.operators))
        throw(ConfigError("split_explicit $id: observed sampling requires planned operators"))
    end
    N = prob.N
    check_split_roles(body, name -> writes(term(name), N); state_dofs = name -> variable_dofs(prob, name)) do message, keys...
        throw(ConfigError("split_explicit $id ($(join(keys, '/'))): $message"))
    end
    slow_spec = Dict{String, Any}("leaf" => split_names(body, "slow"), "alg" => "ForwardEuler", "dt" => "step")
    haskey(body, "frozen") && (slow_spec["frozen"] = body["frozen"])
    slow = build_leaf(slow_spec, prob, "$id.slow", pools; split = true)
    first_names = split_names(body, "frozen_first")
    for name in first_names
        holds(term(name)) && throw(ConfigError("split_explicit $id: frozen_first operator $name has held inputs"))
    end
    first = if isempty(first_names)
        nothing
    else
        spec = Dict{String, Any}("leaf" => first_names, "alg" => "ForwardEuler", "dt" => "step")
        build_leaf(spec, prob, "$id.frozen_first", pools; split = true)
    end
    fast = LeafNode[]
    fast_dofs = Int[]
    fast_names = split_names(body, "fast")
    for name in fast_names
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
    map_names = split_names(body, "stage_map")
    after_names = [e["op"] for e in split_after(body)]
    for (key, names) in (("stage_map_bind_dt", map_names), ("implicit_after_bind_dt", after_names))
        for name in keys(get(body, key, Dict()))
            name in names || throw(ConfigError("split_explicit $id: $key names an operator $name outside its role"))
        end
    end
    maps = Tuple{AbstractMapOperator, Bindings}[]
    for name in map_names
        haskey(prob.maps, name) || throw(ConfigError("split_explicit $id: $name is not a map operator"))
        op = prob.maps[name]
        isempty(param_writes(op)) || throw(ConfigError("split_explicit $id: stage map $name writes parameters"))
        binds = get(get(body, "stage_map_bind_dt", Dict()), name, Dict())
        push!(maps, (op, _bindings(Dict("bind_dt" => binds), prob)))
    end
    after = [SplitImplicitAfter[] for _ in fast]
    for entry in split_after(body)
        name = entry["op"]
        spec = Dict{String, Any}("leaf" => name, "alg" => "BackwardEuler", "dt" => "step")
        spec["bind_dt"] = get(get(body, "implicit_after_bind_dt", Dict()), name, Dict())
        leaf = build_leaf(spec, prob, "$id.implicit_after.$name", pools; split = true)
        dofs = sort!(unique!(reduce(vcat, (variable_dofs(prob, v) for v in get(entry, "reform", String[])); init = Int[])))
        push!(after[findfirst(==(entry["after"]), fast_names)], SplitImplicitAfter(leaf, dofs))
    end
    reform_fast = [any(e -> !isempty(e.reform), entries) for entries in after]
    slow_writes = collect(split_dofs(slow, N))
    first === nothing || append!(slow_writes, split_dofs(first, N))
    for (op, _) in scalar
        append!(slow_writes, writes(op, N))
    end
    slow_only = sort!(setdiff(slow_writes, fast_dofs))
    hold_first = String.(split_names(body, "hold_first"))
    for o in hold_first
        o in split_names(body, "hold") || throw(ConfigError("split_explicit $id: hold_first names $o, which hold does not name"))
    end
    return SplitNode(id, Int(body["substeps"]), slow, fast, scalar, last, finish, first, hold_first, maps, after, reform_fast, sort!(fast_dofs), slow_only)
end

function split_implicit_result!(label, step, y, dofs, a)
    step.singular && throw(RunFailure("Singular", "split_explicit $label at t = $a"))
    step.newton_fail && throw(RunFailure("ConvergenceFailure", "split_explicit $label at t = $a"))
    all(isfinite, step.u) || throw(RunFailure("Unstable", "split_explicit $label produced a nonfinite state at t = $a"))
    place!(y, dofs, step.u)
    return step.nf
end

"""Freeze an additive tendency while preserving the fast leaf's Jacobian structure."""
function split_fast_step(leaf, y, p, a, h, tendency)
    bound = with_tolerances(with_background(leaf, y), y, p, a)
    dofs = split_dofs(bound, length(y))
    x = y[dofs]
    if bound.method isa ThetaMethod
        ctx = implicit_context(bound)
        constant = FrozenTendency(OperatorSum(()), tendency[dofs], ctx.structure)
        ops = OperatorSum((ctx.ops.ops..., constant))
        forced = ImplicitContext(ops, nothing, ops, ctx.ls, ctx.structure, ctx.tol)
        step = one_stage_step(bound.method, forced, x, p, a, h)
        return split_implicit_result!("fast operator $(only(leaf.opnames))", step, y, dofs, a)
    end
    dx = rhs!(bound.ops, tendency[dofs], x, p, a)
    for (i, d) in enumerate(dofs)
        y[d] = x[i] + h * dx[i]
    end
    return 1
end

function split_after_step!(entry, fast, y, base, r, p, a, b, macro_dt)
    leaf = with_background(entry.leaf, y)
    dofs = split_dofs(leaf, length(y))
    h = b - a
    pp = apply_bindings(p, leaf.bindings, h, h, macro_dt)
    leaf = with_tolerances(leaf, y, pp, a)
    step = method_step(leaf, nothing, pp, y[dofs], a, h, nothing, false)
    nf = split_implicit_result!("implicit_after operator $(only(leaf.opnames))", step, y, dofs, a)
    isempty(entry.reform) && return nf
    if !(fast.method isa ThetaMethod)
        # A forward step already formed these entries from its starting state.
        place!(y, entry.reform, view(base, entry.reform))
        return nf
    end
    θ = fast.method.theta
    fd = split_dofs(fast, length(y))
    current = rhs!(with_background(fast, y).ops, zeros(length(fd)), y[fd], p, b)
    previous = θ == 1 ? nothing : rhs!(with_background(fast, base).ops, zeros(length(fd)), base[fd], p, a)
    for d in entry.reform
        i = searchsortedfirst(fd, d)
        explicit = previous === nothing ? 0.0 : (1 - θ) * previous[i]
        y[d] = base[d] + h * (θ * current[i] + explicit + r[d])
        isfinite(y[d]) || throw(RunFailure("Unstable", "split_explicit $(leaf.id) produced a nonfinite reformed state at t = $b"))
    end
    return nf + 1 + (previous !== nothing)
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
    first = node.frozen_first
    first_dofs = first === nothing ? Int[] : split_dofs(first, N)
    first_tendency = zeros(length(first_dofs))
    nf = 0
    if first !== nothing
        with_step_start(t) do
            rhs!(with_background(first, yn).ops, first_tendency, yn[first_dofs], p, t)
        end
        nf += 1
    end
    starts = split_start_samples(node, yn, p, t, Δ, macro_dt)
    carry = IdDict()
    predictor = yn
    r = zeros(N)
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
        if k == 1
            for (i, d) in enumerate(first_dofs)
                r[d] += first_tendency[i]
                isfinite(r[d]) || throw(RunFailure("Unstable", "split_explicit $(node.id): nonfinite frozen_first tendency at t = $t"))
            end
        end
        held = split_predictor_samples(node, predictor, p, tk, (t + τ) - t, macro_dt)
        # D197: the hold_first entries are zero after the first stage.
        if k > 1 && !isempty(node.hold_first)
            for (h, (values, _)) in held
                for (i, o) in enumerate(h.names)
                    o in node.hold_first && (values[i] = zero(values[i]))
                end
            end
        end
        lag = IdDict()
        y = copy(yn)
        for j in 1:count
            a = t + (j - 1) * τ
            b = j == count ? t + dk : t + j * τ
            with_step_start(a) do
                split_lag_samples!(held, lag, carry, y, p, a, b - a, macro_dt, j == 1)
                for (i, leaf) in enumerate(node.fast)
                    base = node.reform_fast[i] && leaf.method isa ThetaMethod ? copy(y) : nothing
                    nf += split_fast_step(leaf, y, p, a, b - a, r)
                    if node.reform_fast[i] && base === nothing
                        base = copy(y)
                    end
                    for entry in node.implicit_after[i]
                        nf += split_after_step!(entry, leaf, y, base, r, p, a, b, macro_dt)
                    end
                end
                all(isfinite, view(y, node.fast_dofs)) ||
                    throw(RunFailure("Unstable", "split_explicit $(node.id): nonfinite fast state at t = $b"))
                split_carry_samples!(held, carry, y, p, b, b - a, macro_dt)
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
        with_step_start(t) do
            for (op, bindings) in node.stage_maps
                pp = apply_bindings(p, bindings, dk, dk, macro_dt)
                out = copy(y)
                mask = Vector{Bool}(undef, mask_length(op, N))
                apply!(op, out, mask, y, pp, t + dk, dk)
                all(isfinite, out) || throw(RunFailure("Unstable", "split_explicit $(node.id): stage map $(opname(op)) produced a nonfinite state at t = $(t + dk)"))
                y = out
            end
        end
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
split_held(op::LeafOperator) = split_held(op.op)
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

function split_predictor_samples(node, u, p, t, h, macro_dt)
    held = IdDict()
    with_step_start(t) do
        for i in eachindex(node.fast)
            leaves = Iterators.flatten(((node.fast[i],), (entry.leaf for entry in node.implicit_after[i])))
            for leaf in leaves
                inputs = split_held(only(leaf.ops.ops))
                inputs === nothing && continue
                pp = apply_bindings(p, leaf.bindings, h, h, macro_dt)
                held[inputs] = (held_values(inputs, u, pp, t), leaf.bindings)
            end
        end
    end
    return held
end

function split_lag_samples!(held, lag, carry, y, p, t, Δ, macro_dt, first)
    for (h, (predictor, bindings)) in held
        policy = h.split
        values = copy(predictor)
        # Lagged evaluation reads only the predictor-held slots. Use a new
        # slot vector for every substep so the Jacobian cache sees the change.
        set_split_samples!(h, values)
        if !isempty(policy.lagged)
            pp = apply_bindings(p, bindings, Δ, Δ, macro_dt)
            current = held_values(h, y, pp, t, policy.prior)[1:length(policy.lagged)]
            values[policy.lagged] = first ? current : lag[h]
            lag[h] = current
        end
        if !isempty(policy.carried)
            values[policy.carried] = get(() -> [zero(predictor[i]) for i in policy.carried], carry, h)
        end
    end
    return nothing
end

function split_carry_samples!(held, carry, y, p, t, Δ, macro_dt)
    for (h, (_, bindings)) in held
        isempty(h.split.carried) && continue
        pp = apply_bindings(p, bindings, Δ, Δ, macro_dt)
        values = held_values(h, y, pp, t, h.split.prior)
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
    n.frozen_first === nothing || append!(epochs, forcing_epochs(n.frozen_first.ops))
    for leaf in n.fast
        append!(epochs, forcing_epochs(leaf.ops))
    end
    for entry in Iterators.flatten(n.implicit_after)
        append!(epochs, forcing_epochs(entry.leaf.ops))
    end
    for (op, _) in Iterators.flatten((n.scalar, n.scalar_last, n.finish_last, n.stage_maps))
        append!(epochs, forcing_epochs(op))
    end
    return epochs
end
