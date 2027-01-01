# Algebraic equations, solving nodes and their pairing (spec/plan.md §5.9,
# §6.4; D120, D121, D122).

"""
    Residual

One algebraic equation of the flattened model (spec/plan.md §5.9.1): its id
and origin as EarthSciAST's stripped object gives them (`<prefix>.residual[j]`),
its owner for `components` selection, its flattened equation, its extents (the
shape of rhs − lhs), the names it references and the names it reads (those
with the observed definitions' names, transitively).
"""
struct Residual
    id::String
    origin::String
    owner::Union{String, Nothing}
    equation::Int
    lhs::ASTExpr
    rhs::ASTExpr
    extents::Vector{Int}
    refs::Vector{String}
    reads::Vector{String}
end

"""Whether flattened equation `eq` is an algebraic (implicit) equation: neither a state equation nor an observed's definition."""
function is_implicit_equation(flat, eq, lifted_shapes)
    lifted_variable(eq, lifted_shapes) === nothing || return false
    differentiated_variable(eq.lhs) === nothing || return false
    defined_observed(flat, eq) === nothing || return false
    return true
end

"""The names `e` references that are variables of `flat` (states, parameters, observeds)."""
_flat_names(flat, e) = [n for n in EarthSciAST.free_variables(e) if haskey(flat.state_variables, n) || haskey(flat.parameters, n) || haskey(flat.observed_variables, n)]

"""`names` with, transitively, the names the definitions of the observeds among them reference."""
function _flat_closure(flat, defs, names)
    out = Set{String}(names)
    queue = [n for n in out if haskey(flat.observed_variables, n)]
    while !isempty(queue)
        o = pop!(queue)
        for r in get(defs, o, ASTExpr[]), n in _flat_names(flat, r)
            n in out && continue
            push!(out, n)
            haskey(flat.observed_variables, n) && push!(queue, n)
        end
    end
    return out
end

"""
The solved unknowns (spec/plan.md §4): the algebraic unknowns of `flat` that
some algebraic equation reads, directly or through observeds.
"""
function solved_unknowns(flat, contributions, observed_defs)
    defs = Dict{String, Vector{ASTExpr}}(k => ASTExpr[v] for (k, v) in observed_defs)
    out = Set{String}()
    for eq in flat.equations
        is_implicit_equation(flat, eq, flat.lifted_shapes) || continue
        names = _flat_closure(flat, defs, vcat(_flat_names(flat, eq.lhs), _flat_names(flat, eq.rhs)))
        for n in names
            haskey(flat.algebraic_variables, n) && push!(out, n)
        end
    end
    return out
end

"""The extents of an expression side (spec/plan.md §5.9.1): `[]` for a scalar."""
function side_extents(m::PlanModel, e)
    if e isa VarExpr
        return haskey(m.shapes, e.name) ? Int[m.sizes[X] for X in m.shapes[e.name]] : Int[]
    elseif e isa OpExpr
        if e.op == "faq"
            return Int[_range_size(m, e.ranges[String(o)]) for o in something(e.output_idx, Any[]) if o isa AbstractString]
        elseif e.op == "index"
            return Int[]
        elseif e.op == "makearray"
            return Int[r[2] - r[1] + 1 for r in e.regions[1]]
        end
        for a in e.args
            x = side_extents(m, a)
            isempty(x) || return x
        end
    end
    return Int[]
end

function _range_size(m::PlanModel, r)
    r isa EarthSciAST.IndexSetRef && isempty(r.of) && return m.sizes[r.from]
    r isa AbstractDict && haskey(r, "from") && return m.sizes[String(r["from"])]
    r isa AbstractVector && length(r) == 2 && all(x -> x isa Integer || x isa IntExpr, r) &&
        return _int(r[2]) - _int(r[1]) + 1
    error("a faq range $r the planner does not read")
end

_int(x::Integer) = Int(x)
_int(x::IntExpr) = Int(x.value)

"""The algebraic equations of the model as [`Residual`](@ref)s, in flattened equation order (§5.9.1)."""
function build_residuals(m::PlanModel)
    flat = m.flat
    out = Residual[]
    count = Dict{String, Int}()
    for (i, eq) in enumerate(flat.equations)
        is_implicit_equation(flat, eq, flat.lifted_shapes) || continue
        contribs = m.contributions[i]
        (isempty(contribs) || isempty(contribs[1].origins)) && refuse(
            "term_origin_unknown", "/model", "algebraic equation $i of the flattened model has no origin"
        )
        o = contribs[1].origins[1]
        prefix = o.component !== nothing ? o.component : "coupling[$(o.coupling)]"
        j = count[prefix] = get(count, prefix, 0) + 1
        refs = sort!(unique!(vcat(referenced_names(m, eq.lhs), referenced_names(m, eq.rhs))))
        owner = if o.component !== nothing
            o.component
        else
            R = sort!(unique!([component_of(n) for n in refs]))
            length(R) == 1 ? R[1] : nothing
        end
        ext = side_extents(m, eq.rhs)
        isempty(ext) && (ext = side_extents(m, eq.lhs))
        push!(out, Residual("$prefix.residual[$j]", prefix, owner, i, eq.lhs, eq.rhs, ext, refs, observed_closure(m, refs)))
    end
    return out
end

"""The extents of variable `x` (`[]` for a scalar)."""
var_extents(m::PlanModel, x) = haskey(m.shapes, x) ? Int[m.sizes[X] for X in m.shapes[x]] : Int[]

# ---------------------------------------------------------------------------
# The residual written cell by cell (spec/plan.md §6.4)

"""The index names `_r1`, `_r2`, … of the cell-by-cell form."""
cell_names(d::Int) = ["_r$k" for k in 1:d]

"""
    residual_rhs(m, r, shape) -> JSON

The right-hand side of the state equation of the unknown paired with
residual `r`, whose shape (index-set names) is `shape` (§6.4): for a scalar,
`rhs − lhs` as they stand; for an array, a `faq` over `_r1, …` of each side
read at the cell. A side the planner cannot read at a cell is refused,
`unsupported_solve_pairing`, at `at`.
"""
function residual_rhs(m::PlanModel, r::Residual, shape::AbstractVector, at::AbstractString)
    isempty(shape) && return Dict{String, Any}("op" => "-", "args" => Any[_ser(r.rhs), _ser(r.lhs)])
    names = cell_names(length(shape))
    cell(e) = _cell_side(m, e, names, r, at)
    return Dict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => Any[names...],
        "ranges" => Dict{String, Any}(names[d] => Dict{String, Any}("from" => shape[d]) for d in eachindex(names)),
        "expr" => Dict{String, Any}("op" => "-", "args" => Any[cell(r.rhs), cell(r.lhs)])
    )
end

function _cell_side(m::PlanModel, e, names, r, at)
    side = _ser(e)
    any(n -> _json_mentions(side, n), names) && refuse(
        "unsupported_solve_pairing", at,
        "residual $(r.id) already uses an index name $(join(names, ", ")), which the cell-by-cell form binds (spec/plan.md §6.4)"
    )
    (e isa NumExpr || e isa IntExpr) && return side
    if e isa VarExpr
        isempty(var_extents(m, e.name)) && return side
        return Dict{String, Any}("op" => "index", "args" => Any[e.name, names...])
    end
    if e isa OpExpr && e.op == "faq"
        O = something(e.output_idx, Any[])
        all(o -> o isa AbstractString, O) && length(O) == length(names) || refuse(
            "unsupported_solve_pairing", at,
            "residual $(r.id): a faq side whose output indices are not one name per dimension of its unknown (spec/plan.md §6.4)"
        )
        ren = Dict{String, String}(String(O[d]) => names[d] for d in eachindex(O))
        body = _rename(side["expr"], ren)
        rest = Dict{String, Any}(k => v for (k, v) in side["ranges"] if !haskey(ren, k))
        isempty(rest) && return body
        haskey(side, "filter") && refuse("unsupported_solve_pairing", at, "residual $(r.id): a filtered reducing faq side (spec/plan.md §6.4)")
        return Dict{String, Any}("op" => "faq", "args" => Any[], "output_idx" => Any[], "ranges" => rest, "expr" => body)
    end
    isempty(side_extents(m, e)) && return side
    return refuse(
        "unsupported_solve_pairing", at,
        "residual $(r.id) has an array-valued side that is neither a name nor a faq; the planner does not read it at a cell (spec/plan.md §6.4)"
    )
end

_json_mentions(x::AbstractString, n) = x == n
_json_mentions(x::AbstractDict, n) = any(v -> _json_mentions(v, n), values(x)) || any(k -> k == n, keys(x))
_json_mentions(x::AbstractVector, n) = any(v -> _json_mentions(v, n), x)
_json_mentions(x, n) = false

"""Rename the index names `ren` in a serialized expression; a nested `faq` binding one of them shadows it."""
function _rename(x, ren::Dict{String, String})
    isempty(ren) && return x
    if x isa AbstractString
        return get(ren, x, x)
    elseif x isa AbstractVector
        return Any[_rename(v, ren) for v in x]
    elseif x isa AbstractDict
        if get(x, "op", nothing) == "faq"
            bound = Set{String}(String.(keys(something(get(x, "ranges", nothing), Dict()))))
            for o in something(get(x, "output_idx", nothing), Any[])
                o isa AbstractString && push!(bound, o)
            end
            ren = Dict{String, String}(k => v for (k, v) in ren if !(k in bound))
        end
        out = Dict{String, Any}()
        for (k, v) in x
            out[k] = k in ("op", "ranges", "output_idx", "units") ? v : _rename(v, ren)
        end
        return out
    end
    return x
end

# ---------------------------------------------------------------------------
# Solving nodes and the pairing (spec/plan.md §5.9.2–§5.9.6)

"""
    SolvingNode

A `solve` node, or a `coupled` node with algebraic operators (§5.9.2): its
schedule node, its algebraic operators in node order, its residual blocks in
order, its unknown blocks in code-point order, and, once paired, the unknown
of each residual block.
"""
mutable struct SolvingNode
    node::Any
    ops::Vector{String}
    residuals::Vector{Residual}
    unknowns::Vector{String}
    pairing::Vector{String}
end

is_bounded(m::PlanModel, z) = (v = m.flat.state_variables[z]; v.lb !== nothing || v.ub !== nothing)

"""The maximum flow of §5.9.3's network: source → residual k (its element count) → unknown j it reads → sink (its element count)."""
function block_flow(rcap::Vector{Int}, zcap::Vector{Int}, edges::Vector{Vector{Int}})
    nr, nz = length(rcap), length(zcap)
    n = nr + nz + 2
    S, T = n - 1, n
    cap = zeros(Int, n, n)
    big = sum(rcap; init = 0) + 1
    for k in 1:nr
        cap[S, k] = rcap[k]
        for j in edges[k]
            cap[k, nr + j] = big
        end
    end
    for j in 1:nz
        cap[nr + j, T] = zcap[j]
    end
    flow = 0
    while true
        prev = zeros(Int, n)
        prev[S] = S
        q = [S]
        while !isempty(q) && prev[T] == 0
            u = popfirst!(q)
            for v in 1:n
                (prev[v] == 0 && cap[u, v] > 0) || continue
                prev[v] = u
                push!(q, v)
            end
        end
        prev[T] == 0 && return flow
        f = typemax(Int)
        v = T
        while v != S
            f = min(f, cap[prev[v], v]); v = prev[v]
        end
        v = T
        while v != S
            cap[prev[v], v] -= f; cap[v, prev[v]] += f; v = prev[v]
        end
        flow += f
    end
    return flow
end

"""
    check_singular(m, sn, at)

§5.9.3: refuse `solve_structurally_singular` when the element counts differ
or the block network carries less than every unknown element.
"""
check_singular(m::PlanModel, sn::SolvingNode, at) = structural_test(m, sn.residuals, sn.unknowns, "node $(sn.node.id)", at)

"""
    structural_test(m, residuals, unknowns, what, at)

§5.9.3's test of residual blocks against unknown blocks, for a solving node
or a mapped operator (§5.9.8, D200), refused at `at`.
"""
function structural_test(m::PlanModel, residuals, unknowns, what, at)
    rcap = Int[prod(r.extents; init = 1) for r in residuals]
    zcap = Int[prod(var_extents(m, z); init = 1) for z in unknowns]
    NE, NZ = sum(rcap; init = 0), sum(zcap; init = 0)
    NE == NZ || refuse(
        "solve_structurally_singular", at,
        "$what has $NE residual elements and $NZ unknown elements (spec/plan.md §5.9.3)"
    )
    edges = [Int[j for (j, z) in enumerate(unknowns) if z in r.reads] for r in residuals]
    f = block_flow(rcap, zcap, edges)
    f < NZ && refuse(
        "solve_structurally_singular", at,
        "$what: no matching of its residuals with its unknowns can cover every unknown element (a maximum flow of $f of $NZ, spec/plan.md §5.9.3)"
    )
    return
end

"""The run config's operators with `mapped` (§5.9.8, D200), with their lists as written, in code-point order."""
mapped_operators(config) = [
    String(o) => String[String(z) for z in d["mapped"]]
        for (o, d) in sort!(collect(get(config, "operators", Dict{String, Any}())); by = first) if haskey(d, "mapped")
]

"""The run config's operators with `seeded` (§5.9.9, D207), with their lists as written, in code-point order."""
seeded_operators(config) = [
    String(o) => String[String(z) for z in d["seeded"]]
        for (o, d) in sort!(collect(get(config, "operators", Dict{String, Any}())); by = first) if haskey(d, "seeded")
]

"""
    check_seeded(ctx, nodes, first_solve)

§5.9.9's checks (D207), operators in code-point order: a seeded operator is
solved by `solve` nodes, not all of them with `warm_start: initial`, and
each entry is one of their unknowns, listed once, that some map node
writes. Then the map nodes in tree order: a solve node of each operator
whose seeded unknowns a map node writes runs after every run of it in the
same invocation (`seed_followed`).
"""
function check_seeded(ctx, nodes, first_solve)
    m = ctx.model
    written = Set{String}(
        String(t) for n in nodes if n.kind == "map" for t in get(get(ctx.maps, String(n.spec["map"]), Dict{String, Any}()), "writes", Any[])
    )
    seen = Dict{String, String}()
    for (o, list) in seeded_operators(ctx.config)
        at = jptr("/operators", o, "seeded")
        haskey(first_solve, o) || refuse(
            "seeded_unknown_invalid", at,
            "no solve node names operator $o; only the unknowns of an operator solve nodes solve can be seeded (D207)"
        )
        all(n -> n.kind != "solve" || String(n.spec["solve"]) != o || get(n.spec, "warm_start", "previous") == "initial", nodes) && refuse(
            "seeded_unknown_invalid", at,
            "every solve node of operator $o has warm_start initial, so none would start from a map's seed (D207)"
        )
        unknowns = node_unknowns(ctx, first_solve[o])
        for (i, z) in enumerate(list)
            zat = jptr(at, i - 1)
            name_kind(m, z) === nothing && refuse("name_unresolved", zat, "seeded unknown $z is not a name of the flattened model")
            is_solved(m, z) || refuse("name_wrong_kind", zat, "seeded unknown $z is not an algebraic unknown an algebraic equation reads")
            z in unknowns || refuse("seeded_unknown_invalid", zat, "$z is not an unknown of operator $o's solve nodes")
            haskey(seen, z) && refuse("seeded_unknown_invalid", zat, "$z is already seeded by operator $(seen[z])")
            z in written || refuse("seeded_unknown_invalid", zat, "no map node of the schedule writes $z")
            seen[z] = o
        end
    end
    for (i, n) in enumerate(nodes)
        n.kind == "map" || continue
        writes = get(get(ctx.maps, String(n.spec["map"]), Dict{String, Any}()), "writes", Any[])
        for o in sort!(unique!(String[seen[String(t)] for t in writes if haskey(seen, String(t))]))
            seed_followed(nodes, i, o) || refuse(
                "seeded_unknown_invalid", nptr(n, "map"),
                "map node $(n.id) writes seeded unknowns of operator $o, and no solve node of $o runs after every run of it in the same invocation (D207)"
            )
        end
    end
    return
end

"""
    seed_followed(nodes, i, o) -> Bool

Whether a `solve` node of operator `o` runs after every run of the map node
`nodes[i]` in the same invocation (§5.9.9, D207): one after it in tree order
(`nodes` is in tree order), not inside an `every` node that does not hold the
map node (it may not fire), and whose nearest common ancestor with the map
node is not a `strang` node (the map's child of the strang runs again after
the solve's).
"""
function seed_followed(nodes, i, o)
    m = nodes[i]
    inside(a, n) = startswith(n.path, a.path * ".")
    for s in nodes[(i + 1):end]
        (s.kind == "solve" && String(s.spec["solve"]) == o) || continue
        any(a -> a.kind == "every" && inside(a, s) && !inside(a, m), nodes) && continue
        common = filter(a -> inside(a, s) && inside(a, m), nodes)
        argmax(a -> length(a.path), common).kind == "strang" || return true
    end
    return false
end

"""
    check_mapped(ctx, nodes) -> Dict{String, String}

§5.9.8's checks (D200), operators in code-point order; each mapped unknown
with its operator.
"""
function check_mapped(ctx, nodes)
    m, ops = ctx.model, ctx.ops
    written = Set{String}(
        String(t) for n in nodes if n.kind == "map" for t in get(get(ctx.maps, String(n.spec["map"]), Dict{String, Any}()), "writes", Any[])
    )
    out = Dict{String, String}()
    for (o, list) in mapped_operators(ctx.config)
        at = jptr("/operators", o, "mapped")
        haskey(ops, o) && is_algebraic(ops[o]) || refuse(
            "mapped_unknown_invalid", at, "operator $o holds no algebraic equations; only an algebraic operator's unknowns can be mapped"
        )
        for n in nodes
            (n.kind == "solve" || n.kind == "coupled") || continue
            for (x, p) in operator_refs(n)
                x == o && refuse("mapped_unknown_invalid", p, "node $(n.id) solves operator $o, whose unknowns the run config maps (D200)")
            end
        end
        reads = Set{String}(z for r in ops[o].residuals for z in r.reads)
        for (i, z) in enumerate(list)
            zat = jptr(at, i - 1)
            name_kind(m, z) === nothing && refuse("name_unresolved", zat, "mapped unknown $z is not a name of the flattened model")
            is_solved(m, z) || refuse("name_wrong_kind", zat, "mapped unknown $z is not an algebraic unknown an algebraic equation reads")
            z in reads || refuse("mapped_unknown_invalid", zat, "the residuals of operator $o do not read $z")
            haskey(out, z) && refuse("mapped_unknown_invalid", zat, "$z is already mapped by operator $(out[z])")
            z in written || refuse("mapped_unknown_invalid", zat, "no map node of the schedule writes $z")
            out[z] = o
        end
        structural_test(m, ops[o].residuals, sort(list), "mapped operator $o", at)
    end
    return out
end

"""
A band's diagonal box (§5.9.4): per dimension the `(lo, hi)` of the rows at
which its column equals its row, or `nothing` when it is empty.
"""
function diagonal_box(b::AbstractDict)
    rows = b["rows"]
    ri, ci = b["row_idx"], b["col_idx"]
    contracted = Dict{String, Tuple{Int, Int}}(String(c[1]) => (Int(c[2]), Int(c[3])) for c in get(b, "contracted", Any[]))
    length(ri) == length(ci) == length(rows) || return nothing
    box = Tuple{Int, Int}[]
    for d in eachindex(rows)
        lo, hi = Int(rows[d][1]), Int(rows[d][2])
        r, c = ri[d], ci[d]
        if c isa AbstractString && r isa AbstractString && c == r
            # the whole range
        elseif c isa AbstractString && haskey(contracted, c)
            clo, chi = contracted[c]
            lo, hi = max(lo, clo), min(hi, chi)
        else
            k = integer_constant(c)
            k === nothing && return nothing
            if r isa AbstractString
                lo, hi = max(lo, k), min(hi, k)
            else
                ρ = integer_constant(r)
                (ρ !== nothing && ρ == k) || return nothing
            end
        end
        lo <= hi || return nothing
        push!(box, (lo, hi))
    end
    return box
end

"""An integer constant of a band index (§5.2.3), or `nothing`."""
function integer_constant(x)
    x isa Integer && return Int(x)
    x isa AbstractDict || return nothing
    op = get(x, "op", nothing)
    args = get(x, "args", Any[])
    vals = Int[]
    for a in args
        v = integer_constant(a)
        v === nothing && return nothing
        push!(vals, v)
    end
    try
        op == "+" && !isempty(vals) && return reduce(Base.checked_add, vals)
        op == "*" && !isempty(vals) && return reduce(Base.checked_mul, vals)
        op == "-" && length(vals) == 1 && return Base.checked_neg(vals[1])
        op == "-" && length(vals) == 2 && return Base.checked_sub(vals[1], vals[2])
    catch e
        e isa OverflowError && return nothing
        rethrow()
    end
    return nothing
end

"""Whether the union of `boxes` covers the block of extents `ext`, decided on breakpoints (§5.9.4)."""
function covers_block(boxes::Vector{Vector{Tuple{Int, Int}}}, ext::Vector{Int})
    isempty(ext) && return !isempty(boxes)
    isempty(boxes) && return false
    D = length(ext)
    cuts = [sort!(unique!(vcat(1, ext[d] + 1, [b[d][1] for b in boxes], [b[d][2] + 1 for b in boxes]))) for d in 1:D]
    cuts = [filter(c -> 1 <= c <= ext[d] + 1, cuts[d]) for d in 1:D]
    for cell in Iterators.product((1:(length(cuts[d]) - 1) for d in 1:D)...)
        p = [cuts[d][cell[d]] for d in 1:D]
        any(b -> all(b[d][1] <= p[d] <= b[d][2] for d in 1:D), boxes) || return false
    end
    return true
end

"""The probe's state for residual block `k` (§5.9.4)."""
residual_probe_state(k::Integer) = "$PROBE_COMPONENT.res_$k"

"""A `solve` node's `picard.freeze` observeds, in written order; empty for any other node."""
function picard_freeze(n)
    n.kind == "solve" || return String[]
    meth = n.spec["method"]
    haskey(meth, "picard") || return String[]
    return String[String(o) for o in meth["picard"]["freeze"]]
end

"""
    diagonal_pairs(b, ctx, sn) -> Vector{Vector{Int}}

§5.9.4: for each residual block, the unknown blocks (indices into
`sn.unknowns`) it forms a diagonal pair with, from one probe document of the
node's residuals.
"""
function diagonal_pairs(b, ctx, sn::SolvingNode, at)
    m = ctx.model
    cand = Vector{Vector{Int}}(undef, length(sn.residuals))
    probe = Tuple{Int, String}[]
    for (k, r) in enumerate(sn.residuals)
        cand[k] = Int[j for (j, z) in enumerate(sn.unknowns) if z in r.reads && var_extents(m, z) == r.extents]
        isempty(cand[k]) || push!(probe, (k, sn.unknowns[cand[k][1]]))
    end
    out = [Int[] for _ in sn.residuals]
    isempty(probe) && return out
    entries = residual_probe_bands(b, ctx, sn, probe, at)
    for (k, _) in probe
        row = residual_probe_state(k)
        for j in cand[k]
            boxes = Vector{Tuple{Int, Int}}[]
            for d in entries
                (d["row"] == row && d["col"] == sn.unknowns[j]) || continue
                box = diagonal_box(d)
                box === nothing || push!(boxes, box)
            end
            covers_block(boxes, sn.residuals[k].extents) && push!(out[k], j)
        end
    end
    return out
end

"""
The canonical pairing (§5.9.5): Kuhn's augmenting paths over the diagonal
pairs, residual blocks in order, candidates in the owner's component first
and then in code-point order. `nothing` when some residual block stays
unmatched.
"""
function canonical_pairing(m::PlanModel, sn::SolvingNode, diag::Vector{Vector{Int}})
    order = map(eachindex(sn.residuals)) do k
        own = sn.residuals[k].owner
        mine(j) = own !== nothing && component_of(sn.unknowns[j]) == own
        vcat(sort([j for j in diag[k] if mine(j)]; by = j -> sn.unknowns[j]), sort([j for j in diag[k] if !mine(j)]; by = j -> sn.unknowns[j]))
    end
    partner = zeros(Int, length(sn.unknowns))   # unknown → residual
    function augment(k, seen)
        for j in order[k]
            j in seen && continue
            push!(seen, j)
            if partner[j] == 0 || augment(partner[j], seen)
                partner[j] = k
                return true
            end
        end
        return false
    end
    for k in eachindex(sn.residuals)
        augment(k, Set{Int}()) || return nothing
    end
    pair = zeros(Int, length(sn.residuals))
    for (j, k) in enumerate(partner)
        k == 0 || (pair[k] = j)
    end
    return pair
end

"""
    ambiguous_bounded(nr, diag, pair, bounded) -> (j, comp) or nothing

§5.9.6's uniqueness test on the alternating graph: vertices `1:nr` the
residual blocks and `nr .+ (1:nz)` the unknown blocks, arcs from each
residual block to every diagonal partner it is not paired with and from
each unknown block to its paired residual block. The first unknown block
`j`, in index (code-point) order, that is bounded (`bounded[j]`) and lies in
a strongly connected component of more than one vertex, that is on some
alternating cycle, with that component's vertices in increasing order;
`nothing` when there is none.
"""
function ambiguous_bounded(nr::Integer, diag, pair, bounded::AbstractVector{Bool})
    nz = length(bounded)
    N = nr + nz
    partner = zeros(Int, nz)
    for (k, j) in enumerate(pair)
        partner[j] = k
    end
    succ = [Int[] for _ in 1:N]
    pred = [Int[] for _ in 1:N]
    arc(v, w) = (push!(succ[v], w); push!(pred[w], v))
    for k in 1:nr, j in diag[k]
        j == pair[k] || arc(k, nr + j)
    end
    for j in 1:nz
        partner[j] == 0 || arc(nr + j, partner[j])
    end
    function reach(v, nbr)
        seen = falses(N)
        seen[v] = true
        stack = [v]
        while !isempty(stack)
            for w in nbr[pop!(stack)]
                seen[w] && continue
                seen[w] = true
                push!(stack, w)
            end
        end
        return seen
    end
    for j in 1:nz
        bounded[j] || continue
        comp = findall(reach(nr + j, succ) .& reach(nr + j, pred))
        length(comp) > 1 && return (j, comp)
    end
    return nothing
end

"""
    pair_node!(b, ctx, sn)

§5.9.3–§5.9.6 for one solving node: the singularity test, the diagonal
pairs, the canonical pairing and its uniqueness for bounded unknowns.
"""
function pair_node!(b, ctx, sn::SolvingNode)
    m = ctx.model
    at = nptr(sn.node)
    check_singular(m, sn, at)
    diag = diagonal_pairs(b, ctx, sn, at)
    pair = canonical_pairing(m, sn, diag)
    pair === nothing && refuse(
        "unsupported_solve_pairing", at,
        "node $(sn.node.id) has no diagonal pairing of its residuals with its unknowns; an element-level matching is not yet specified (spec/plan.md §5.9.5)"
    )
    nr = length(sn.residuals)
    amb = ambiguous_bounded(nr, diag, pair, Bool[is_bounded(m, z) for z in sn.unknowns])
    if amb !== nothing
        j, comp = amb
        blocks = [v <= nr ? sn.residuals[v].id : sn.unknowns[v - nr] for v in comp]
        refuse(
            "solve_pairing_ambiguous", at,
            "node $(sn.node.id) can pair its residuals with its bounded unknowns more than one way: the bounded unknown $(sn.unknowns[j]) lies on an alternating cycle among $(join(blocks, ", ")), and the pairing decides the complementarity conditions (spec/plan.md §5.9.6)"
        )
    end
    sn.pairing = String[sn.unknowns[j] for j in pair]
    return sn
end

# ---------------------------------------------------------------------------
# The schedule's algebraic checks (spec/run-config.md §8 rules 18, 20;
# spec/plan.md §7.1)

"""The stiffly accurate methods a DAE may use (spec/run-config.md §4.3, D122)."""
const DAE_METHODS = ("Rodas3", "Rodas4", "Rodas5P", "TRBDF2", "Kvaerno3", "Kvaerno4")

"""Whether schedule node `n` is a solving node: a `solve` node, or a `coupled` node naming an algebraic operator."""
is_solving(ctx, n) = n.kind == "solve" || (n.kind == "coupled" && any(o -> haskey(ctx.ops, o) && is_algebraic(ctx.ops[o]), leaf_ops(n)))

"""The algebraic operators a solving node names, in its order."""
node_algebraic_ops(ctx, n) = n.kind == "solve" ? [String(n.spec["solve"])] : [o for o in leaf_ops(n) if is_algebraic(ctx.ops[o])]

"""A solving node's unknowns (§5.9.2), in code-point order: a `solve` node's `unknowns`; a DAE's, the solved unknowns its residuals read."""
function node_unknowns(ctx, n)
    n.kind == "solve" && return sort!(String.(collect(n.spec["unknowns"])))
    m = ctx.model
    return sort!(unique!([z for o in node_algebraic_ops(ctx, n) for r in ctx.ops[o].residuals for z in r.reads if is_solved(m, z)]))
end

"""The method objects of a solving node with their pointers: a `solve` node's `method`, a DAE's `initialize` when given."""
function node_methods(n)
    n.kind == "solve" && return [(n.spec["method"], "method")]
    return haskey(n.spec, "initialize") ? [(n.spec["initialize"], "initialize")] : Tuple{Any, String}[]
end

"""The method name of a written `linsolve` (a string or a one-key object), or `nothing`."""
linsolve_name(ls) = ls isa AbstractString ? String(ls) : ls isa AbstractDict && length(ls) == 1 ? String(first(keys(ls))) : nothing

"""
    check_dae_initialize(ctx, n)

`unsupported_dae_initialize` (rule 16): the consistent initialization of a
`coupled` node with two or more algebraic operators solves their unknowns
together, but the frozen documents (spec/plan.md §6.5) and the block
structure (§5.4) are per operator, so an `initialize` that needs them is
not specified: `picard`, `converged.rel_change`, a `scale` that names a
variable, or a block `linsolve`, checked in that order.
"""
function check_dae_initialize(ctx, n)
    length(node_algebraic_ops(ctx, n)) > 1 || return
    ini = get(n.spec, "initialize", nothing)
    ini isa AbstractDict || return
    why = "the consistent initialization of coupled node $(n.id), which holds more than one algebraic operator, "
    haskey(ini, "picard") && refuse(
        "unsupported_dae_initialize", nptr(n, "initialize", "picard"),
        why * "uses picard, whose frozen documents are per operator (spec/plan.md §6.5)"
    )
    haskey(get(ini, "converged", Dict{String, Any}()), "rel_change") && refuse(
        "unsupported_dae_initialize", nptr(n, "initialize", "converged", "rel_change"),
        why * "tests converged.rel_change, whose observed the per-operator frozen documents give (spec/plan.md §6.5)"
    )
    sc = get(ini, "scale", Dict{String, Any}())
    for z in sort!(String.(collect(keys(sc))))
        sc[z] isa AbstractString && refuse(
            "unsupported_dae_initialize", nptr(n, "initialize", "scale", z),
            why * "scales $z by the variable $(sc[z]); a referenced scale is read from one operator's documents"
        )
    end
    linsolve_name(get(ini, "linsolve", "auto")) in ("block_lu", "sparse_block_lu") && refuse(
        "unsupported_dae_initialize", nptr(n, "initialize", "linsolve"),
        why * "asks for a block linsolve; the block structure is per operator (spec/plan.md §5.4)"
    )
    return
end

"""
    check_algebraic_schedule(ctx, nodes)

Rule 19 in §7.1's order (operator kinds, the unknowns, the DAE methods and
bounds, the unspecified solve options), then rule 2 on the names a solve
method gives and rule 18's checks that need no derivative.
"""
function check_algebraic_schedule(ctx, nodes)
    m, ops = ctx.model, ctx.ops
    for n in nodes
        if n.kind == "solve"
            o = String(n.spec["solve"])
            is_algebraic(ops[o]) || refuse(
                "operator_kind_mismatch", nptr(n, "solve"),
                "solve node $(n.id) names operator $o, which holds right-hand-side terms, not algebraic equations"
            )
        elseif n.kind == "leaf" || is_split(n)
            refs = is_split(n) ? vcat(operator_refs(n), frozen_refs(n)) : operator_refs(n)
            for (o, p) in refs
                is_algebraic(ops[o]) && refuse(
                    "operator_kind_mismatch", p,
                    "$(n.kind) $(n.id) names algebraic operator $o; a solve node or a coupled node advances it"
                )
            end
        end
    end
    mapped = check_mapped(ctx, nodes)                   # §5.9.8 (D200)
    for n in nodes
        n.kind == "solve" || continue
        for (i, z) in enumerate(n.spec["unknowns"])
            at = nptr(n, "unknowns", i - 1)
            k = name_kind(m, String(z))
            k === nothing && refuse("name_unresolved", at, "solve unknown $z is not a name of the flattened model")
            is_solved(m, String(z)) || refuse("name_wrong_kind", at, "solve unknown $z is a $k, not an algebraic unknown an algebraic equation reads")
        end
    end
    # An unknown a `mapped` lists is provided by maps (D200).
    solver = Dict{String, String}(z => "the mapped list of operator $o" for (z, o) in mapped)
    # D201: the first solve node of each operator; a later one re-solves the
    # same unknowns.
    first_solve = Dict{String, Any}()
    for n in nodes
        is_solving(ctx, n) || continue
        if n.kind == "solve"
            o = String(n.spec["solve"])
            if haskey(first_solve, o)
                f = first_solve[o]
                node_unknowns(ctx, f) == node_unknowns(ctx, n) || refuse(
                    "solve_nodes_inconsistent", nptr(n, "unknowns"),
                    "solve node $(n.id) lists other unknowns of operator $o than solve node $(f.id) does; every solve node of an operator solves the same unknowns (D201)"
                )
                continue
            end
            first_solve[o] = n
        end
        for z in node_unknowns(ctx, n)
            haskey(solver, z) && refuse(
                "algebraic_unknown_solved_twice", nptr(n),
                "algebraic unknown $z is solved by $(solver[z]) and by node $(n.id)"
            )
            solver[z] = "node $(n.id)"
        end
    end
    for z in m.solved
        haskey(solver, z) || refuse(
            "algebraic_unknown_unsolved", "/model",
            "algebraic unknown $z is read by an algebraic equation, and no solve or coupled node solves it"
        )
    end
    check_seeded(ctx, nodes, first_solve)               # §5.9.9 (D207)
    for n in nodes
        (n.kind == "coupled" && is_solving(ctx, n)) || continue
        alg = get(n.spec, "alg", "auto")
        alg == "auto" || alg in DAE_METHODS || refuse(
            "dae_method_invalid", nptr(n, "alg"),
            "coupled node $(n.id) holds algebraic operators, an index-1 DAE, and $alg is not one of the stiffly accurate methods $(join(DAE_METHODS, ", "))"
        )
        haskey(n.spec, "imex") && refuse("dae_method_invalid", nptr(n, "imex"), "coupled node $(n.id) is an index-1 DAE; imex is not specified for it")
        for z in node_unknowns(ctx, n)
            is_bounded(m, z) && refuse(
                "unsupported_dae_bounds", nptr(n),
                "coupled node $(n.id) is an index-1 DAE with the bounded unknown $z; a complementarity DAE is not specified"
            )
        end
        check_dae_initialize(ctx, n)
    end
    for n in nodes, (meth, key) in node_methods(n)
        get(meth, "linesearch", "none") == "strong_wolfe" && refuse(
            "unsupported_solve_option", nptr(n, key, "linesearch"), "linesearch strong_wolfe is not specified in v1 (spec/methods.md §15.6)"
        )
        get(meth, "anderson", 0) > 0 && refuse(
            "unsupported_solve_option", nptr(n, key, "anderson"), "Anderson acceleration is not specified in v1 (spec/methods.md §15.6)"
        )
    end
    for n in nodes, (meth, key) in node_methods(n)
        rd = Set{String}(z for o in node_algebraic_ops(ctx, n) for r in ops[o].residuals for z in r.reads)
        function frozen_name(o, at, what)
            need_kind(m, o, :observed, at, what)
            return String(o) in rd || refuse("name_wrong_kind", at, "$what $o is not read by the residuals of node $(n.id) (spec/plan.md §6.5)")
        end
        if haskey(meth, "picard")
            for (i, o) in enumerate(meth["picard"]["freeze"])
                frozen_name(o, nptr(n, key, "picard", "freeze", i - 1), "frozen observed")
            end
        end
        # underrelax_frozen names picard.freeze observeds of a picard node (D139).
        for (i, a) in enumerate(get(meth, "recover", Any[]))
            (a isa AbstractDict && haskey(a, "underrelax_frozen")) || continue
            haskey(meth, "picard") || refuse(
                "unsupported_solve_option", nptr(n, key, "recover", i - 1, "underrelax_frozen"),
                "underrelax_frozen under-relaxes picard's frozen observeds; node $(n.id) has no picard method (D139)"
            )
            fr = String.(meth["picard"]["freeze"])
            for o in sort!(String.(collect(keys(a["underrelax_frozen"]))))
                o in fr || refuse(
                    "name_wrong_kind", nptr(n, key, "recover", i - 1, "underrelax_frozen", o),
                    "underrelax_frozen $o is not one of picard.freeze of node $(n.id) (D139)"
                )
            end
        end
        # Scale keys are unknowns of the node; values parameters or observeds (D125).
        zs = Set(node_unknowns(ctx, n))
        sc = get(meth, "scale", Dict{String, Any}())
        for z in sort!(String.(collect(keys(sc))))
            at = nptr(n, key, "scale", z)
            name_kind(m, z) === nothing && refuse("name_unresolved", at, "scale key $z is not a name of the flattened model")
            z in zs || refuse("name_wrong_kind", at, "scale key $z is not an unknown of node $(n.id)")
            v = sc[z]
            v isa AbstractString || continue
            k = name_kind(m, String(v))
            k === nothing && refuse("name_unresolved", at, "the scale $v of $z is not a name of the flattened model")
            k in (:parameter, :observed) || refuse("name_wrong_kind", at, "the scale $v of $z is a $k, not a parameter or an observed")
        end
        conv = get(meth, "converged", Dict{String, Any}())
        # A rel_change observed need only be an observed (§6.5).
        haskey(conv, "rel_change") && need_kind(m, conv["rel_change"], :observed, nptr(n, key, "converged", "rel_change"), "rel_change observed")
        # An l1_by norm names an index set of the rel_change observed (D137).
        nm = get(conv, "norm", "l2")
        if nm isa AbstractDict
            at = nptr(n, key, "converged", "norm", "l1_by")
            X = String(nm["l1_by"])
            haskey(m.sizes, X) || refuse("name_unresolved", at, "l1_by $X is not an index set of the flattened model")
            o = String(conv["rel_change"])
            sh = observed_shape(m, o)
            X in sh || refuse(
                "name_wrong_kind", at, "l1_by $X is not an index set of the rel_change observed $o, of shape $sh"
            )
        end
    end
    for n in nodes
        n.kind == "solve" || continue
        zs = node_unknowns(ctx, n)
        any(z -> is_bounded(m, z), zs) || continue
        conv = get(n.spec["method"], "converged", Dict{String, Any}())
        haskey(conv, "rel_change") && refuse(
            "solve_bounds_invalid", nptr(n, "method", "converged", "rel_change"),
            "solve node $(n.id) has a bounded unknown, which converges on its reformulated residual only (spec/run-config.md §4.10)"
        )
        for (i, z) in enumerate(n.spec["unknowns"])
            v = m.flat.state_variables[String(z)]
            for bnd in (v.lb, v.ub)
                bnd isa AbstractString || continue
                reads = observed_closure(m, [String(bnd)])
                any(y -> y in zs, reads) && refuse(
                    "solve_bounds_invalid", nptr(n, "unknowns", i - 1),
                    "the bound $bnd of $z is, or depends on, an unknown of solve node $(n.id), so it would move during the solve"
                )
            end
        end
    end
    # §5.9.7 (D125, D171): a bound is a number, a parameter or an observed;
    # an observed that reads states (none of the node's unknowns, rule 18
    # above) is evaluated at the frozen state, and refused under `adjoint`,
    # whose reverse pass sends a bound's cotangent to the parameters only.
    for n in nodes
        n.kind == "solve" || continue
        for (i, z) in enumerate(n.spec["unknowns"])
            v = m.flat.state_variables[String(z)]
            for bnd in (v.lb, v.ub)
                bnd isa AbstractString || continue
                state_free(m, String(bnd)) && continue
                name_kind(m, String(bnd)) === :observed || refuse(
                    "unsupported_bound_reference", nptr(n, "unknowns", i - 1),
                    "the bound $bnd of $z is a state; a bound names a number, a parameter or an observed (spec/plan.md §5.9.7)"
                )
                haskey(ctx.config, "adjoint") && refuse(
                    "unsupported_bound_reference", nptr(n, "unknowns", i - 1),
                    "the bound $bnd of $z depends on a state, and the run has an adjoint; the derivative of a bound with respect to the state is a later addition (spec/plan.md §5.9.7, D171)"
                )
            end
        end
    end
    # Rule 18 (D125, D169): a scale names a parameter or an observed that
    # depends on no unknown of its solve node (a `solve` node's scale may
    # read the frozen states), scalar or of the unknown's shape.
    for n in nodes, (meth, key) in node_methods(n)
        sc = get(meth, "scale", Dict{String, Any}())
        for z in sort!(String.(collect(keys(sc))))
            v = sc[z]
            v isa AbstractString || continue
            at = nptr(n, key, "scale", z)
            if name_kind(m, String(v)) === :observed
                reads = observed_closure(m, [String(v)])
                moving = n.kind == "solve" ? any(y -> y in String.(n.spec["unknowns"]), reads) :
                    any(y -> is_state(m, y), reads)
                moving && refuse(
                    "solve_scale_invalid", at, "the scale $v of $z is an observed that depends on an unknown of node $(n.id); a scale is evaluated once per invocation, from the frozen state (spec/run-config.md §4.10)"
                )
            end
            sh = _name_shape(m, String(v))
            isempty(sh) || sh == get(m.shapes, z, String[]) || refuse(
                "solve_scale_invalid", at, "the scale $v of $z has the shape $(sh), neither scalar nor $z's $(get(m.shapes, z, String[]))"
            )
        end
    end
    # Rule 18 (D310): `newton.chord: "subcycle"` keeps the Jacobian for an
    # invocation of the subcycle around the solve node, so there must be one.
    for n in nodes, (meth, key) in node_methods(n)
        own = n.kind == "solve" && occursin("/subcycle/", nptr(n, key))
        methods = Any[(meth, (key,), own)]
        for (i, r) in enumerate(get(meth, "recover", Any[]))
            r isa AbstractDict && haskey(r, "method") && push!(methods, (r["method"], (key, "recover", i - 1, "method"), false))
        end
        for (mm, at, allowed) in methods
            allowed || get(get(mm, "newton", Dict{String, Any}()), "chord", false) != "subcycle" || refuse(
                "solve_chord_invalid", nptr(n, at..., "newton", "chord"),
                "newton.chord \"subcycle\" of node $(n.id) is not in the method of a solve node inside a subcycle; it keeps the Jacobian for one invocation of that subcycle (spec/run-config.md §4.10)"
            )
        end
    end
    check_relax(ctx, nodes)
    # The solve nodes of one operator share their frozen observeds (D201),
    # apart from each node's last_pass observeds (D221, §6.5).
    first = Dict{String, Any}()
    for n in nodes
        n.kind == "solve" || continue
        o = String(n.spec["solve"])
        frozen = node_frozen(ctx, n; include_last_pass = false)
        if haskey(first, o)
            f, ff = first[o]
            ff == frozen || refuse(
                "solve_nodes_inconsistent", nptr(n, "method"),
                "solve node $(n.id)'s method names the frozen observeds $(frozen[1]) of operator $o, and solve node $(f.id)'s names $(ff[1]); every solve node of an operator names the same ones (picard freeze, rel_change, scale, bounds, relax), since its frozen documents serve them all (D201)"
            )
        else
            first[o] = (n, frozen)
        end
    end
    return nothing
end

"""The parts of a `relax` method that name observeds (spec/methods.md §15.9, D173), in the frozen documents' order."""
const RELAX_PARTS = ("capacity", "measure", "snap", "stop")

"""
    check_relax(ctx, nodes)

Rules 2, 16 and 18 on `relax` (D173): its maps take unknowns of its solve
node to observeds, scalar or of the unknown's shape, and `capacity` names
every unknown; `relax` is a solve node's method, takes no `scale`,
`step_scope` or `converged.rel_change`, and no `adjoint`; `on_maxiter`
`accept` is relax's alone.
"""
function check_relax(ctx, nodes)
    m = ctx.model
    for n in nodes, (meth, key) in node_methods(n)
        get(meth, "on_maxiter", "fail") == "accept" && !haskey(meth, "relax") && refuse(
            "solve_relax_invalid", nptr(n, key, "on_maxiter"),
            "on_maxiter accept keeps an unconverged iterate, which only a relax method allows; node $(n.id) (spec/methods.md §15.9, D173)"
        )
        haskey(meth, "relax") || continue
        rx = meth["relax"]
        n.kind == "solve" || refuse(
            "solve_relax_invalid", nptr(n, key, "relax"),
            "relax is a solve node's method; node $(n.id) is a coupled node's initialize (spec/methods.md §15.9, D173)"
        )
        for k in ("scale", "step_scope")
            haskey(meth, k) && refuse(
                "solve_relax_invalid", nptr(n, key, k),
                "relax takes no $k; its steps are fractions of its capacity (spec/methods.md §15.9, D173)"
            )
        end
        haskey(get(meth, "converged", Dict{String, Any}()), "rel_change") && refuse(
            "solve_relax_invalid", nptr(n, key, "converged", "rel_change"),
            "relax converges on its measure, converged.residual (spec/methods.md §15.9, D173)"
        )
        zs = node_unknowns(ctx, n)
        for part in RELAX_PARTS
            mp = get(rx, part, nothing)
            mp isa AbstractDict || continue
            for z in sort!(String.(collect(keys(mp))))
                at = nptr(n, key, "relax", part, z)
                name_kind(m, z) === nothing && refuse("name_unresolved", at, "relax $part key $z is not a name of the flattened model")
                z in zs || refuse("name_wrong_kind", at, "relax $part key $z is not an unknown of node $(n.id)")
                v = String(mp[z])
                need_kind(m, v, :observed, at, "the relax $part of $z")
                sh = observed_shape(m, v)
                isempty(sh) || sh == get(m.shapes, z, String[]) || refuse(
                    "solve_relax_invalid", at, "the relax $part $v of $z has the shape $(sh), neither scalar nor $z's $(get(m.shapes, z, String[]))"
                )
            end
        end
        # D221: last_pass takes states that are no algebraic unknown to
        # observeds of the same shape.
        lp = get(rx, "last_pass", nothing)
        if lp isa AbstractDict
            for y in sort!(String.(collect(keys(lp))))
                at = nptr(n, key, "relax", "last_pass", y)
                name_kind(m, y) === nothing && refuse("name_unresolved", at, "relax last_pass key $y is not a name of the flattened model")
                (is_state(m, y) && !is_solved(m, y)) || refuse(
                    "name_wrong_kind", at,
                    "relax last_pass key $y of node $(n.id) is not a state that no solve has as an unknown (spec/methods.md §15.9, D221)"
                )
                v = String(lp[y])
                need_kind(m, v, :observed, at, "the relax last_pass of $y")
                sh = observed_shape(m, v)
                want = get(m.shapes, y, String[])
                sh == want || refuse(
                    "solve_relax_invalid", at,
                    "the relax last_pass $v of $y has the shape $(sh), not $y's $(want) (spec/methods.md §15.9, D221)"
                )
            end
        end
        # D174: the groups' index sets, each in every unknown's shape.
        seen = Set{String}()
        for (i, x) in enumerate(get(rx, "group", Any[]))
            at = nptr(n, key, "relax", "group", string(i - 1))
            x = String(x)
            haskey(m.sizes, x) || refuse("name_unresolved", at, "relax group $x is not an index set of the model")
            x in seen && refuse("solve_relax_invalid", at, "relax group names the index set $x twice (spec/methods.md §15.9, D174)")
            push!(seen, x)
            for z in sort(zs)
                x in get(m.shapes, z, String[]) || refuse(
                    "solve_relax_invalid", at,
                    "relax group $x is not in the shape of the unknown $z of node $(n.id) (spec/methods.md §15.9, D174)"
                )
            end
        end
        cap = get(rx, "capacity", Dict{String, Any}())
        for z in sort(zs)
            haskey(cap, z) || refuse(
                "solve_relax_invalid", nptr(n, key, "relax", "capacity"),
                "relax capacity names no observed for the unknown $z of node $(n.id) (spec/methods.md §15.9, D173)"
            )
        end
        haskey(ctx.config, "adjoint") && refuse(
            "unsupported_relax_adjoint", nptr(n, key, "relax"),
            "solve node $(n.id) relaxes, and the run has an adjoint; a relax iterate need not solve the residual, so the implicit-function adjoint does not apply (spec/methods.md §15.9, D173)"
        )
    end
    return nothing
end

"""Whether `name` is a parameter, or an observed that depends on no state directly or through other observeds (D125)."""
state_free(m::PlanModel, name::String) = is_param(m, name) ||
    (name_kind(m, name) === :observed && !any(y -> is_state(m, y), observed_closure(m, [name])))

"""The plan's `bounds` of an algebraic operator (§5.9.7): per bounded paired unknown its `lb` and `ub`; `nothing` when none is bounded."""
function bounds_json(m::PlanModel, op)
    out = Dict{String, Any}()
    for z in unique(op.pairing)
        v = m.flat.state_variables[z]
        b = Dict{String, Any}()
        v.lb === nothing || (b["lb"] = v.lb)
        v.ub === nothing || (b["ub"] = v.ub)
        isempty(b) || (out[z] = b)
    end
    return isempty(out) ? nothing : out
end

# ---------------------------------------------------------------------------
# The algebraic structure (spec/plan.md §4 "Order of refusals" item 5)

"""
    algebraic_structure!(ctx, root)

For each solving node in tree order its pairing (§5.9.3–§5.9.6), then each
algebraic operator's class, pass 3 and pass 4 on its residual document, in
code-point order, then rule 18's sign check (§5.9.7).
"""
function algebraic_structure!(ctx, root)
    b = ctx.backend
    nodes = SolvingNode[]
    ungrouped_relax = Set{String}()
    for n in allnodes(root)
        is_solving(ctx, n) || continue
        names = node_algebraic_ops(ctx, n)
        if is_relax(n) && !haskey(n.spec["method"]["relax"], "group")
            union!(ungrouped_relax, names)
        end
        sn = SolvingNode(n, names, Residual[r for o in names for r in ctx.ops[o].residuals], node_unknowns(ctx, n), String[])
        pair_node!(b, ctx, sn)
        frozen, nfreeze = node_frozen(ctx, n)
        i = 0
        for o in names
            op = ctx.ops[o]
            op.pairing = sn.pairing[(i + 1):(i + length(op.residuals))]
            i += length(op.residuals)
            # The first node supplies the shared observeds, followed by
            # last_pass observeds in schedule order (D221).
            union!(op.frozen, frozen)
            op.nfreeze = nfreeze
            # D245: a relax pass reads the residual and the frozen observeds
            # at one iterate, from one document.
            op.frozen_gives_residual |= is_relax(n)
        end
        push!(nodes, sn)
    end
    m = ctx.model
    for o in sort!([k for (k, op) in ctx.ops if is_algebraic(op)])
        op = ctx.ops[o]
        isempty(op.pairing) && continue          # rule 5 refused an operator no node advances
        op.writes = sort!(unique(op.pairing))
        op.reads = observed_closure(m, reduce(vcat, (r.refs for r in op.residuals); init = String[]))
        # Ungrouped relaxation stops at the original cell boundary, even
        # when another solve node shares the operator's structure.
        op.structure = operator_structure(b, ctx, op, false, !(o in ungrouped_relax))
    end
    # D201: an operator's solve nodes share its pairing, so it is checked at
    # the first.
    checked = Set{String}()
    for sn in nodes
        sn.node.kind == "solve" || continue
        o = String(sn.node.spec["solve"])
        o in checked && continue
        push!(checked, o)
        check_bounds_sign(b, ctx, sn)
    end
    return nodes
end

"""
§5.9.7: at each sampled state, every element of a bounded unknown has a
diagonal Jacobian entry of its paired residual that is not positive; else
`solve_bounds_sign` at the unknown's entry of the node.
"""
function check_bounds_sign(b, ctx, sn::SolvingNode)
    m = ctx.model
    bounded = [z for z in sn.unknowns if is_bounded(m, z)]
    isempty(bounded) && return
    written = String.(collect(sn.node.spec["unknowns"]))
    L = layout!(b, ctx)
    for o in sn.ops
        op = ctx.ops[o]
        B = jac_built!(b, ctx, op)
        a = b.ops[o]
        for (s, (t, u)) in enumerate(samples!(b, ctx))
            J = band_jacobian(B, a.points, u, t, sample_forcing(b, ctx, s))
            for z in op.pairing
                z in bounded || continue
                n = prod(L.extents[z]; init = 1)
                for i in 1:n
                    d = L.offset[z] + i
                    v = get(J, (d, d), 0.0)
                    v > 0 && refuse(
                        "solve_bounds_sign", nptr(sn.node, "unknowns", findfirst(==(z), written) - 1),
                        "the residual paired with $(L.names[d]) has the positive diagonal derivative $v at t = $t; the residual of lhs ~ rhs is rhs - lhs, the pseudo-time rate of its unknown (spec/run-config.md §4.10)"
                    )
                end
            end
        end
    end
    return
end

"""
The probe bands of §5.9.4 for the residual blocks `probe` (`(k, shape-giving
unknown)` pairs) of node `sn`, as `serialize_band` dictionaries without
`coef`. For a `picard` node the probe holds its `freeze` observeds, as its
frozen Jacobian document does (§6.5): the structure the iteration solves
(D134).
"""
function residual_probe_bands(b, ctx, sn::SolvingNode, probe, at)
    m = ctx.model
    res = [(k, sn.residuals[k]) for (k, _) in probe]
    shapes = [get(m.shapes, z, String[]) for (_, z) in probe]
    doc = residual_probe_document(m, res, shapes, at)
    freeze = picard_freeze(sn.node)
    if !isempty(freeze)
        ren = Dict{String, String}(String(o) => frozen_state(k) for (k, o) in enumerate(freeze))
        _rename_refs!(doc["models"], ren)
        v = component_model!(doc["models"], FROZEN_COMPONENT)
        for (k, o) in enumerate(freeze)
            x = frozen_state(k)
            v["variables"][last_segment(x)] = frozen_declaration(m, String(o))
            push!(v["equations"], Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t"), "rhs" => frozen_zero(m, String(o))))
        end
    end
    d = DerivedDocument(doc)
    return Dict{String, Any}[band_json(en) for en in document_bands(d.flat, "the residuals of node $(sn.node.id)"; coefficients = false)]
end

# ---------------------------------------------------------------------------
# Resolved solve nodes (spec/plan.md §7.1)

"""A solve method (or a DAE's `initialize`) with every option this spec defaults (§7.1)."""
function resolve_method(ctx, meth::AbstractDict, op)
    out = Dict{String, Any}()
    if haskey(meth, "ptc")
        p = meth["ptc"]
        g = get(p, "growth", 2.0)
        out["ptc"] = Dict{String, Any}("dt0" => Float64(get(p, "dt0", 1.0e-3)), "growth" => g == "uncapped" ? "uncapped" : Float64(g))
        haskey(p, "dt_min") && (out["ptc"]["dt_min"] = Float64(p["dt_min"]))  # D234: only when given
        haskey(p, "step_limit") && (out["ptc"]["step_limit"] = Float64(p["step_limit"]))  # D313
    elseif haskey(meth, "relax")
        out["relax"] = Dict{String, Any}(
            String(k) => Dict{String, Any}(String(z) => String(o) for (z, o) in v) for (k, v) in meth["relax"] if k != "group"
        )
        haskey(meth["relax"], "group") && (out["relax"]["group"] = Any[String(x) for x in meth["relax"]["group"]])
    elseif haskey(meth, "picard")
        out["picard"] = Dict{String, Any}("freeze" => Any[meth["picard"]["freeze"]...])
    else
        nw = get(meth, "newton", Dict{String, Any}())
        out["newton"] = Dict{String, Any}(k => v for (k, v) in nw)
    end
    out["linsolve"] = solve_linsolve(ctx, meth, op)
    haskey(meth, "ptc") || haskey(meth, "relax") || (out["linesearch"] = get(meth, "linesearch", "none"))
    c = get(meth, "converged", Dict{String, Any}("residual" => 1.0e-10))
    out["converged"] = Dict{String, Any}(k => v for (k, v) in c)
    nm = get(c, "norm", "l2")
    nm isa AbstractDict && (out["converged"]["norm"] = l1_by_norm(ctx.model, String(c["rel_change"]), String(nm["l1_by"])))
    out["maxiter"] = get(meth, "maxiter", 100)
    haskey(meth, "scale") && (out["scale"] = Dict{String, Any}(String(k) => v for (k, v) in meth["scale"]))
    haskey(meth, "step_scope") && (out["step_scope"] = String(meth["step_scope"]))
    haskey(meth, "on_maxiter") && (out["on_maxiter"] = String(meth["on_maxiter"]))
    haskey(meth, "recover") && (out["recover"] = Any[resolve_recover(a) for a in meth["recover"]])
    return out
end

"""
An `l1_by` norm resolved (§7.1, D137): with `stride` the product of the
extents of the observed's index sets before `X` and `count` the extent of
`X`, element `i` (0-based, column-major) of the observed lies in slice
`(i ÷ stride) mod count`.
"""
function l1_by_norm(m::PlanModel, o, X)
    sh = observed_shape(m, o)
    j = findfirst(==(X), sh)
    stride = prod(Int[m.sizes[Y] for Y in sh[1:(j - 1)]]; init = 1)
    return Dict{String, Any}("l1_by" => X, "stride" => stride, "count" => m.sizes[X])
end

"""A `recover` action as written, but a `{"method": M}` step with `M`'s method key, `linesearch` and `maxiter` defaulted (§7.1, D125)."""
function resolve_recover(a)
    a isa AbstractDict && haskey(a, "method") || return a
    mm = a["method"]
    out = Dict{String, Any}()
    if haskey(mm, "ptc")
        p = mm["ptc"]
        g = get(p, "growth", 2.0)
        out["ptc"] = Dict{String, Any}("dt0" => Float64(get(p, "dt0", 1.0e-3)), "growth" => g == "uncapped" ? "uncapped" : Float64(g))
        haskey(p, "dt_min") && (out["ptc"]["dt_min"] = Float64(p["dt_min"]))  # D234: only when given
        haskey(p, "step_limit") && (out["ptc"]["step_limit"] = Float64(p["step_limit"]))  # D313
    else
        out["newton"] = Dict{String, Any}(k => v for (k, v) in mm["newton"])
        out["linesearch"] = get(mm, "linesearch", "none")
    end
    out["maxiter"] = get(mm, "maxiter", 100)
    return Dict{String, Any}("method" => out)
end

"""A solve's `linsolve`: given (in object form), else by §5.5.3's table for the operator's class and structure, as if stiff."""
function solve_linsolve(ctx, meth, op)
    ls = get(meth, "linsolve", "auto")
    ls == "auto" || return linsolve_object(ls)
    s = op.structure
    if need_locality(op) === :pointwise && haskey(s, "block")
        # A cell block's size is its element count (D123).
        return _pointwise_linsolve(haskey(s["block"], "elements") ? length(s["block"]["elements"]) : length(s["block"]["vars"]))
    end
    return Dict{String, Any}("dense_lu" => Dict{String, Any}())
end

"""The resolved `solve` node (§7.1)."""
function resolve_solve(ctx, n)
    op = ctx.ops[String(n.spec["solve"])]
    zs = sort!(String.(collect(n.spec["unknowns"])))
    meth = resolve_method(ctx, n.spec["method"], op)
    resolve_relax_group!(ctx.model, zs, meth)
    return Dict{String, Any}(
        "id" => n.id, "solve" => String(n.spec["solve"]),
        "unknowns" => Any[zs...],
        "warm_start" => get(n.spec, "warm_start", "previous"),
        "method" => meth
    )
end

"""A `relax` method's `group_dims` (§7.1, D174): each unknown's 1-based positions in its shape of the `group` index sets, in `group`'s order."""
function resolve_relax_group!(m::PlanModel, zs, meth)
    rx = get(meth, "relax", nothing)
    rx isa AbstractDict && haskey(rx, "group") || return meth
    rx["group_dims"] = Dict{String, Any}(
        z => Any[findfirst(==(x), m.shapes[z]) for x in rx["group"]] for z in zs
    )
    return meth
end

"""The default consistent initialization of a DAE (spec/run-config.md §4.3)."""
const DEFAULT_INITIALIZE = Dict{String, Any}(
    "newton" => Dict{String, Any}(), "linesearch" => "backtracking",
    "converged" => Dict{String, Any}("residual" => 1.0e-10), "maxiter" => 100
)

# ---------------------------------------------------------------------------
# The frozen documents (spec/plan.md §6.5, D124)

"""Whether `n` is a solve node whose method is `relax` (D173)."""
is_relax(n) = n.kind == "solve" && haskey(n.spec["method"], "relax")

"""
A solving node's frozen observeds (§6.5, D124, D125), each once at its first
occurrence: picard's freeze (in written order), the rel_change observed, the
observeds its method's scale names (keys in code-point order), the
observeds its unknowns' bounds name (unknowns in code-point order, lb before
ub), then a relax method's observeds (capacity, measure, snap, stop, keys in
code-point order; D173) and, by default, its last_pass observeds (targets in
code-point order; D221). The second return value counts picard's freeze
observeds at the front of the list.
"""
function node_frozen(ctx, n; include_last_pass = true)
    meth = n.kind == "solve" ? n.spec["method"] : get(n.spec, "initialize", nothing)
    meth === nothing && return String[], 0
    m = ctx.model
    out = String[]
    add(o) = (o = String(o); o in out || push!(out, o); nothing)
    haskey(meth, "picard") && foreach(add, meth["picard"]["freeze"])
    nfreeze = length(out)
    rc = get(get(meth, "converged", Dict{String, Any}()), "rel_change", nothing)
    rc === nothing || add(rc)
    sc = get(meth, "scale", Dict{String, Any}())
    for z in sort!(String.(collect(keys(sc))))
        v = sc[z]
        v isa AbstractString && name_kind(m, String(v)) === :observed && add(v)
    end
    if n.kind == "solve"
        for z in sort!(String.(collect(n.spec["unknowns"])))
            sv = get(m.flat.state_variables, z, nothing)
            sv === nothing && continue
            for bnd in (sv.lb, sv.ub)
                bnd isa AbstractString && name_kind(m, String(bnd)) === :observed && add(bnd)
            end
        end
    end
    rx = get(meth, "relax", nothing)
    if rx isa AbstractDict
        for part in RELAX_PARTS
            mp = get(rx, part, nothing)
            mp isa AbstractDict || continue
            foreach(z -> add(mp[z]), sort!(String.(collect(keys(mp)))))
        end
        # D221: then its last_pass observeds, targets in code-point order.
        lp = include_last_pass ? get(rx, "last_pass", nothing) : nothing
        lp isa AbstractDict && foreach(y -> add(lp[y]), sort!(String.(collect(keys(lp)))))
    end
    return out, nfreeze
end

frozen_state(k::Integer) = "$FROZEN_COMPONENT.frozen_$k"

"""
    observed_shape(m, o) -> Vector{String}

The shape of observed `o`: its declared shape, or for an observed declared
without one the index sets its definition spans (`undeclared_axes`: a 0-D
component's coefficient lifted over a column by its couplings); empty for a
scalar. A held or frozen observed's state is declared with it (§5.4.1, §6.5),
so an undeclared array observed is held cell by cell, not as one scalar.
"""
observed_shape(m::PlanModel, o) = get(m.shapes, o, get(m.undeclared_axes, o, String[]))

"""The declaration of a frozen state for observed `o` (§6.5): its shape, `default` 0.0."""
function frozen_declaration(m::PlanModel, o)
    d = Dict{String, Any}("type" => "unknown", "default" => 0.0)
    shape = observed_shape(m, o)
    isempty(shape) || (d["shape"] = Any[shape...])
    return d
end

"""The zero right-hand side over observed `o`'s shape ([`observed_shape`](@ref))."""
function frozen_zero(m::PlanModel, o)
    shape = observed_shape(m, o)
    isempty(shape) && return 0.0
    return Dict{String, Any}(
        "op" => "makearray", "args" => Any[],
        "regions" => Any[Any[Any[1, m.sizes[X]] for X in shape]], "values" => Any[0.0]
    )
end

"""`D(frozen_k) = O_k`, an array observed read cell by cell (§6.5)."""
function frozen_rhs(m::PlanModel, o)
    shape = observed_shape(m, o)
    isempty(shape) && return o
    names = cell_names(length(shape))
    return Dict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => Any[names...],
        "ranges" => Dict{String, Any}(names[d] => Dict{String, Any}("from" => shape[d]) for d in eachindex(names)),
        "expr" => Dict{String, Any}("op" => "index", "args" => Any[o, names...])
    )
end

"""
    observed_document(m, name, observeds) -> DerivedDocument

§6.8 (D132): the document that evaluates `observeds`, built as §6.5's frozen
residual document: no terms, every state the zero right-hand side, and
`FrozenEval.frozen_m` holding the `m`-th observed. A map document (`name` the
map operator, `observeds` its sources in target order) or a limit document
(`name` the limit's observed, which is the one observed).
"""
function observed_document(m::PlanModel, name::AbstractString, observeds::Vector{String})
    extra = Any[(frozen_state(k), frozen_declaration(m, o), frozen_rhs(m, o)) for (k, o) in enumerate(observeds)]
    return DerivedDocument(_rhs_document(m, name, Term[], false; extra, extra_refs = observeds))
end

"""Rename every reference to the names of `ren` in the right-hand sides and operator bindings of a document's equations."""
function _rename_refs!(models::AbstractDict, ren::Dict{String, String})
    rn(x) = x isa AbstractString ? get(ren, x, x) : x isa AbstractVector ? Any[rn(v) for v in x] :
        x isa AbstractDict ? Dict{String, Any}(k => (k in ("op", "ranges", "output_idx", "units") ? v : rn(v)) for (k, v) in x) : x
    for (_, node) in models
        for eq in get(node, "equations", Any[])
            eq["rhs"] = rn(eq["rhs"])
        end
        haskey(node, "subsystems") && _rename_refs!(node["subsystems"], ren)
    end
    return models
end

"""
    frozen_documents!(b, ctx, op) -> Vector{(kind, DerivedDocument)}

An algebraic operator's frozen documents (§6.5): the frozen residual
document when its solving node names observeds, and the frozen Jacobian
document when that node is a picard solve; its band list is kept for the
plan entry's `frozen_bands`.
"""
function frozen_documents!(b, ctx, op)
    isempty(op.frozen) && return Any[]
    haskey(b.frozen, op.name) && return b.frozen[op.name]
    m = ctx.model
    extra = Any[(frozen_state(k), frozen_declaration(m, o), frozen_rhs(m, o)) for (k, o) in enumerate(op.frozen)]
    fr = DerivedDocument(_rhs_document(m, op.name, Term[], false; extra, extra_refs = op.frozen))
    # D245: under a relax node the emitted document also gives the residual;
    # the parameter product (§6.6) is of the observeds' document alone.
    emitted = op.frozen_gives_residual ? DerivedDocument(frozen_residual_with_residual(m, op, extra)) : fr
    docs = Any[("frozen_residual", emitted)]
    b.frozen_observeds[op.name] = fr
    if op.nfreeze > 0
        doc = residual_document(m, op.name, op)
        # Only picard's freeze observeds are held (§6.5).
        ren = Dict{String, String}(o => frozen_state(k) for (k, o) in enumerate(op.frozen) if k <= op.nfreeze)
        _rename_refs!(doc["models"], ren)
        v = component_model!(doc["models"], FROZEN_COMPONENT)
        for (k, o) in enumerate(op.frozen)
            x = frozen_state(k)
            v["variables"][last_segment(x)] = frozen_declaration(m, o)
            push!(v["equations"], Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t"), "rhs" => frozen_zero(m, o)))
        end
        src = DerivedDocument(doc)
        entries = document_bands(src.flat, "the frozen Jacobian of operator $(op.name)")
        b.frozen_bands[op.name] = Dict{String, Any}[band_json(en) for en in entries]
        push!(docs, ("frozen_jacobian", DerivedDocument(jacobian_document(src.flat, entries; data_sources = src.file.data_sources))))
    end
    return b.frozen[op.name] = docs
end

# ---------------------------------------------------------------------------
# The parameter products (spec/plan.md §6.6, D127)

"""The state-free observeds that bound the unknowns of `op` (D125), among its frozen observeds."""
function bound_observeds(ctx, op)
    m = ctx.model
    out = String[]
    for z in op.writes
        sv = get(m.flat.state_variables, z, nothing)
        sv === nothing && continue
        for bnd in (sv.lb, sv.ub)
            bnd isa AbstractString && String(bnd) in op.frozen && !(String(bnd) in out) && push!(out, String(bnd))
        end
    end
    return out
end

"""
The parameters `adjoint.wrt` names (§6.6, M4), in code-point order: the
scalar parameters other than data-fed ones that a `params:` entry matches
(`params:numeric`: those with a numeric default) and the array parameters
other than data-fed ones that a `fields:` entry matches, as §7.6 matches
them. A right-hand-side operator's parameter products have their columns,
except for parameters bound by `bind_dt`.
"""
function wrt_parameter_list(ctx, root)
    wrt_names_parameters(ctx.config) || return String[]
    root === nothing && (root = build_snode(ctx.config["schedule"], "root", "/schedule", false))
    m = ctx.model
    scalars = [p for p in m.params if !haskey(m.shapes, p) && !is_forcing(m, p)]
    arrays = [p for p in m.params if haskey(m.shapes, p) && !is_forcing(m, p)]
    out = Set{String}()
    for w in ctx.config["adjoint"]["wrt"]
        w == "u0" && continue
        prefix, pat = split(String(w), ':'; limit = 2)
        if prefix == "params" && pat == "numeric"
            union!(out, [p for p in scalars if m.flat.parameters[p].default isa Real])
        elseif prefix == "params"
            union!(out, [p for p in scalars if glob_match(pat, p)])
        elseif prefix == "fields"
            union!(out, [p for p in arrays if glob_match(pat, p)])
        end
    end
    setdiff!(out, adjoint_bound_parameters(ctx, root))
    return sort!(collect(out))
end

"""
§6.6: EarthSciASTDiff's `vjp` product on the parameters axis of the derived
document `src`, written as §6.2 writes the Jacobian document (no `ic`
equations, every state a `default`), and its io for the plan entry. With
`parameters`, the axis has only those columns (a right-hand-side
operator's: the parameters `adjoint.wrt` names, M4).
"""
function parameter_product(src; parameters = nothing)
    doc, io = EarthSciASTDiff.vjp_document(diff_flat(src.flat); wrt = :parameters, data_sources = src.file.data_sources, parameters)
    drop_ic!(doc["models"])
    default_states!(doc["models"])
    js = Dict{String, Any}(
        "lam" => Dict{String, Any}(String(k) => String(v) for (k, v) in io.lam),
        "vjp" => Dict{String, Any}(String(k) => String(v) for (k, v) in io.vjp),
    )
    return DerivedDocument(doc), js
end

"""
The data-fed parameters a `forcing:` entry of `adjoint.wrt` matches (§6.6,
§7.6, D286), in code-point order: the used ones, those of the plan's
`forcing`.
"""
function wrt_forcing_list(ctx)
    haskey(ctx.config, "adjoint") || return String[]
    fed = used_forcing(ctx.model)
    out = Set{String}()
    for w in ctx.config["adjoint"]["wrt"]
        startswith(String(w), "forcing:") || continue
        pat = String(w)[(length("forcing:") + 1):end]
        union!(out, [p for p in fed if glob_match(pat, p)])
    end
    return sort!(collect(out))
end

"""
    check_forcing_readers(ctx, forcing)

spec/plan.md §7.6, spec/run-config.md §8 rule 11 (D286): refuses a data-fed
parameter of `forcing` (a `forcing:` entry's match) that a reader without a
forcing product reads, as the author's schedule or equations call for it:
an algebraic operator's residual (a `solve` node's), or an
operator's held-values document (held inputs of the author's splitting,
§5.4.1). The optimization passes that move a reader into another document
(kept, handed) do not run with `adjoint`, so they never decide this. The
pointer is the first `wrt` entry that matches the parameter.
"""
function check_forcing_readers(ctx, forcing)
    isempty(forcing) && return nothing
    m = ctx.model
    readers = Tuple{String, String}[]
    for name in sort!(collect(keys(ctx.ops)))
        op = ctx.ops[name]
        is_algebraic(op) || continue
        for f in forcing_among(m, op.reads)
            f in forcing && push!(readers, (f, "the residual of algebraic operator $name"))
        end
    end
    for name in sort!(collect(keys(ctx.held)))
        reads = Set(observed_closure(m, ctx.held[name]))
        for f in forcing
            f in reads && push!(readers, (f, "the held inputs of operator $name"))
        end
    end
    isempty(readers) && return nothing
    param, reader = minimum(readers)
    ws = ctx.config["adjoint"]["wrt"]
    i = findfirst(w -> startswith(String(w), "forcing:") && glob_match(String(w)[(length("forcing:") + 1):end], param), ws)
    at = i === nothing ? "/adjoint/wrt" : jptr("/adjoint/wrt", i - 1)
    return refuse(
        "unsupported_forcing_adjoint", at,
        "$param is read by $reader, which has no forcing product: its gradient is not implemented (spec/adjoint.md §6.3)"
    )
end

const INITIAL_DOCUMENT = "derived/initial-condition.rhs.esm"
const INITIAL_VJP_DOCUMENT = "derived/initial-condition.vjp.esm"
const INITIAL_VJP_FORCING_DOCUMENT = "derived/initial-condition.vjp_forcing.esm"

"""
    initial_document(m, rhs) -> Dict

§6.15 (D287): the initial-condition document of the right-hand-side document
`rhs`, the same document with each state's equation `D(x)` set to its `ic`
expression, or to its zero right-hand side when it has none, and no `ic`
equations. Evaluated at ``t_0``, its right-hand side is the initial state the
`ic` equations give, so its products with respect to the parameters and the
data-fed parameters are those of the initial state.

The data-fed parameters the `ic` equations read are declared with their
`data` rule, with their sources' stubs (§6.3), even when no term of the
operator reads them: the document reads them, as the initial state does.
"""
function initial_document(m::PlanModel, rhs::AbstractDict)
    doc = deepcopy(rhs)
    for model in values(doc["models"])
        _initial_model!(m, model)
    end
    fed = sort!(String[n for n in ic_read_names(m.flat) if haskey(m.forcing, n)])
    for n in fed
        vars = component_model!(doc["models"], component_of(n))["variables"]
        haskey(vars, last_segment(n)) ||
            error("the initial-condition document: no declaration of $n, which an ic equation reads")
        vars[last_segment(n)]["update"] = forcing_update(m, n)
    end
    stubs = forcing_stubs(m, fed)
    if stubs !== nothing
        sources = get!(doc, "data_sources", Dict{String, Any}())
        for (k, v) in stubs
            haskey(sources, k) || (sources[k] = v)
        end
    end
    return doc
end

_lhs_op(e) = (l = e["lhs"]; l isa AbstractDict ? get(l, "op", nothing) : nothing)

function _initial_model!(m::PlanModel, model)
    eqs = get(model, "equations", nothing)
    if eqs !== nothing
        ics = Dict{String, Any}()
        for e in eqs
            _lhs_op(e) == "ic" || continue
            x = e["lhs"]["args"][1]
            x isa AbstractString || error("the initial-condition document: an ic equation of an element ($(e["lhs"]))")
            ics[String(x)] = e["rhs"]
        end
        filter!(e -> _lhs_op(e) != "ic", eqs)
        for e in eqs
            _lhs_op(e) == "D" || continue
            x = String(e["lhs"]["args"][1])
            e["rhs"] = haskey(ics, x) ? ics[x] : zero_rhs(m, x)
        end
    end
    for s in values(get(model, "subsystems", Dict{String, Any}()))
        _initial_model!(m, s)
    end
    return model
end

"""
    initial_condition!(b, ctx, derived, wrt_params, wrt_forcing)

§6.15 (D287): when an `ic` equation reads (through observeds, as D280
follows build-time reads) a parameter, field or data-fed parameter of
`adjoint.wrt`, the initial-condition document, built from the first
right-hand-side operator's document, and its `vjp` products on the
parameters axis (the parameters and fields it reads) and on the forcing axis
(the data-fed parameters it reads), with the plan's `initial_condition`
entry. A plan whose `ic` equations read nothing of `wrt` gets none. An `ic`
equation that reads a state whose own `ic` equation reads something of `wrt`
is refused (`unsupported_ic_adjoint`).
"""
function initial_condition!(b, ctx, derived, wrt_params, wrt_forcing)
    m = ctx.model
    ic_all = ic_read_names(m.flat)
    params = String[p for p in wrt_params if p in ic_all]
    forcing = String[f for f in wrt_forcing if f in ic_all]
    isempty(params) && isempty(forcing) && return nothing
    wanted = vcat(params, forcing)
    isempty(m.flat.initialization_equations) || refuse(
        "unsupported_ic_adjoint", "/adjoint/wrt",
        "$(wanted[1]) is read where the model's states start, and the model has an initialization system (esm-spec §11.4.3): the gradient through the initial condition is not implemented for it (spec/adjoint.md §6.2)"
    )
    per = Dict{String, Set{String}}(String(x) => reads_from(m.flat, ASTExpr[e]) for (x, e) in m.flat.field_ics)
    for x in sort!(collect(keys(per))), y in sort!(collect(per[x]))
        (y == x || !haskey(per, y)) && continue
        i = findfirst(in(per[y]), wanted)
        i === nothing && continue
        refuse(
            "unsupported_ic_adjoint", "/adjoint/wrt",
            "$(wanted[i]) is read by the ic equation of $y, whose initial value the ic equation of $x reads: the gradient through the initial condition is not implemented for it (spec/adjoint.md §6.2)"
        )
    end
    # The first right-hand-side operator's document, or, with none, the
    # right-hand-side document of no terms (as the state document, §6.11).
    names = sort!(collect(keys(ctx.ops)))
    k = findfirst(o -> !is_algebraic(ctx.ops[o]), names)
    name = k === nothing ? "state" : names[k]
    rhs = k === nothing ? rhs_document(m, "state", Term[]) : artifacts!(b, ctx, ctx.ops[name]).rhs.doc
    src = DerivedDocument(initial_document(m, rhs))
    failed(w, e) = refuse(
        "unsupported_ic_adjoint", "/adjoint/wrt",
        "$w is read by an ic equation, whose product could not be built from operator $name's document: " * sprint(showerror, e)
    )
    sha(d) = bytes2hex(sha256(Vector{UInt8}(d.bytes)))
    ios = Dict{String, Any}()
    if !isempty(params)
        d, io = try
            parameter_product(src; parameters = params)
        catch e
            e isa PlannerRefusal && rethrow()
            failed(params[1], e)
        end
        b.observed_docs[INITIAL_VJP_DOCUMENT] = d
        derived[INITIAL_VJP_DOCUMENT] = Dict{String, Any}("kind" => "initial_vjp", "sha256" => sha(d))
        ios["vjp"] = io
    end
    if !isempty(forcing)
        doc, io = try
            EarthSciASTDiff.vjp_document(diff_flat(src.flat); wrt = :forcing, forcing, data_sources = src.file.data_sources)
        catch e
            e isa PlannerRefusal && rethrow()
            failed(forcing[1], e)
        end
        drop_ic!(doc["models"])
        default_states!(doc["models"])
        boxes = box_outputs!(doc, [String(k) => String(v) for (k, v) in io.vjp])
        d = DerivedDocument(doc)
        b.observed_docs[INITIAL_VJP_FORCING_DOCUMENT] = d
        derived[INITIAL_VJP_FORCING_DOCUMENT] = Dict{String, Any}("kind" => "initial_vjp_forcing", "sha256" => sha(d))
        ios["vjp_forcing"] = Dict{String, Any}(
            "lam" => Dict{String, Any}(String(k) => String(v) for (k, v) in io.lam),
            "vjp" => Dict{String, Any}(String(k) => String(v) for (k, v) in io.vjp),
            "boxes" => boxes,
        )
    end
    b.observed_docs[INITIAL_DOCUMENT] = src
    derived[INITIAL_DOCUMENT] = Dict{String, Any}("kind" => "initial", "sha256" => sha(src))
    b.initial_condition = ios
    return nothing
end

"""
    forcing_products!(b, ctx, op, forcing)

§6.6 (D286): a right-hand-side operator's `vjp_forcing` document, the `vjp`
product on EarthSciASTDiff's forcing axis of its right-hand-side document,
the axis the matched data-fed parameters `forcing` (code-point order) it
reads, added to its products.
"""
function forcing_products!(b, ctx, op, forcing)
    (is_algebraic(op) || isempty(forcing)) && return nothing
    docs, ios = haskey(b.products, op.name) ? b.products[op.name] : (Tuple{String, Any}[], Dict{String, Any}())
    any(d -> first(d) == "vjp_forcing", docs) && return nothing
    src = artifacts!(b, ctx, op).rhs
    doc, io = EarthSciASTDiff.vjp_document(diff_flat(src.flat); wrt = :forcing, forcing, data_sources = src.file.data_sources)
    drop_ic!(doc["models"])
    default_states!(doc["models"])
    # §6.6 (D286): each forcing output over its box.
    boxes = box_outputs!(doc, [String(k) => String(v) for (k, v) in io.vjp])
    push!(docs, ("vjp_forcing", DerivedDocument(doc)))
    ios["vjp_forcing"] = Dict{String, Any}(
        "lam" => Dict{String, Any}(String(k) => String(v) for (k, v) in io.lam),
        "vjp" => Dict{String, Any}(String(k) => String(v) for (k, v) in io.vjp),
        "boxes" => boxes,
    )
    b.products[op.name] = (docs, ios)
    return nothing
end

"""
    state_product_document!(b, ctx, op)

§6.6: a right-hand-side operator's `vjp_u` document, the `vjp` product on
EarthSciASTDiff's states axis of its right-hand-side document, added to its
products.
"""
function state_product_document!(b, ctx, op)
    docs, ios = haskey(b.products, op.name) ? b.products[op.name] : (Tuple{String, Any}[], Dict{String, Any}())
    any(d -> first(d) == "vjp_u", docs) && return nothing
    src = artifacts!(b, ctx, op).rhs
    doc, io = try
        EarthSciASTDiff.vjp_document(diff_flat(src.flat); wrt = :states, data_sources = src.file.data_sources)
    catch e
        e isa PlannerRefusal && rethrow()
        refuse("band_model_failed", "/model", "EarthSciASTDiff refused operator $(op.name)'s vjp_u product: " * sprint(showerror, e))
    end
    drop_ic!(doc["models"])
    default_states!(doc["models"])
    push!(docs, ("vjp_u", DerivedDocument(doc)))
    ios["vjp_u"] = Dict{String, Any}(
        "lam" => Dict{String, Any}(String(k) => String(v) for (k, v) in io.lam),
        "vjp" => Dict{String, Any}(String(k) => String(v) for (k, v) in io.vjp),
    )
    b.products[op.name] = (docs, ios)
    return nothing
end

"""
Whether the run config's `adjoint.wrt` names a parameter: an entry with the
prefix `params:` or `fields:` (§6.6, M4).
"""
wrt_names_parameters(config) = haskey(config, "adjoint") &&
    any(w -> startswith(String(w), "params:") || startswith(String(w), "fields:"), config["adjoint"]["wrt"])

"""
    second_order_documents!(b, ctx, op, stages, timed, wrt_params)

The second-order products of a right-hand-side operator that a Rosenbrock
leaf or a linearized implicit step advances, when the run config has
`adjoint` (§6.6, M4; spec/adjoint.md §4.2, §4.5): EarthSciASTDiff's `hvp` product documents (esm-jacobian-spec §9.4) of
its right-hand-side document, added to its parameter products:
- `hess_u`, pair `["states", "states"]` with `stages` stage pairs, unless the
  operator is linear in u (its `hess_u` is zero);
- `hess_p`, pair `["states", "parameters"]`, when `adjoint.wrt` names a
  parameter;
- `ft_vjp_u` and (when `wrt` names a parameter) `ft_vjp_p`, pairs
  `["time", "states"]` and `["time", "parameters"]` with one stage, when the
  operator has a time-derivative document (`timed`).
Each entry's io: `mu` and `w`, one object per stage pair (each state, or `t`,
to its input), and `hvp`, each column of the second axis to its output.
"""
function second_order_documents!(b, ctx, op, stages::Int, timed::Bool, wrt_params, forcing = String[])
    haskey(ctx.config, "adjoint") || return nothing
    docs, ios = haskey(b.products, op.name) ? b.products[op.name] : (Tuple{String, Any}[], Dict{String, Any}())
    src = artifacts!(b, ctx, op).rhs
    wp = wrt_names_parameters(ctx.config)
    want = Tuple{String, Tuple{Symbol, Symbol}, Int}[]
    op.structure["linear_in_u"] || push!(want, ("hess_u", (:states, :states), stages))
    wp && push!(want, ("hess_p", (:states, :parameters), stages))
    isempty(forcing) || push!(want, ("hess_forcing", (:states, :forcing), stages))
    if timed
        push!(want, ("ft_vjp_u", (:time, :states), 1))
        wp && push!(want, ("ft_vjp_p", (:time, :parameters), 1))
        isempty(forcing) || push!(want, ("ft_vjp_forcing", (:time, :forcing), 1))
    end
    sd(x) = Dict{String, Any}(String(k) => String(v) for (k, v) in x)
    for (kind, wrt, n) in want
        any(d -> first(d) == kind, docs) && continue
        doc, io = try
            EarthSciASTDiff.hvp_document(
                diff_flat(src.flat); stages = n, wrt, data_sources = src.file.data_sources,
                parameters = wrt[2] === :parameters ? wrt_params : nothing,
                forcing = wrt[2] === :forcing ? forcing : nothing
            )
        catch e
            e isa PlannerRefusal && rethrow()
            refuse("band_model_failed", "/model", "EarthSciASTDiff refused operator $(op.name)'s $kind product: " * sprint(showerror, e))
        end
        drop_ic!(doc["models"])
        default_states!(doc["models"])
        boxes = wrt[2] === :forcing ? box_outputs!(doc, [String(k) => String(v) for (k, v) in io.hvp]) : nothing
        push!(docs, (kind, DerivedDocument(doc)))
        ios[kind] = Dict{String, Any}("mu" => Any[sd(m) for m in io.mu], "w" => Any[sd(w) for w in io.w], "hvp" => sd(io.hvp))
        boxes === nothing || (ios[kind]["boxes"] = boxes)
    end
    isempty(docs) || (b.products[op.name] = (docs, ios))
    return nothing
end

"""
    product_documents!(b, ctx, op, wrt_params) -> (Vector{(kind, DerivedDocument)}, io)

An operator's parameter products (§6.6). An algebraic operator's, when the
run config has `adjoint`: `vjp` of its residual document, and `frozen_vjp`
of its frozen residual document when a bound of its unknowns references a
state-free observed. A right-hand-side operator's, when the run config's
`adjoint.wrt` names a parameter (M4): `vjp` of its right-hand-side document.
"""
function product_documents!(b, ctx, op, wrt_params)
    (is_algebraic(op) ? haskey(ctx.config, "adjoint") : wrt_names_parameters(ctx.config)) ||
        return (Tuple{String, Any}[], Dict{String, Any}())
    haskey(b.products, op.name) && return b.products[op.name]
    docs = Tuple{String, Any}[]
    ios = Dict{String, Any}()
    d, io = parameter_product(artifacts!(b, ctx, op).rhs; parameters = is_algebraic(op) ? nothing : wrt_params)
    push!(docs, ("vjp", d))
    ios["vjp"] = io
    if is_algebraic(op) && !isempty(bound_observeds(ctx, op))
        frozen_documents!(b, ctx, op)
        fr = b.frozen_observeds[op.name]
        d2, io2 = parameter_product(fr)
        push!(docs, ("frozen_vjp", d2))
        ios["frozen_vjp"] = io2
    end
    return b.products[op.name] = (docs, ios)
end
