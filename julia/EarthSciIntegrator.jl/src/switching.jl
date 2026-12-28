# Switching surfaces of `ifelse` predicates (spec/methods.md §16), as the Rust
# implementation's `switching` module does them.
#
# Two halves:
# - the documents (`occurrences`, `discover`, `with_shifts`,
#   `switching_document`): a plan's right-hand-side document names its
#   switching functions in the conditions of its `ifelse`s, a scalar one or one
#   per cell of an array expression (a comparison site). The runtime finds the
#   sites when it loads the plan, rewrites the operator's documents so that a
#   shift state per site (an array for an array site) can hold each comparison
#   on one side, and builds a document that evaluates the switching functions
#   themselves, an array per array site;
# - the leaf (`SwitchState`, `Switched`): an adaptive leaf integrates each
#   smooth piece with every surface (a site's cell) held on one side, locates
#   the step on which a switching function changes sign, decides on the
#   surface whether the trajectory crosses it or slides along it, and
#   integrates the sliding (Filippov) vector field while both sides point into
#   it.

"""The model component of the shift states `shift_K` and switching functions `g_K` the runtime adds (spec/methods.md §16.2)."""
const SWITCHING_MODEL = "SwitchingEval"

const _COMPARISONS = ("<", "<=", ">", ">=")
const _SCALAR_OPS = Set{String}(
    [
        "+", "-", "*", "/", "^", "exp", "log", "log10", "sqrt", "abs", "min", "max", "sin", "cos",
        "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "sign", "floor", "ceil",
        "ifelse", "<", "<=", ">", ">=", "and", "or", "not",
    ]
)

"""
A comparison site (spec/methods.md §16.1), or one comparison of a site as a
document writes it: the operands `a` and `b` of `g = a - b` as written; for
a `faq` site, the index names of the enclosing `faq` the operands read, in
its output order, with the first and last value of each one's range (`lo`,
`ext`); for an elementwise site (arrays of one declared shape written
without indices), that shape and its extents; the extents are empty for a
scalar site. `key` is the comparison per cell with its index names numbered
in order of first appearance, `cnames` those names by number (§16.1); `fkey`
and `fnames` are the same for `b OP a`. `zero` is the side the comparison takes
where `g = 0`, as written (§16.3, D180); a site's is its first comparison's.
`state_free`: neither operand reads a state of the document, directly or
through observeds; its switching function is a function of `t` and the
parameters alone, whose rates need no field (§16.4, D266).
"""
struct Site
    a::Any
    b::Any
    idx::Vector{String}
    lo::Vector{Int}
    ext::Vector{Int}
    shape::Vector{String}
    elementwise::Bool
    key::String
    cnames::Vector{String}
    fkey::String
    fnames::Vector{String}
    zero::Int8
    state_free::Bool
end

# A canonical JSON text of `x`, object keys sorted, for comparing operands.
function _canon(io::IO, x)
    if x isa AbstractDict
        print(io, '{')
        for (i, k) in enumerate(sort!(collect(keys(x))))
            i > 1 && print(io, ',')
            JSON.print(io, String(k))
            print(io, ':')
            _canon(io, x[k])
        end
        print(io, '}')
    elseif x isa AbstractVector
        print(io, '[')
        for (i, v) in enumerate(x)
            i > 1 && print(io, ',')
            _canon(io, v)
        end
        print(io, ']')
    else
        JSON.print(io, x)
    end
    return
end
"""The number of a site's cells (1 for a scalar site)."""
site_cells(s::Site) = prod(s.ext; init = 1)

# The names an elementwise site's cells are read at before numbering.
_cell_names(d) = String["#e$j" for j in 1:d]

# The key of the comparison `x OP y` per cell (§16.1): its operands with every
# name of `idx` replaced by its number in order of first appearance (`x`
# before `y`, depth first), as canonical JSON, and those names by number.
function _cell_key(x, y, idx::Vector{String})
    names = String[]
    function ren(e)
        if e isa AbstractString
            e in idx || return e
            j = findfirst(==(e), names)
            j === nothing && (push!(names, String(e)); j = length(names))
            return "#$j"
        elseif e isa AbstractDict
            d = Dict{String, Any}(String(k) => v for (k, v) in e)
            a = get(e, "args", nothing)
            a isa AbstractVector && (d["args"] = Any[ren(z) for z in a])
            return d
        end
        return e
    end
    rx = ren(x)
    ry = ren(y)
    return sprint(io -> _canon(io, Any[rx, ry])), names
end

# A comparison `a OP b` as a site with its keys (§16.1).
function _make_site(a, b, idx, lo, ext, shape, elementwise, zero, ca, cb, cidx; state_free::Bool = false)
    key, cnames = _cell_key(ca, cb, cidx)
    fkey, fnames = _cell_key(cb, ca, cidx)
    return Site(a, b, idx, lo, ext, shape, elementwise, key, cnames, fkey, fnames, zero, state_free)
end

"""
The side the comparison `a OP b` takes where `g = a - b = 0`, as written
(spec/methods.md §16.3, D180): -1 where it is the value it has on the side
`g < 0` (`a > b` false, `a <= b` true), +1 otherwise.
"""
zero_side(op) = op in (">", "<=") ? Int8(-1) : Int8(1)

# The number of each of site `s`'s cell dimensions among its key's names
# (`fnames` when `flipped`).
function _numbers(s::Site, flipped::Bool)
    names = flipped ? s.fnames : s.cnames
    layout = s.elementwise ? _cell_names(length(s.ext)) : s.idx
    return Int[findfirst(==(x), names) for x in layout]
end

"""
    site_shift(occ, s, k, flipped) -> Union{Nothing, String, Dict}

The shift a comparison `occ` of site `s` (plan-wide `k`) reads when its key
is `s`'s (`s`'s `b OP a` when `flipped`), spec/methods.md §16.2: `shift_k`
for a scalar site or a comparison written elementwise in the site's own
shape, `index(shift_k, i…)` in a `faq`, `i…` the `faq`'s names of the site's
cell dimensions, when each one's range lies within the site's; `nothing`
when the comparison is not one of the site's cells.
"""
function site_shift(occ::Site, s::Site, k::Integer, flipped::Bool)
    isempty(s.ext) && return shift_name(k)
    occ.elementwise && return s.elementwise && occ.shape == s.shape ? shift_name(k) : nothing
    args = Any[shift_name(k)]
    for (d, m) in enumerate(_numbers(s, flipped))
        x = occ.cnames[m]
        j = findfirst(==(x), occ.idx)
        (j !== nothing && occ.lo[j] >= 1 && occ.ext[j] <= s.ext[d]) || return nothing
        push!(args, x)
    end
    return Dict{String, Any}("op" => "index", "args" => args)
end

"""
Sites by key (spec/methods.md §16.1): `sites[k]` with each one's key and
its `b OP a` key indexed, so that a comparison finds its site without
comparing it with every other.
"""
struct SiteIndex
    sites::Vector{Site}
    bykey::Dict{String, Vector{Tuple{Int, Bool}}}
end
SiteIndex() = SiteIndex(Site[], Dict{String, Vector{Tuple{Int, Bool}}}())

"""Adds site `s` as the index's next; returns its number."""
function add_site!(x::SiteIndex, s::Site)
    push!(x.sites, s)
    k = length(x.sites)
    push!(get!(Vector{Tuple{Int, Bool}}, x.bykey, s.key), (k, false))
    push!(get!(Vector{Tuple{Int, Bool}}, x.bykey, s.fkey), (k, true))
    return k
end

"""The first site of `x` (number, flipped, shift with plan-wide number `knum(k)`) the comparison `occ` is a cell of, or `nothing`."""
function find_site(x::SiteIndex, occ::Site, knum = identity)
    for (k, flipped) in get(x.bykey, occ.key, Tuple{Int, Bool}[])
        sh = site_shift(occ, x.sites[k], knum(k), flipped)
        sh === nothing || return (k, flipped, sh)
    end
    return nothing
end

_op(e) = e isa AbstractDict ? get(e, "op", nothing) : nothing
_args(e) = e isa AbstractDict ? get(e, "args", Any[]) : Any[]
_isuint(x) = x isa Integer && !(x isa Bool) && x >= 0

"""
What a document says about its variables (full names `Model.var`), its
states, observeds and index sets; `unbound`, its declared variables other
than parameters with neither a `D` nor an observed equation, which
[`_reads_state`](@ref) counts as states.
"""
struct _DocNames
    shapes::Dict{String, Vector{String}}
    states::Set{String}
    observed::Dict{String, Any}
    sizes::Dict{String, Int}
    unbound::Set{String}
    state_reads::Dict{String, Union{Nothing, Bool}}
end

function _DocNames(doc)
    n = _DocNames(Dict{String, Vector{String}}(), Set{String}(), Dict{String, Any}(), Dict{String, Int}(), Set{String}(), Dict{String, Union{Nothing, Bool}}())
    declared = Tuple{String, Any}[]
    for (x, d) in get(doc, "index_sets", Dict())
        sz = get(d, "size", nothing)
        _isuint(sz) && (n.sizes[x] = Int(sz))
    end
    for (mname, m) in get(doc, "models", Dict())
        for (v, d) in get(m, "variables", Dict())
            sh = get(d, "shape", nothing)
            n.shapes["$mname.$v"] = sh isa AbstractVector ? String[x for x in sh if x isa AbstractString] : String[]
            push!(declared, ("$mname.$v", d isa AbstractDict ? get(d, "type", nothing) : nothing))
        end
        for eq in get(m, "equations", Any[])
            lhs = eq["lhs"]
            if lhs isa AbstractString
                n.observed[String(lhs)] = eq["rhs"]
            elseif _op(lhs) == "D" && first(lhs["args"]) isa AbstractString
                push!(n.states, String(first(lhs["args"])))
            end
        end
    end
    for (v, ty) in declared
        ty == "parameter" || v in n.states || haskey(n.observed, v) || push!(n.unbound, v)
    end
    return n
end

# Whether `e` is a scalar: a number, `t`, an unshaped variable (an observed
# only when its definition is a scalar too), or one of the scalar operators
# over scalars. In a `faq`, an index name of `idx`, and an `index` of a
# declared array at those names or integers, one per dimension, are scalars
# too (one per cell).
function _scalar(n::_DocNames, e, idx::Vector{String}, seen::Vector{String})
    e isa Number && !(e isa Bool) && return true
    if e isa AbstractString
        (e == "t" || e in idx) && return true
        sh = get(n.shapes, e, nothing)
        (sh === nothing || !isempty(sh) || e in seen) && return false
        d = get(n.observed, e, nothing)
        d === nothing && return true
        push!(seen, e)
        r = _scalar(n, d, String[], seen)
        pop!(seen)
        return r
    end
    e isa AbstractDict || return false
    op = get(e, "op", nothing)
    op isa AbstractString || return false
    all(k -> k == "op" || k == "args", keys(e)) || return false
    args = get(e, "args", nothing)
    args isa AbstractVector || return false
    if op == "index" && !isempty(idx)
        v = isempty(args) ? nothing : args[1]
        v isa AbstractString || return false
        rank = length(get(n.shapes, v, String[]))
        return rank > 0 && length(args) == rank + 1 &&
            all(x -> _isuint(x) || (x isa AbstractString && x in idx), args[2:end])
    end
    return op in _SCALAR_OPS && all(x -> _scalar(n, x, idx, seen), args)
end

# The shape of an elementwise operand: `(true, nothing)` for a scalar,
# `(true, S)` for an expression of declared arrays of one shape `S` and
# scalars written without indices, `(false, nothing)` otherwise.
function _elementwise(n::_DocNames, e)
    _scalar(n, e, String[], String[]) && return true, nothing
    if e isa AbstractString
        sh = get(n.shapes, e, nothing)
        return sh !== nothing && !isempty(sh) ? (true, sh) : (false, nothing)
    end
    e isa AbstractDict || return false, nothing
    op = get(e, "op", nothing)
    (op isa AbstractString && op in _SCALAR_OPS && all(k -> k == "op" || k == "args", keys(e))) || return false, nothing
    args = get(e, "args", nothing)
    args isa AbstractVector || return false, nothing
    shape = nothing
    for x in args
        ok, sh = _elementwise(n, x)
        ok || return false, nothing
        if sh !== nothing
            shape !== nothing && shape != sh && return false, nothing
            shape = sh
        end
    end
    return true, shape
end

# Whether `e` can change along a trajectory: it reads `t` or a state,
# directly or through observeds.
function _varies(n::_DocNames, e, seen::Vector{String})
    if e isa AbstractString
        e == "t" && return true
        e in n.states && return true
        e in seen && return false
        d = get(n.observed, e, nothing)
        d === nothing && return false
        push!(seen, e)
        r = _varies(n, d, seen)
        pop!(seen)
        return r
    elseif e isa AbstractVector
        return any(x -> _varies(n, x, seen), e)
    elseif e isa AbstractDict
        return any(x -> _varies(n, x, seen), values(e))
    end
    return false
end

# Whether `e` reads a state, directly or through observeds (`t` does not
# count): a declared variable with a `D` equation, or one of `n.unbound`.
_reads_state(n::_DocNames, e) = _state_dependency(n, e) === true

# nothing means a back edge prevented a definitive negative result.
# Do not cache that result: the cycle may reach a state via an ancestor.
function _state_dependency(n::_DocNames, e)
    if e isa AbstractString
        (e in n.states || e in n.unbound) && return true
        haskey(n.state_reads, e) && return n.state_reads[e]
        d = get(n.observed, e, nothing)
        d === nothing && return false
        n.state_reads[e] = nothing
        r = _state_dependency(n, d)
        if r === nothing
            delete!(n.state_reads, e)
        else
            n.state_reads[e] = r
        end
        return r
    end
    xs = e isa AbstractDict ? values(e) : e isa AbstractVector ? e : ()
    result = false
    for x in xs
        r = _state_dependency(n, x)
        r === true && return true
        r === nothing && (result = nothing)
    end
    return result
end

# A `faq`'s indices and bounds. Site discovery takes only cell maps.
# Product rewriting also needs the indices bound by reductions.
function _faq_context(n::_DocNames, e, offsets::Bool, reductions::Bool)
    ranges = get(e, "ranges", nothing)
    ranges isa AbstractDict || return nothing
    out = if reductions
        sort!(collect(String, keys(ranges)))
    else
        all(k -> k in ("op", "args", "output_idx", "ranges", "expr"), keys(e)) || return nothing
        a = get(e, "args", nothing)
        a isa AbstractVector && !isempty(a) && return nothing
        oi = get(e, "output_idx", nothing)
        (oi isa AbstractVector && all(x -> x isa AbstractString, oi) && length(ranges) == length(oi)) || return nothing
        String[x for x in oi]
    end
    isempty(out) && return nothing
    lo = Int[]
    ext = Int[]
    for o in out
        r = get(ranges, o, nothing)
        if r isa AbstractVector && length(r) == 2 && _isuint(r[1]) && _isuint(r[2]) &&
                (r[1] == 1 || (offsets && 1 <= r[1] <= r[2]))
            push!(lo, Int(r[1]))
            push!(ext, Int(r[2]))
        elseif r isa AbstractDict
            x = get(r, "from", nothing)
            (x isa AbstractString && haskey(n.sizes, x)) || return nothing
            push!(lo, 1)
            push!(ext, n.sizes[x])
        else
            return nothing
        end
    end
    return out, lo, ext
end

"""The equations' right-hand sides of `doc` with their paths, models in code-point order of their names, each model's equations in order."""
function _equations(doc)
    out = Tuple{Vector{Any}, Any}[]
    for k in sort!(collect(keys(doc["models"])))
        for (j, eq) in enumerate(get(doc["models"][k], "equations", Any[]))
            push!(out, (Any["models", k, "equations", j, "rhs"], eq["rhs"]))
        end
    end
    return out
end

function _site(n::_DocNames, op, a, b, ctx)
    zero = zero_side(op)
    (_varies(n, a, String[]) || _varies(n, b, String[])) || return nothing
    state_free = !(_reads_state(n, a) || _reads_state(n, b))
    none = String[]
    if _scalar(n, a, none, none) && _scalar(n, b, none, none)
        return _make_site(a, b, none, Int[], Int[], none, false, zero, a, b, none; state_free)
    end
    if ctx !== nothing
        out, lo, ext = ctx
        (_scalar(n, a, out, none) && _scalar(n, b, out, none)) || return nothing
        # Its cells: the `faq`'s index names the operands read, in output order.
        _, read = _cell_key(a, b, out)
        keep = findall(in(read), out)
        return _make_site(a, b, out[keep], lo[keep], ext[keep], none, false, zero, a, b, out; state_free)
    end
    oka, sa = _elementwise(n, a)
    okb, sb = _elementwise(n, b)
    (oka && okb) || return nothing
    shape = if sa !== nothing && sb !== nothing
        sa == sb ? sa : return nothing
    elseif sa !== nothing
        sa
    elseif sb !== nothing
        sb
    else
        return nothing
    end
    all(x -> haskey(n.sizes, x), shape) || return nothing
    # Per cell: every array of the shape read at the cell's indices.
    cn = _cell_names(length(shape))
    return _make_site(
        a, b, none, ones(Int, length(shape)), Int[n.sizes[x] for x in shape], copy(shape), true, zero,
        _indexed(a, n, shape, cn), _indexed(b, n, shape, cn), cn; state_free
    )
end

"""
    occurrences(doc; offsets = false) -> Vector{Tuple{Vector{Any}, Site}}

Every comparison of a switching surface in `doc` (spec/methods.md §16.1), in
document order: the path to the comparison and its site. The walk descends
from each equation's right-hand side through scalar operators, into each
value of a `makearray`, and into the `expr` of a `faq` that maps cells to
cells (not inside another); in the condition of each `ifelse` it meets,
through `and`, `or` and `not`, a comparison is a site when its operands are
scalars (per cell, in a `faq`), or arrays of one declared shape written
without indices (an elementwise site), and one of them varies. With
`offsets` (§16.2), a `faq`'s ranges may start above 1.
"""
function occurrences(doc; offsets::Bool = false, reductions::Bool = false)
    names = _DocNames(doc)
    out = Tuple{Vector{Any}, Site}[]
    function conds(c, path, ctx)
        op = _op(c)
        op isa AbstractString || return
        args = _args(c)
        if op in _COMPARISONS && length(args) == 2
            s = _site(names, op, args[1], args[2], ctx)
            s === nothing || push!(out, (path, s))
        elseif op in ("and", "or", "not")
            for (j, x) in enumerate(args)
                conds(x, vcat(path, Any["args", j]), ctx)
            end
        end
        return
    end
    function walk(e, path, ctx)
        op = _op(e)
        op isa AbstractString || return
        if ctx === nothing && op == "makearray"
            for (j, v) in enumerate(get(e, "values", Any[]))
                walk(v, vcat(path, Any["values", j]), ctx)
            end
            return
        end
        if (ctx === nothing || reductions) && op == "faq"
            c = _faq_context(names, e, offsets, reductions)
            c === nothing && return
            if ctx !== nothing
                indices, lo, ext = ctx
                keep = findall(!in(c[1]), indices)
                c = (vcat(indices[keep], c[1]), vcat(lo[keep], c[2]), vcat(ext[keep], c[3]))
            end
            walk(e["expr"], vcat(path, Any["expr"]), c)
            return
        end
        op in _SCALAR_OPS || return
        args = _args(e)
        for (j, x) in enumerate(args)
            if op == "ifelse" && length(args) == 3 && j == 1
                conds(x, vcat(path, Any["args", 1]), ctx)
            else
                walk(x, vcat(path, Any["args", j]), ctx)
            end
        end
        return
    end
    for (path, rhs) in _equations(doc)
        walk(rhs, path, nothing)
    end
    return out
end

"""
The sites of a right-hand-side document, each once, in order of first
appearance: a comparison that is a cell of a site found before it
([`find_site`](@ref)) is that site; `b < a` is the site of `a < b`.
"""
function discover(doc)
    x = SiteIndex()
    for (_, s) in occurrences(doc)
        find_site(x, s) === nothing && add_site!(x, s)
    end
    return x.sites
end

"""The name of site `k`'s shift state (plan-wide, 1-based)."""
shift_name(k::Integer) = "$(SWITCHING_MODEL).shift_$k"
"""The name of site `k`'s switching function in a switching document."""
function_name(k::Integer) = "$(SWITCHING_MODEL).g_$k"

_site_sets(k, s::Site) = s.elementwise ? copy(s.shape) : String["switching_$(k)_$d" for d in eachindex(s.ext)]
_zeros(ext) = isempty(ext) ? 0.0 :
    Dict{String, Any}("op" => "makearray", "args" => Any[], "regions" => Any[Any[Any[1, n] for n in ext]], "values" => Any[0.0])
function _over_cells(e, idx, ext)
    faq = Dict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => Any[idx...],
        "ranges" => Dict{String, Any}(i => Any[1, n] for (i, n) in zip(idx, ext)), "expr" => e
    )
    return Dict{String, Any}("op" => "makearray", "args" => Any[], "regions" => Any[Any[Any[1, n] for n in ext]], "values" => Any[faq])
end
_state_var(k, s::Site) = isempty(s.ext) ? Dict{String, Any}("type" => "unknown", "default" => 0.0) :
    Dict{String, Any}("type" => "unknown", "default" => 0.0, "shape" => Any[_site_sets(k, s)...])

# A deep copy of a parsed JSON document, as plain Dicts and Vectors.
_copyjson(x::AbstractDict) = Dict{String, Any}(String(k) => _copyjson(v) for (k, v) in x)
_copyjson(x::AbstractVector) = Any[_copyjson(v) for v in x]
_copyjson(x) = x

function _add_component!(doc, sites, vars, eqs)
    haskey(doc["models"], SWITCHING_MODEL) && error("the document already has a component $SWITCHING_MODEL")
    doc["models"][SWITCHING_MODEL] = Dict{String, Any}("variables" => vars, "equations" => eqs)
    get(doc, "index_sets", nothing) isa AbstractDict || (doc["index_sets"] = Dict{String, Any}())
    for (k, s) in sites
        s.elementwise && continue
        for (x, n) in zip(_site_sets(k, s), s.ext)
            haskey(doc["index_sets"], x) && error("the document already has an index set $x")
            doc["index_sets"][x] = Dict{String, Any}("kind" => "interval", "size" => n)
        end
    end
    return doc
end

"""
    with_shifts(doc, sites) -> Union{Nothing, Dict}

`doc` with every comparison of a site in `sites` (`k => site`, plan-wide
1-based `k`) given its shift (spec/methods.md §16.2): `a OP b` becomes
`a OP (b + s)` and `b OP a` becomes `b OP (a - s)`, where `s` is the site's
shift state `shift_k` (its cell, `index(shift_k, i…)`, in a `faq`; see
[`site_shift`](@ref)), declared in [`SWITCHING_MODEL`](@ref) with the site's
shape, its derivative 0. The walk takes `faq`s whose ranges start above 1,
as a Jacobian's band fields do. With `reductions`, also visit reduction
bodies to match existing sites in derivative products. Returns `nothing`
when the document has none of the sites' comparisons.
"""
function with_shifts(doc, sites::Vector{Pair{Int, Site}}; reductions::Bool = false)
    x = SiteIndex()
    for (_, s) in sites
        add_site!(x, s)
    end
    out = _copyjson(doc)
    used = false
    for (path, s) in occurrences(doc; offsets = true, reductions)
        hit = find_site(x, s, j -> first(sites[j]))
        hit === nothing && continue
        used = true
        _, reversed, shift = hit
        node = foldl((v, seg) -> v[seg], path; init = out)
        node["args"][2] = Dict{String, Any}("op" => reversed ? "-" : "+", "args" => Any[node["args"][2], shift])
    end
    used || return nothing
    vars = Dict{String, Any}()
    eqs = Any[]
    for (k, s) in sites
        vars["shift_$k"] = _state_var(k, s)
        push!(eqs, Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any["shift_$k"], "wrt" => "t"), "rhs" => _zeros(s.ext)))
    end
    return _add_component!(out, sites, vars, eqs)
end

# `e` with every array variable of `shape` written without indices read at
# the index names `idx` (an elementwise site's operand, per cell).
function _indexed(e, names::_DocNames, shape, idx)
    if e isa AbstractString && get(names.shapes, e, nothing) == shape
        return Dict{String, Any}("op" => "index", "args" => Any[e, idx...])
    elseif e isa AbstractDict && haskey(e, "op")
        d = Dict{String, Any}(k => v for (k, v) in e)
        a = get(e, "args", nothing)
        a isa AbstractVector && (d["args"] = Any[_indexed(x, names, shape, idx) for x in a])
        return d
    end
    return e
end

"""
    switching_document(doc, sites) -> Dict

The switching document of a right-hand-side document (spec/methods.md §16.2):
the document with every state's derivative 0 and, in
[`SWITCHING_MODEL`](@ref), a state `g_k` per site with the site's shape,
whose derivative is `a - b` (per cell for an array site), so the program's
output at `g_k` is the switching function. The observed equations stay.
"""
function switching_document(doc, sites::Vector{Pair{Int, Site}})
    names = _DocNames(doc)
    out = _copyjson(doc)
    for (_, m) in out["models"]
        for eq in get(m, "equations", Any[])
            if _op(eq["lhs"]) == "D"
                st = eq["lhs"]["args"][1]
                ext = Int[get(names.sizes, x, 0) for x in get(names.shapes, st, String[])]
                eq["rhs"] = _zeros(ext)
            end
        end
    end
    vars = Dict{String, Any}()
    eqs = Any[]
    for (k, s) in sites
        vars["g_$k"] = _state_var(k, s)
        diff = Dict{String, Any}("op" => "-", "args" => Any[s.a, s.b])
        rhs = if isempty(s.ext)
            diff
        elseif s.elementwise
            idx = String["switching_i$d" for d in eachindex(s.ext)]
            _over_cells(_indexed(diff, names, s.shape, idx), idx, s.ext)
        else
            _over_cells(diff, s.idx, s.ext)
        end
        push!(eqs, Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any["g_$k"], "wrt" => "t"), "rhs" => rhs))
    end
    return _add_component!(out, sites, vars, eqs)
end

# ---------------------------------------------------------------------------
# The leaf (spec/methods.md §16.3–§16.6)

"""The plan-wide slots of an operator's switching surfaces, ascending (none by default)."""
switches(::AbstractOperator) = Int[]
switches(s::OperatorSum) = sort!(unique!(reduce(vcat, (switches(op) for op in s.ops); init = Int[])))
"""
Per switching surface of [`switches`](@ref), `K => side`: the side, -1 or +1,
its site's first comparison takes where its switching function is 0, as
written (spec/methods.md §16.3, D180). A surface not listed starts there on +1.
"""
switch_zero_sides(::AbstractOperator) = Pair{Int, Int8}[]
switch_zero_sides(s::OperatorSum) = reduce(vcat, (switch_zero_sides(op) for op in s.ops); init = Pair{Int, Int8}[])
"""
Per switching surface of [`switches`](@ref), `K => state_free`: whether its
switching function, as the operator's documents write it, reads no state,
directly or through observeds (spec/methods.md §16.4, D266). A surface not
listed is taken to read one.
"""
switch_state_free(::AbstractOperator) = Pair{Int, Bool}[]
function switch_state_free(s::OperatorSum)
    out = Pair{Int, Bool}[]
    for op in s.ops
        free = Dict{Int, Bool}(switch_state_free(op))
        append!(out, (k => get(free, k, false) for k in switches(op)))
    end
    return out
end
"""`out[K] = g_K(u, p, t)` for each slot `K` of the operator's switching surfaces (spec/methods.md §16.2)."""
switching!(::AbstractOperator, out, u, p, t) = out
function switching!(s::OperatorSum, out, u, p, t)
    for op in s.ops
        switching!(op, out, u, p, t)
    end
    return out
end

"""A leaf's mode (§16.3): the side each surface is held on (-1: `g < 0`, +1: `g > 0`) and the surfaces it slides on, ascending."""
struct SwMode
    side::Vector{Int8}
    sliding::Vector{Int}
end
Base.:(==)(a::SwMode, b::SwMode) = a.side == b.side && a.sliding == b.sliding
_held(m::SwMode, i::Int, s) = (side = copy(m.side); side[i] = Int8(s); SwMode(side, Int[j for j in m.sliding if j != i]))
_base(m::SwMode) = (side = copy(m.side); side[m.sliding] .= Int8(-1); SwMode(side, Int[]))

"""
The switching state of a leaf invocation: its surfaces (plan-wide slots,
ascending), the number of the plan's parameters and the length of `p` with
every shift slot the leaf reads, its mode, whether its method can slide (not a
Rosenbrock method, §16.5), the step size the central differences scale with,
and its operators.
"""
mutable struct SwitchState{O}
    ks::Vector{Int}
    nparams::Int
    np::Int
    mode::SwMode
    can_slide::Bool
    zero::Vector{Int8}
    state_free::Vector{Bool}
    scale::Float64
    ops::O
end

"""A leaf's switching state over its operators `ops` with `nparams` parameters, or `nothing` without switching surfaces."""
function SwitchState(ops, nparams::Int, can_slide::Bool)
    ks = switches(ops)
    isempty(ks) && return nothing
    sides = Dict{Int, Int8}(switch_zero_sides(ops))
    zero = Int8[get(sides, k, Int8(1)) for k in ks]
    # State-free in every operator that lists it; unknown reads a state.
    free = Dict{Int, Bool}()
    for (k, f) in switch_state_free(ops)
        free[k] = get(free, k, true) & f
    end
    state_free = Bool[get(free, k, false) for k in ks]
    return SwitchState(
        ks, nparams, nparams + last(ks), SwMode(fill(Int8(1), length(ks)), Int[]), can_slide, zero, state_free, 1.0, ops
    )
end

"""Part `ops` of a leaf's operators evaluated in the leaf's mode (§16.3); `s.ops` is the whole leaf."""
struct Switched{O, S} <: AbstractOperator
    ops::O
    s::S
end

structure(w::Switched) = structure(w.ops)
depends_on_t(w::Switched) = depends_on_t(w.ops)
linear_in_u(w::Switched) = linear_in_u(w.ops)
writes(w::Switched, N) = writes(w.ops, N)
forcing_boundary(w::Switched, t) = forcing_boundary(w.ops, t)

# ∛eps and √eps of Float64, as literals so that both implementations use the
# same values (§16.4).
const _CBRT_EPS = 6.055454452393343e-6
const _SQRT_EPS = 1.4901161193847656e-8
# The relative size above which one sliding surface's switch moves another's
# switching function: the two are coupled (§16.5).
const _COUPLED = 1.0e-6

"""`p` with the shifts of the sides of `mode`."""
function _ext(s::SwitchState, p, mode::SwMode)
    n = length(p)
    q = zeros(promote_type(eltype(p), Float64), max(s.np, n))
    q[1:n] .= p
    for (i, k) in enumerate(s.ks)
        q[n + k] = mode.side[i] < 0 ? Inf : -Inf
    end
    return q
end

function check_differentiable_mode(s::SwitchState)
    isempty(s.mode.sliding) || throw(
        UnsupportedError("the adjoint and tangent of a step sliding on a switching surface (spec/methods.md §16.7)")
    )
    return nothing
end

"""
The shifts [`held_parameters`](@ref) holds after `n` parameters: its entries
from `n + 1` on.
"""
function held_shifts(s::SwitchState, n::Int)
    check_differentiable_mode(s)
    q = zeros(Float64, max(s.np, n) - n)
    for (i, k) in enumerate(s.ks)
        q[k] = s.mode.side[i] < 0 ? Inf : -Inf
    end
    return q
end

"""
The parameters of a step taken in the leaf's current mode (§16.2): `p` with
the shifts that hold each surface on its side. A sliding mode has no such
vector: its step combines both sides (§16.5), and its adjoint and tangent are
not implemented (§16.7).
"""
function held_parameters(s::SwitchState, p)
    check_differentiable_mode(s)
    return _ext(s, p, s.mode)
end

"""The leaf's switching functions at `(u, t)`, in the order of its surfaces."""
function switching_values(s::SwitchState, u, p, t)
    buf = fill(convert(promote_type(eltype(u), eltype(p), typeof(t), Float64), NaN), last(s.ks))
    switching!(s.ops, buf, u, p, t)
    return buf[s.ks]
end

_sw_eps(s::SwitchState, t) = _CBRT_EPS * max(s.scale, _SQRT_EPS * max(abs(t), 1.0))

"""The central difference of §16.4: `∇g_i · v + ∂g_i/∂t` at `(u, t)`."""
function _dg(s::SwitchState, i::Int, v, u, p, t)
    e = _sw_eps(s, t)
    up = Float64[u[j] + e * v[j] for j in eachindex(u)]
    um = Float64[u[j] - e * v[j] for j in eachindex(u)]
    gp = switching_values(s, up, p, t + e)[i]
    gm = switching_values(s, um, p, t - e)[i]
    return (gp - gm) / (2.0 * e)
end

_alpha(dm, dp) = (den = dm - dp; den > 0 ? clamp(dm / den, 0.0, 1.0) : dm <= 0 ? 0.0 : 1.0)

"""The fields of `mode`'s sliding surfaces at `(u, t)` (§16.5): `f₀`, and per sliding surface `(i, f_i, D₋, D₊, α)`."""
function _slide(s::SwitchState, mode::SwMode, u, p, t)
    b0 = _base(mode)
    f0 = eval_rhs!(zeros(Float64, length(u)), s.ops, u, _ext(s, p, b0), t)
    each = Tuple{Int, Vector{Float64}, Float64, Float64, Float64}[]
    for i in mode.sliding
        bi = SwMode(copy(b0.side), Int[])
        bi.side[i] = 1
        fi = eval_rhs!(zeros(Float64, length(u)), s.ops, u, _ext(s, p, bi), t)
        dm = _dg(s, i, f0, u, p, t)
        dp = _dg(s, i, fi, u, p, t)
        push!(each, (i, fi, dm, dp, _alpha(dm, dp)))
    end
    return f0, each
end

"""`out = f_part(u, p, t)` in `mode` (§16.3, §16.5)."""
function _eval_mode!(s::SwitchState, mode::SwMode, part, out, u, p, t)
    if isempty(mode.sliding)
        eval_rhs!(out, part, u, _ext(s, p, mode), t)
        return out
    end
    f0, each = _slide(s, mode, u, p, t)
    fs = Tuple{Float64, Vector{Float64}}[(a, fi) for (_, fi, _, _, a) in each]
    if part !== s.ops
        b0 = _base(mode)
        f0 = eval_rhs!(zeros(Float64, length(u)), part, u, _ext(s, p, b0), t)
        fs = map(each) do (i, _, _, _, a)
            bi = SwMode(copy(b0.side), Int[])
            bi.side[i] = 1
            (a, eval_rhs!(zeros(Float64, length(u)), part, u, _ext(s, p, bi), t))
        end
    end
    @inbounds for j in eachindex(out)
        x = f0[j]
        for (a, fi) in fs
            x += a * (fi[j] - f0[j])
        end
        out[j] = x
    end
    return out
end

"""`(D₋, D₊)` of surface `i`, not sliding, at `(u, t)` in `mode` (§16.4)."""
function _sides(s::SwitchState, mode::SwMode, i::Int, u, p, t)
    fm = _eval_mode!(s, _held(mode, i, -1), s.ops, zeros(Float64, length(u)), u, p, t)
    fp = _eval_mode!(s, _held(mode, i, 1), s.ops, zeros(Float64, length(u)), u, p, t)
    return _dg(s, i, fm, u, p, t), _dg(s, i, fp, u, p, t)
end

eval_rhs!(out, w::Switched, u, p, t) = _eval_mode!(w.s, w.s.mode, w.ops, out, u, p, t)
function rhs!(w::Switched, out, u, p, t)
    f = _eval_mode!(w.s, w.s.mode, w.ops, zeros(promote_type(eltype(u), eltype(p), Float64), length(u)), u, p, t)
    out .+= f
    return out
end
"""The Jacobian in the leaf's mode (§16.5): of the held sides; each sliding surface held on the side with the larger weight."""
function jac!(w::Switched, out, u, p, t)
    s, mode = w.s, w.s.mode
    m = _base(mode)
    if !isempty(mode.sliding)
        _, each = _slide(s, mode, u, p, t)
        for (i, _, _, _, a) in each
            m.side[i] = a >= 0.5 ? 1 : -1
        end
    end
    return jac!(w.ops, out, u, _ext(s, p, m), t)
end
"""`∂f/∂t` in the leaf's mode, for a Rosenbrock leaf, which never slides (§16.5)."""
ft!(w::Switched, out, u, p, t) = ft!(w.ops, out, u, _ext(w.s, p, w.s.mode), t)

"""
The monitors of §16.6 at `(u, t)`: per surface, `side · g` (`Inf` for a
sliding surface); then per surface `D₋` and `-D₊` while it slides (`Inf`
otherwise).
"""
function monitors(s::SwitchState, u, p, t)
    mode = s.mode
    n = length(s.ks)
    g = switching_values(s, u, p, t)
    m = fill(Inf, 3n)
    for i in 1:n
        i in mode.sliding || (m[i] = Float64(mode.side[i]) * g[i])
    end
    if !isempty(mode.sliding)
        _, each = _slide(s, mode, u, p, t)
        for (i, _, dm, dp, _) in each
            m[n + 2i - 1] = dm
            m[n + 2i] = -dp
        end
    end
    return m
end

"""Whether the monitors `stop` cross from `start` (§16.6)."""
sw_crossed(start, stop) = any(j -> start[j] >= 0 && stop[j] < 0, eachindex(start))
"""`φ`, the smallest monitor among those that start at or above 0 (§16.6)."""
sw_phi(start, m) = minimum((m[j] for j in eachindex(start) if start[j] >= 0); init = Inf)

# Whether the decisions take a state-free surface's rate without its fields
# (D266). Only tests turn it off, to compare with the fields' rates.
const _STATE_FREE_RATES = Ref(true)

"""
The rates `∂g_i/∂t` at `(u, t)` of the leaf's surfaces whose switching
functions read no state (§16.4, D266), computed on first use and shared by
every decision at that point: such a `g_i` never reads `u`, so its central
difference along any field `v`, `(g_i(u + εv, t + ε) - g_i(u - εv, t - ε)) / 2ε`,
is `(g_i(u, t + ε) - g_i(u, t - ε)) / 2ε` bit for bit, and `D₋ = D₊`.
"""
mutable struct _FreeRates
    r::Union{Nothing, Vector{Float64}}
end
_FreeRates() = _FreeRates(nothing)

function _free_rates!(c::_FreeRates, s::SwitchState, u, p, t)
    c.r === nothing || return c.r
    e = _sw_eps(s, t)
    uf = Float64[u[j] for j in eachindex(u)]
    gp = switching_values(s, uf, p, t + e)
    gm = switching_values(s, uf, p, t - e)
    c.r = Float64[(gp[i] - gm[i]) / (2.0 * e) for i in eachindex(gp)]
    return c.r
end

"""Whether surface `i`'s rates are found without the leaf's right-hand side (§16.4, D266)."""
_state_free_rates(s::SwitchState, i::Int) = s.state_free[i] && _STATE_FREE_RATES[]

"""The decision of §16.4 for surface `i`, reached at `(u, t)`: `0` to slide, else the side."""
function _reached(s::SwitchState, mode::SwMode, i::Int, side::Int8, u, p, t, free::_FreeRates)
    dm, dp = if _state_free_rates(s, i)
        d = _free_rates!(free, s, u, p, t)[i]
        d, d
    else
        _sides(s, mode, i, u, p, t)
    end
    dm > 0 && dp < 0 && return Int8(0)
    dm > 0 && return Int8(1)
    dp < 0 && return Int8(-1)
    return side
end

function _decide!(mode::SwMode, i::Int, r::Int8)
    j = searchsortedfirst(mode.sliding, i)
    present = j <= length(mode.sliding) && mode.sliding[j] == i
    if r != 0
        mode.side[i] = r
        present && deleteat!(mode.sliding, j)
    else
        present || insert!(mode.sliding, j, i)
    end
    return
end

"""
Sliding surfaces must be supported by the method and independent of each
other (§16.5). At a crossing only pairs with the newly joined surface need
checking. At startup the whole mode is new.
"""
function _check_sliding(s::SwitchState, mode::SwMode, joined, u, p, t)
    isempty(mode.sliding) && return
    i = joined === nothing ? first(mode.sliding) : joined
    s.can_slide || throw(
        UnsupportedError(
            "both sides of switching surface $(s.ks[i]) point into it, a sliding mode, which a Rosenbrock " *
                "method cannot integrate: it needs the exact Jacobian and time derivative of the sliding vector " *
                "field (spec/methods.md §16.5); use an SDIRK or explicit method"
        )
    )
    if length(mode.sliding) > 1
        _, each = _slide(s, mode, u, p, t)
        for (j, fj, _, _, _) in each, (k, _, dmk, dpk, _) in each
            (j == k || (joined !== nothing && j != joined && k != joined)) && continue
            c = _dg(s, k, fj, u, p, t) - dmk
            abs(c) > _COUPLED * (abs(dmk) + abs(dpk)) && throw(
                UnsupportedError(
                    "the sliding modes on switching surfaces $(s.ks[j]) and $(s.ks[k]) are coupled: the switch on " *
                        "one moves the other's switching function, a sliding mode on two surfaces at once, which is " *
                        "not supported (spec/methods.md §16.7)"
                )
            )
        end
    end
    return
end

"""The mode at the start of an invocation, at `(u, t)` (§16.3)."""
function sw_start!(s::SwitchState, u, p, t)
    g = switching_values(s, u, p, t)
    at_zero = findall(iszero, g)
    mode = SwMode(Int8[x == 0 ? s.zero[i] : x < 0 ? -1 : 1 for (i, x) in enumerate(g)], Int[])
    # Another zero surface can change this one's rates as it adopts its
    # outgoing mode. Validate sliding only once those decisions agree.
    seen = Set{Tuple{Vector{Int8}, Vector{Int}}}()
    free = _FreeRates()
    # The rates of a surface that reads the state are those of the leaf's
    # right-hand side, evaluated before its first step: its held inputs are
    # evaluated here for that (spec/plan.md §5.4.1).
    all(i -> _state_free_rates(s, i), at_zero) || hold!(s.ops, u, p, t)
    while true
        before = (copy(mode.side), copy(mode.sliding))
        for i in at_zero
            _decide!(mode, i, _reached(s, mode, i, s.zero[i], u, p, t, free))
        end
        (length(at_zero) <= 1 || (mode.side, mode.sliding) == before) && break
        before in seen && throw(UnsupportedError("the switching modes at the start of the invocation cycle (spec/methods.md §16.3)"))
        push!(seen, before)
    end
    _check_sliding(s, mode, nothing, u, p, t)
    s.mode = mode
    return s
end

"""The decisions after a step that crossed (§16.4, §16.6), at its end `(u, t)`."""
function sw_after!(s::SwitchState, start, stop, u, p, t)
    n = length(s.ks)
    cross(j) = start[j] >= 0 && stop[j] < 0
    before = s.mode
    mode = SwMode(copy(before.side), copy(before.sliding))
    filter!(mode.sliding) do i
        up = cross(n + 2i)
        (up || cross(n + 2i - 1)) || return true
        mode.side[i] = up ? 1 : -1
        return false
    end
    g = switching_values(s, u, p, t)
    free = _FreeRates()
    for (i, gi) in enumerate(g)
        if cross(i)
            side = gi > 0 ? Int8(1) : gi < 0 ? Int8(-1) : mode.side[i]
            r = _reached(s, mode, i, side, u, p, t, free)
            _decide!(mode, i, r)
            r == 0 && _check_sliding(s, mode, i, u, p, t)
        end
    end
    s.mode = mode
    return s
end

"""
    sw_locate(s, mon, p, h, t, step) -> (lo, hi)

Locates the first crossing of the step from `(u, t)` of size `h` (§16.6):
the bracket `(lo, hi]` of step sizes, at most `100 eps(max(|t|, |t + h|))`
wide, such that the step of size `lo` does not cross and the step of size
`hi` does. `step(x)` takes the step of size `x` and gives its end state, or
`nothing` when it fails. The Illinois variant of regula falsi on `φ`,
bisection where `φ` is not known.
"""
function sw_locate(s::SwitchState, mon, p, h, t, step)
    tol = 100 * eps(max(abs(t), abs(t + h)))
    lo, hi = 0.0, h
    flo = sw_phi(mon, mon)
    fhi = NaN
    un = step(h)
    un === nothing || (fhi = sw_phi(mon, monitors(s, un, p, t + h)))
    kept = 0
    for _ in 1:200
        hi - lo <= tol && break
        x = lo + (hi - lo) * (flo / (flo - fhi))
        (x > lo && x < hi) || (x = 0.5 * (lo + hi))
        x = min(max(x, lo + 0.25 * tol), hi - 0.25 * tol)
        un = step(x)
        f = un === nothing ? NaN : sw_phi(mon, monitors(s, un, p, t + x))
        if isnan(f) || f < 0
            hi, fhi = x, f
            kept == -1 && (flo *= 0.5)
            kept = -1
        else
            lo, flo = x, f
            kept == 1 && (fhi *= 0.5)
            kept = 1
        end
    end
    return lo, hi
end
