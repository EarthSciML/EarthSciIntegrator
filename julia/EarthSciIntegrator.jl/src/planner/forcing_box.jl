# The box of a forcing product's output (spec/plan.md §6.6, D283): the part
# of a data-fed parameter's buffer an operator can write its cotangent in, so
# a forcing product is written, and a runtime adds it, over that box rather
# than over the whole data grid. The Rust planner's `forcing_box.rs` is the
# same procedure; both write the same documents and `boxes` entries.

# Along one dimension: `nothing` for the empty support, `(l, h)` for an
# interval, `:full` for the whole extent.
const _BoxSpan = Union{Nothing, Tuple{Int, Int}, Symbol}

_box_hull(a::_BoxSpan, b::_BoxSpan) =
    a === nothing ? b : b === nothing ? a : (a === :full || b === :full) ? :full : (min(a[1], b[1]), max(a[2], b[2]))

_box_int(v) = v isa Integer && !(v isa Bool) ? Int(v) : nothing
_box_zero(v) = v isa Real && !(v isa Bool) && v == 0
_box_op(v) = v isa AbstractDict ? get(v, "op", nothing) : nothing
_box_args(v) = v isa AbstractDict ? get(v, "args", Any[]) : Any[]
_box_full(n, movable) = Tuple{_BoxSpan, Bool}[(:full, movable) for _ in 1:n]
_box_hullsup(a, b) = Tuple{_BoxSpan, Bool}[(_box_hull(x[1], y[1]), x[2] && y[2]) for (x, y) in zip(a, b)]
_box_outidx(faq) = get(faq, "output_idx", Any[])

function _box_range(faq, s)
    r = get(get(faq, "ranges", Dict{String, Any}()), s, nothing)
    (r isa AbstractVector && length(r) == 2) || return nothing
    a, b = _box_int(r[1]), _box_int(r[2])
    (a === nothing || b === nothing) && return nothing
    return (a, b)
end

function _box_shiftable(e, s)
    if e isa AbstractDict
        if _box_op(e) == "faq" && (haskey(get(e, "ranges", Dict{String, Any}()), s) || any(==(s), _box_outidx(e)))
            return false
        end
        b = get(e, "bindings", nothing)
        b isa AbstractDict && any(x -> x == s, values(b)) && return false
        return all(x -> _box_shiftable(x, s), values(e))
    elseif e isa AbstractVector
        return all(x -> _box_shiftable(x, s), e)
    end
    return true
end

_box_movable(faq, s) = count(==(s), _box_outidx(faq)) == 1 &&
    (!haskey(faq, "expr") || _box_shiftable(faq["expr"], s)) &&
    (!haskey(faq, "filter") || _box_shiftable(faq["filter"], s))

function _box_interval(faq, e)
    if e isa Real
        k = _box_int(e)
        return k === nothing ? nothing : (k, k)
    elseif e isa AbstractString
        any(==(e), _box_outidx(faq)) && return nothing
        return _box_range(faq, e)
    elseif e isa AbstractDict
        a = _box_args(e)
        o = _box_op(e)
        try
            if o == "+" && length(a) >= 1
                l, h = 0, 0
                for x in a
                    iv = _box_interval(faq, x)
                    iv === nothing && return nothing
                    l, h = Base.checked_add(l, iv[1]), Base.checked_add(h, iv[2])
                end
                return (l, h)
            elseif o == "-" && length(a) == 1
                iv = _box_interval(faq, a[1])
                iv === nothing && return nothing
                return (Base.checked_neg(iv[2]), Base.checked_neg(iv[1]))
            elseif o == "-" && length(a) == 2
                x, y = _box_interval(faq, a[1]), _box_interval(faq, a[2])
                (x === nothing || y === nothing) && return nothing
                return (Base.checked_sub(x[1], y[2]), Base.checked_sub(x[2], y[1]))
            elseif o == "*" && length(a) >= 1
                l, h = 1, 1
                for x in a
                    iv = _box_interval(faq, x)
                    iv === nothing && return nothing
                    p = (Base.checked_mul(l, iv[1]), Base.checked_mul(l, iv[2]), Base.checked_mul(h, iv[1]), Base.checked_mul(h, iv[2]))
                    l, h = minimum(p), maximum(p)
                end
                return (l, h)
            elseif (o == "min" || o == "max") && length(a) >= 1
                ivs = [_box_interval(faq, x) for x in a]
                any(isnothing, ivs) && return nothing
                f = o == "min" ? minimum : maximum
                return (f(first, ivs), f(last, ivs))
            end
        catch e
            e isa OverflowError && return nothing
            rethrow()
        end
    end
    return nothing
end

# The integer k when e is s + k: s, s + k, k + s or s - k for an integer k.
function _box_plus_constant(e, s)
    e == s && return 0
    a = _box_args(e)
    (e isa AbstractDict && length(a) == 2) || return nothing
    o = _box_op(e)
    if o == "+" && a[1] == s
        return _box_int(a[2])
    elseif o == "+" && a[2] == s
        return _box_int(a[1])
    elseif o == "-" && a[1] == s
        k = _box_int(a[2])
        return (k === nothing || k == typemin(Int)) ? nothing : -k
    end
    return nothing
end

function _box_conjuncts!(out, e)
    if _box_op(e) == "and"
        for a in _box_args(e)
            _box_conjuncts!(out, a)
        end
    else
        push!(out, e)
    end
    return out
end

function _box_faq_entry(faq, entry)::Tuple{_BoxSpan, Bool}
    k = _box_int(entry)
    k === nothing || return ((k, k), true)
    entry isa AbstractString || return (:full, false)
    s = entry
    r = _box_range(faq, s)
    r === nothing && return (:full, false)
    a, b = r
    if haskey(faq, "filter")
        for c in _box_conjuncts!(Any[], faq["filter"])
            (_box_op(c) == "==" && length(_box_args(c)) == 2) || continue
            x, y = _box_args(c)
            # E == s + k (either way round) bounds s by E - k; E reads no
            # output index, so it cannot read s.
            kx, ky = _box_plus_constant(x, s), _box_plus_constant(y, s)
            other, k = if kx === nothing && ky !== nothing
                x, ky
            elseif kx !== nothing && ky === nothing
                y, kx
            else
                continue
            end
            iv = _box_interval(faq, other)
            iv === nothing && continue
            l, h = try
                Base.checked_sub(iv[1], k), Base.checked_sub(iv[2], k)
            catch err
                err isa OverflowError || rethrow()
                continue
            end
            a, b = max(a, l), min(b, h)
        end
    end
    a > b && return (:full, false)   # an empty intersection: the full extent (§6.6)
    return ((a, b), _box_movable(faq, s))
end

function _box_faq_support(faq, n)
    idx = _box_outidx(faq)
    length(idx) == n || return _box_full(n, false)
    return Tuple{_BoxSpan, Bool}[_box_faq_entry(faq, x) for x in idx]
end

_box_value_moves(v, n) = v isa Real ? fill(true, n) :
    (_box_op(v) == "faq" && length(_box_outidx(v)) == n) ?
    Bool[_box_int(x) !== nothing || (x isa AbstractString && _box_range(v, x) !== nothing && _box_movable(v, x)) for x in _box_outidx(v)] :
    fill(false, n)

function _box_support(e, n)
    if e isa Real
        return _box_zero(e) ? Tuple{_BoxSpan, Bool}[(nothing, true) for _ in 1:n] : _box_full(n, true)
    end
    o = _box_op(e)
    if o == "+"
        acc = Tuple{_BoxSpan, Bool}[(nothing, true) for _ in 1:n]
        for a in _box_args(e)
            acc = _box_hullsup(acc, _box_support(a, n))
        end
        return acc
    elseif o == "makearray"
        regions, vals = get(e, "regions", nothing), get(e, "values", nothing)
        (regions isa AbstractVector && vals isa AbstractVector && length(regions) == length(vals)) || return _box_full(n, false)
        acc = Tuple{_BoxSpan, Bool}[(nothing, true) for _ in 1:n]
        for (r, v) in zip(regions, vals)
            (r isa AbstractVector && length(r) == n) || return _box_full(n, false)
            ivs = Tuple{Int, Int}[]
            for p in r
                (p isa AbstractVector && length(p) == 2) || return _box_full(n, false)
                a, b = _box_int(p[1]), _box_int(p[2])
                (a === nothing || b === nothing) && return _box_full(n, false)
                push!(ivs, (a, b))
            end
            (v isa Real && _box_zero(v)) && continue
            moves = _box_value_moves(v, n)
            acc = _box_hullsup(acc, Tuple{_BoxSpan, Bool}[(iv, m) for (iv, m) in zip(ivs, moves)])
        end
        return acc
    elseif o == "faq"
        return _box_faq_support(e, n)
    end
    return _box_full(n, false)
end

_box_shifted(s, c::Int) = c == 0 ? String(s) :
    c > 0 ? Dict{String, Any}("op" => "+", "args" => Any[String(s), c]) :
    Dict{String, Any}("op" => "-", "args" => Any[String(s), -c])

function _box_substitute(e, s, o::Int)
    e isa AbstractString && return e == s ? _box_shifted(s, o) : e
    e isa AbstractDict || return e
    p = _box_op(e)
    a = _box_args(e)
    if (p == "+" || p == "-") && length(a) == 2
        if a[1] == s && _box_int(a[2]) !== nothing
            k = _box_int(a[2])
            return _box_shifted(s, p == "+" ? k + o : o - k)
        end
        if p == "+" && a[2] == s && _box_int(a[1]) !== nothing
            return _box_shifted(s, _box_int(a[1]) + o)
        end
    end
    out = Dict{String, Any}()
    for (k, v) in e
        out[k] = if k in ("args", "expr", "filter", "values")
            v isa AbstractVector ? Any[_box_substitute(x, s, o) for x in v] : _box_substitute(v, s, o)
        else
            v
        end
    end
    return out
end

function _box_rewrite_faq(faq, b)
    out = Dict{String, Any}(k => v for (k, v) in faq)
    idx = collect(Any, _box_outidx(faq))
    newidx = copy(idx)
    ranges = Dict{String, Any}(k => v for (k, v) in get(faq, "ranges", Dict{String, Any}()))
    for (d, entry) in enumerate(idx)
        b[d] === nothing && continue
        l, h = b[d]
        o = l - 1
        k = _box_int(entry)
        if k !== nothing
            newidx[d] = k - o
            continue
        end
        entry isa AbstractString || error("forcing box: an unmovable output entry")
        r = _box_range(faq, entry)
        r === nothing && error("forcing box: no range of $entry")
        ranges[entry] = Any[max(r[1], l) - o, min(r[2], h) - o]
        if o != 0
            for key in ("expr", "filter")
                haskey(out, key) && (out[key] = _box_substitute(out[key], entry, o))
            end
        end
    end
    haskey(faq, "ranges") && (out["ranges"] = ranges)
    out["output_idx"] = newidx
    return out
end

function _box_rewrite(e, b)
    e isa Real && return e
    o = _box_op(e)
    if o == "+"
        out = Dict{String, Any}(k => v for (k, v) in e)
        out["args"] = Any[_box_rewrite(a, b) for a in _box_args(e)]
        return out
    elseif o == "makearray"
        out = Dict{String, Any}(k => v for (k, v) in e)
        rs, vs = Any[], Any[]
        for (r, v) in zip(e["regions"], e["values"])
            nr = Any[]
            empty = false
            for (d, p) in enumerate(r)
                a, h0 = _box_int(p[1]), _box_int(p[2])
                if b[d] === nothing
                    push!(nr, Any[a, h0])
                else
                    l, h = b[d]
                    x, y = max(a, l) - (l - 1), min(h0, h) - (l - 1)
                    empty |= x > y
                    push!(nr, Any[x, y])
                end
            end
            if empty
                (v isa Real && _box_zero(v)) && continue
                error("forcing box: a region that writes outside its box")
            end
            push!(rs, nr)
            push!(vs, _box_op(v) == "faq" ? _box_rewrite_faq(v, b) : v)
        end
        out["regions"] = rs
        out["values"] = vs
        return out
    elseif o == "faq"
        return _box_rewrite_faq(e, b)
    end
    error("forcing box: an expression whose writes cannot be moved")
end

function _box_find_model(models, var)
    for m in values(models)
        haskey(get(m, "variables", Dict{String, Any}()), var) && return m
        subs = get(m, "subsystems", nothing)
        if subs isa AbstractDict
            x = _box_find_model(subs, var)
            x === nothing || return x
        end
    end
    return nothing
end

"""
    box_outputs!(doc, outputs) -> Dict

§6.6 (D283): writes each forcing output of the product document `doc` over
its box, `outputs` its `parameter => output variable` pairs, and returns the
plan entry's `boxes`.
"""
function box_outputs!(doc::AbstractDict, outputs)
    sets = doc["index_sets"]
    boxes = Dict{String, Any}()
    new_sets = Pair{String, Int}[]
    for (param, var) in outputs
        param, var = String(param), String(var)
        model = _box_find_model(doc["models"], var)
        model === nothing && error("forcing box: no declaration of $var")
        shape = collect(Any, model["variables"][var]["shape"])
        dims = Int[Int(sets[String(x)]["size"]) for x in shape]
        n = length(dims)
        i = findfirst(e -> _box_op(e["lhs"]) == "D" && first(_box_args(e["lhs"])) == var, model["equations"])
        i === nothing && error("forcing box: no equation D($var)")
        eq = model["equations"][i]
        sup = n == 0 ? Tuple{_BoxSpan, Bool}[] : _box_support(eq["rhs"], n)
        b = Union{Nothing, Tuple{Int, Int}}[]
        for ((s, m), nd) in zip(sup, dims)
            push!(
                b, if !m || s === :full
                    nothing
                elseif s === nothing
                    nd > 1 ? (1, 1) : nothing
                else
                    l, h = max(s[1], 1), min(s[2], nd)
                    (l > 1 || h < nd) ? (l, max(h, l)) : nothing
                end
            )
        end
        offset = Int[x === nothing ? 0 : x[1] - 1 for x in b]
        bshape = Int[x === nothing ? nd : x[2] - x[1] + 1 for (x, nd) in zip(b, dims)]
        if any(!isnothing, b)
            eq["rhs"] = _box_rewrite(eq["rhs"], b)
            newshape = copy(shape)
            for (d, x) in enumerate(b)
                x === nothing && continue
                name = "$(var)_d$d"
                newshape[d] = name
                push!(new_sets, name => x[2] - x[1] + 1)
            end
            model["variables"][var]["shape"] = newshape
        end
        boxes[param] = Dict{String, Any}("offset" => offset, "shape" => bshape)
    end
    for (name, size) in new_sets
        haskey(sets, name) && error("forcing box: the index set $name exists")
        sets[name] = Dict{String, Any}("kind" => "interval", "size" => size)
    end
    return boxes
end
