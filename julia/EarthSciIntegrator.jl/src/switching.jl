# Switching surfaces of `ifelse` predicates (spec/methods.md §16), as the Rust
# implementation's `switching` module does them.
#
# Two halves:
# - the documents (`discover`, `with_shifts`, `switching_document`): a plan's
#   right-hand-side document names its switching functions in the conditions
#   of its `ifelse`s. The runtime finds them when it loads the plan, rewrites
#   the operator's documents so that a parameter per surface can hold each
#   comparison on one side (the shift), and builds a document that evaluates
#   the switching functions themselves;
# - the leaf (`SwitchState`, `Switched`): an adaptive leaf integrates each
#   smooth piece with its comparisons held on one side, locates the step on
#   which a switching function changes sign, decides on the surface whether
#   the trajectory crosses it or slides along it, and integrates the sliding
#   (Filippov) vector field while both sides point into the surface.

"""The model component of the shift parameters `shift_K` and switching functions `g_K` the runtime adds (spec/methods.md §16.2)."""
const SWITCHING_MODEL = "SwitchingEval"

const _COMPARISONS = ("<", "<=", ">", ">=")
const _SCALAR_OPS = Set{String}(
    [
        "+", "-", "*", "/", "^", "exp", "log", "log10", "sqrt", "abs", "min", "max", "sin", "cos",
        "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "sign", "floor", "ceil",
        "ifelse", "<", "<=", ">", ">=", "and", "or", "not",
    ]
)

"""A switching surface `g = a - b = 0` (spec/methods.md §16.1): the operands of the comparison as the document writes them."""
struct Surface
    a::Any
    b::Any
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
surface_key(a, b) = sprint(io -> _canon(io, Any[a, b]))
surface_key(s::Surface) = surface_key(s.a, s.b)

_op(e) = e isa AbstractDict ? get(e, "op", nothing) : nothing
_args(e) = e isa AbstractDict ? get(e, "args", Any[]) : Any[]

"""What a document says about its variables (full names `Model.var`)."""
struct _DocNames
    shaped::Dict{String, Bool}
    states::Set{String}
    observed::Dict{String, Any}
end

function _DocNames(doc)
    n = _DocNames(Dict{String, Bool}(), Set{String}(), Dict{String, Any}())
    for (mname, m) in get(doc, "models", Dict())
        for (v, d) in get(m, "variables", Dict())
            n.shaped["$mname.$v"] = haskey(d, "shape")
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
    return n
end

# Whether `e` is a scalar: a number, `t`, an unshaped variable (an observed
# only when its definition is a scalar too), or one of the scalar operators
# over scalars (spec/methods.md §16.1).
function _scalar(n::_DocNames, e, seen::Vector{String})
    e isa Number && !(e isa Bool) && return true
    if e isa AbstractString
        e == "t" && return true
        get(n.shaped, e, true) && return false
        e in seen && return false
        d = get(n.observed, e, nothing)
        d === nothing && return true
        push!(seen, e)
        r = _scalar(n, d, seen)
        pop!(seen)
        return r
    end
    e isa AbstractDict || return false
    op = get(e, "op", nothing)
    (op isa AbstractString && op in _SCALAR_OPS) || return false
    all(k -> k == "op" || k == "args", keys(e)) || return false
    a = get(e, "args", nothing)
    return a isa AbstractVector && all(x -> _scalar(n, x, seen), a)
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

"""The equations of `doc`, models in code-point order of their names, each model's in document order."""
_equations(doc) = Any[eq for k in sort!(collect(keys(doc["models"]))) for eq in get(doc["models"][k], "equations", Any[])]

"""
    discover(doc) -> Vector{Surface}

The switching surfaces of a right-hand-side document (spec/methods.md §16.1),
in order of first appearance: the comparisons `a < b`, `a <= b`, `a > b`,
`a >= b` in the conditions of its `ifelse`s (through `and`, `or` and `not`)
whose operands are scalars, at least one of which varies along a
trajectory. An `ifelse` inside an array construct (`faq`, `makearray`, ...)
or an expression template is left out, as is one whose operands are arrays.
`b < a` is the surface of `a < b`.
"""
function discover(doc)
    names = _DocNames(doc)
    out = Surface[]
    keys_ = Set{String}()
    function conds(c)
        op = _op(c)
        op isa AbstractString || return
        args = _args(c)
        if op in _COMPARISONS && length(args) == 2
            a, b = args[1], args[2]
            if _scalar(names, a, String[]) && _scalar(names, b, String[]) &&
                    (_varies(names, a, String[]) || _varies(names, b, String[])) &&
                    !(surface_key(a, b) in keys_) && !(surface_key(b, a) in keys_)
                push!(keys_, surface_key(a, b))
                push!(out, Surface(a, b))
            end
        elseif op in ("and", "or", "not")
            foreach(conds, args)
        end
        return
    end
    function walk(e)
        op = _op(e)
        (op isa AbstractString && op in _SCALAR_OPS) || return
        args = _args(e)
        if op == "ifelse" && length(args) == 3
            conds(args[1])
            walk(args[2])
            walk(args[3])
        else
            foreach(walk, args)
        end
        return
    end
    for eq in _equations(doc)
        walk(eq["rhs"])
    end
    return out
end

"""The name of shift parameter `k` (plan-wide, 1-based) as a document reads it."""
shift_name(k::Integer) = "$(SWITCHING_MODEL).shift_$k"
"""The name of switching function `k`'s field in a switching document."""
function_name(k::Integer) = "$(SWITCHING_MODEL).g_$k"

"""
    with_shifts(doc, surfaces) -> Union{Nothing, Dict}

`doc` with every comparison of a surface in `surfaces` (`k => surface`,
plan-wide 1-based `k`) given its shift (spec/methods.md §16.2): `a OP b`
becomes `a OP (b + shift_k)` and `b OP a` becomes `b OP (a - shift_k)`,
wherever it appears in the document's equations, and the shift parameters
are declared, at default 0, in [`SWITCHING_MODEL`](@ref). `nothing` when the
document has none of the surfaces' comparisons.
"""
function with_shifts(doc, surfaces::Vector{Pair{Int, Surface}})
    bykey = Dict{String, Tuple{Int, Bool}}()
    for (k, s) in surfaces
        bykey[surface_key(s.a, s.b)] = (k, false)
        bykey[surface_key(s.b, s.a)] = (k, true)
    end
    used = Set{Int}()
    function rewrite(e)
        if e isa AbstractVector
            return Any[rewrite(x) for x in e]
        elseif e isa AbstractDict
            op = get(e, "op", nothing)
            args = get(e, "args", nothing)
            if op isa AbstractString && op in _COMPARISONS && args isa AbstractVector && length(args) == 2
                hit = get(bykey, surface_key(args[1], args[2]), nothing)
                if hit !== nothing
                    k, reversed = hit
                    push!(used, k)
                    d = Dict{String, Any}(k2 => v for (k2, v) in e)
                    d["args"] = Any[args[1], Dict{String, Any}("op" => reversed ? "-" : "+", "args" => Any[args[2], shift_name(k)])]
                    return d
                end
            end
            return Dict{String, Any}(k2 => rewrite(v) for (k2, v) in e)
        end
        return e
    end
    haskey(doc["models"], SWITCHING_MODEL) && error("the document already has a component $SWITCHING_MODEL")
    out = Dict{String, Any}(k => v for (k, v) in doc)
    models = Dict{String, Any}()
    for (mname, m) in doc["models"]
        mm = Dict{String, Any}(k => v for (k, v) in m)
        haskey(m, "equations") && (mm["equations"] = rewrite(m["equations"]))
        models[mname] = mm
    end
    isempty(used) && return nothing
    models[SWITCHING_MODEL] = Dict{String, Any}(
        "variables" => Dict{String, Any}(
            "shift_$k" => Dict{String, Any}("type" => "parameter", "default" => 0.0) for k in sort!(collect(used))
        ),
        "equations" => Any[],
    )
    out["models"] = models
    return out
end

"""
    switching_document(doc, surfaces) -> Dict

The switching document of a right-hand-side document (spec/methods.md
§16.2): the document with every state's derivative 0 and, in
[`SWITCHING_MODEL`](@ref), a state `g_k` per surface whose derivative is
`a - b`, so the program's output at `g_k` is the switching function. The
observed equations stay.
"""
function switching_document(doc, surfaces::Vector{Pair{Int, Surface}})
    haskey(doc["models"], SWITCHING_MODEL) && error("the document already has a component $SWITCHING_MODEL")
    out = Dict{String, Any}(k => v for (k, v) in doc)
    models = Dict{String, Any}()
    for (mname, m) in doc["models"]
        mm = Dict{String, Any}(k => v for (k, v) in m)
        if haskey(m, "equations")
            mm["equations"] = Any[
                _op(eq["lhs"]) == "D" ? Dict{String, Any}("lhs" => eq["lhs"], "rhs" => 0.0) : eq for eq in m["equations"]
            ]
        end
        models[mname] = mm
    end
    vars = Dict{String, Any}()
    eqs = Any[]
    for (k, s) in surfaces
        vars["g_$k"] = Dict{String, Any}("type" => "unknown", "default" => 0.0)
        push!(
            eqs, Dict{String, Any}(
                "lhs" => Dict{String, Any}("op" => "D", "args" => Any["g_$k"], "wrt" => "t"),
                "rhs" => Dict{String, Any}("op" => "-", "args" => Any[s.a, s.b]),
            )
        )
    end
    models[SWITCHING_MODEL] = Dict{String, Any}("variables" => vars, "equations" => eqs)
    out["models"] = models
    return out
end

# ---------------------------------------------------------------------------
# The leaf (spec/methods.md §16.3–§16.6)

"""The plan-wide switching surfaces of an operator, ascending (none by default)."""
switches(::AbstractOperator) = Int[]
switches(s::OperatorSum) = sort!(unique!(reduce(vcat, (switches(op) for op in s.ops); init = Int[])))
"""`out[K] = g_K(u, p, t)` for each of the operator's switching surfaces `K` (spec/methods.md §16.2)."""
switching!(::AbstractOperator, out, u, p, t) = out
function switching!(s::OperatorSum, out, u, p, t)
    for op in s.ops
        switching!(op, out, u, p, t)
    end
    return out
end

"""A leaf's mode (§16.3): the side each surface is held on (-1: `g < 0`, +1: `g > 0`) and the surface it slides on (0: none)."""
struct SwMode
    side::Vector{Int8}
    sliding::Int
end
Base.:(==)(a::SwMode, b::SwMode) = a.side == b.side && a.sliding == b.sliding
_held(m::SwMode, i::Int, s) = (side = copy(m.side); side[i] = Int8(s); SwMode(side, m.sliding == i ? 0 : m.sliding))

"""
The switching state of a leaf invocation: its surfaces (plan-wide, ascending),
the number of the plan's parameters and the length of `p` with every shift
slot the leaf reads, its mode, whether its method can slide (not a Rosenbrock
method, §16.5), the step size the central differences scale with, and its
operators.
"""
mutable struct SwitchState{O}
    ks::Vector{Int}
    nparams::Int
    np::Int
    mode::SwMode
    can_slide::Bool
    scale::Float64
    ops::O
end

"""A leaf's switching state over its operators `ops` with `nparams` parameters, or `nothing` without switching surfaces."""
function SwitchState(ops, nparams::Int, can_slide::Bool)
    ks = switches(ops)
    isempty(ks) && return nothing
    return SwitchState(ks, nparams, nparams + last(ks), SwMode(fill(Int8(1), length(ks)), 0), can_slide, 1.0, ops)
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

"""`p` with the shifts of `mode`."""
function _ext(s::SwitchState, p, mode::SwMode)
    n = length(p)
    q = zeros(Float64, max(s.np, n))
    q[1:n] .= p
    for (i, k) in enumerate(s.ks)
        mode.sliding == i && continue
        q[n + k] = mode.side[i] < 0 ? Inf : -Inf
    end
    return q
end

"""The leaf's switching functions at `(u, t)`, in the order of its surfaces."""
function switching_values(s::SwitchState, u, p, t)
    buf = fill(NaN, last(s.ks))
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

"""`out = f_part(u, p, t)` in `mode` (§16.3): every surface held on its side, and on the sliding surface the Filippov combination of its two sides."""
function _eval_mode!(s::SwitchState, mode::SwMode, part, out, u, p, t)
    if mode.sliding == 0
        eval_rhs!(out, part, u, _ext(s, p, mode), t)
        return out
    end
    i = mode.sliding
    α, fm, fp = _alpha(s, mode, i, u, p, t)
    if part !== s.ops
        fm = zeros(Float64, length(u))
        fp = zeros(Float64, length(u))
        eval_rhs!(fm, part, u, _ext(s, p, _held(mode, i, -1)), t)
        eval_rhs!(fp, part, u, _ext(s, p, _held(mode, i, 1)), t)
    end
    wm, wp = 1.0 - α, α
    @inbounds for j in eachindex(out)
        out[j] = wm * fm[j] + wp * fp[j]
    end
    return out
end

"""`(D₋, D₊, f₋, f₊)` of surface `i` at `(u, t)` in `mode` (§16.4)."""
function _sides(s::SwitchState, mode::SwMode, i::Int, u, p, t)
    fm = zeros(Float64, length(u))
    fp = zeros(Float64, length(u))
    _eval_mode!(s, _held(mode, i, -1), s.ops, fm, u, p, t)
    _eval_mode!(s, _held(mode, i, 1), s.ops, fp, u, p, t)
    return _dg(s, i, fm, u, p, t), _dg(s, i, fp, u, p, t), fm, fp
end

"""The weight `α` of the side `g > 0` on sliding surface `i` (§16.5), and the two sides' fields."""
function _alpha(s::SwitchState, mode::SwMode, i::Int, u, p, t)
    dm, dp, fm, fp = _sides(s, mode, i, u, p, t)
    den = dm - dp
    a = den > 0 ? clamp(dm / den, 0.0, 1.0) : dm <= 0 ? 0.0 : 1.0
    return a, fm, fp
end

eval_rhs!(out, w::Switched, u, p, t) = _eval_mode!(w.s, w.s.mode, w.ops, out, u, p, t)
function rhs!(w::Switched, out, u, p, t)
    f = _eval_mode!(w.s, w.s.mode, w.ops, zeros(Float64, length(u)), u, p, t)
    out .+= f
    return out
end
"""The Jacobian in the leaf's mode (§16.5): of the held sides; while sliding, of the side with the larger weight."""
function jac!(w::Switched, out, u, p, t)
    s, mode = w.s, w.s.mode
    if mode.sliding != 0
        i = mode.sliding
        a, _, _ = _alpha(s, mode, i, u, p, t)
        mode = _held(mode, i, a >= 0.5 ? 1 : -1)
    end
    return jac!(w.ops, out, u, _ext(s, p, mode), t)
end
"""`∂f/∂t` in the leaf's mode, for a Rosenbrock leaf, which never slides (§16.5)."""
ft!(w::Switched, out, u, p, t) = ft!(w.ops, out, u, _ext(w.s, p, w.s.mode), t)

"""
The monitors of §16.6 at `(u, t)`: per surface, `side · g` (`Inf` for the
sliding surface), then, while sliding, `D₋` and `-D₊` of the sliding surface
(`Inf` otherwise).
"""
function monitors(s::SwitchState, u, p, t)
    mode = s.mode
    g = switching_values(s, u, p, t)
    m = Float64[mode.sliding == i ? Inf : Float64(mode.side[i]) * g[i] for i in eachindex(s.ks)]
    if mode.sliding != 0
        dm, dp, _, _ = _sides(s, mode, mode.sliding, u, p, t)
        push!(m, dm, -dp)
    else
        push!(m, Inf, Inf)
    end
    return m
end

"""Whether the monitors `stop` cross from `start` (§16.6)."""
sw_crossed(start, stop) = any(j -> start[j] >= 0 && stop[j] < 0, eachindex(start))
"""`φ`, the smallest monitor among those that start at or above 0 (§16.6)."""
sw_phi(start, m) = minimum((m[j] for j in eachindex(start) if start[j] >= 0); init = Inf)

"""The decision of §16.4 for surface `i`, reached at `(u, t)`: `0` to slide, else the side."""
function _reached(s::SwitchState, mode::SwMode, i::Int, g, u, p, t)
    dm, dp, _, _ = _sides(s, mode, i, u, p, t)
    dm > 0 && dp < 0 && return 0
    dm > 0 && return 1
    dp < 0 && return -1
    g > 0 && return 1
    g < 0 && return -1
    return Int(mode.side[i])
end

function _apply!(s::SwitchState, i::Int, r::Int)
    mode = s.mode
    if r != 0
        side = copy(mode.side)
        side[i] = Int8(r)
        s.mode = SwMode(side, mode.sliding)
        return
    end
    s.can_slide || throw(
        UnsupportedError(
            "both sides of switching surface $(s.ks[i]) point into it, a sliding mode, which a Rosenbrock " *
                "method cannot integrate: it needs the exact Jacobian and time derivative of the sliding vector " *
                "field (spec/methods.md §16.5); use an SDIRK or explicit method"
        )
    )
    mode.sliding != 0 && mode.sliding != i && throw(
        UnsupportedError(
            "the trajectory slides on two switching surfaces at once ($(s.ks[mode.sliding]) and $(s.ks[i])), " *
                "which is not supported (spec/methods.md §16.7)"
        )
    )
    s.mode = SwMode(copy(mode.side), i)
    return
end

"""The mode at the start of an invocation, at `(u, t)` (§16.3)."""
function sw_start!(s::SwitchState, u, p, t)
    g = switching_values(s, u, p, t)
    s.mode = SwMode(Int8[x < 0 ? -1 : 1 for x in g], 0)
    for (i, x) in enumerate(g)
        x == 0 && _apply!(s, i, _reached(s, s.mode, i, x, u, p, t))
    end
    return s
end

"""The decisions after a step that crossed (§16.4, §16.6), at its end `(u, t)`."""
function sw_after!(s::SwitchState, start, stop, u, p, t)
    n = length(s.ks)
    cross(j) = start[j] >= 0 && stop[j] < 0
    i = s.mode.sliding
    if i != 0 && (cross(n + 2) || cross(n + 1))
        side = copy(s.mode.side)
        side[i] = cross(n + 2) ? 1 : -1
        s.mode = SwMode(side, 0)
    end
    g = switching_values(s, u, p, t)
    for (i, gi) in enumerate(g)
        cross(i) && _apply!(s, i, _reached(s, s.mode, i, gi, u, p, t))
    end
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
