# The leaf's sum of operators as a `SciMLBase.ODEFunction` (operator-interface.md
# §5, D33), so OrdinaryDiffEq can integrate the same problem as an oracle.
# (A SciMLBase package extension until SciMLBase became a dependency.)

function odefunction(ops::OperatorSum; inplace::Bool = true)
    # Unbound planned operators act on the full model state.
    has_jac = all(op -> provides(op, :jac) && (!(op isa PlannedOperator) || isempty(op.unscattered_reads)), ops.ops)
    has_tgrad = all(op -> !depends_on_t(op) || provides(op, :ft), ops.ops)
    if inplace
        f! = (du, u, p, t) -> (eval_rhs!(du, ops, u, p, t); nothing)
        jac = has_jac ? (J, u, p, t) -> (fill!(J, zero(eltype(J))); jac!(ops, DenseJacobian(J), u, p, t); J) : nothing
        tgrad = has_tgrad ? (dT, u, p, t) -> (fill!(dT, zero(eltype(dT))); ft!(ops, dT, u, p, t); dT) : nothing
        vjp = all(op -> provides(op, :vjp_u), ops.ops) ?
            (out, w, u, p, t) -> (fill!(out, zero(eltype(out))); vjp_u!(ops, out, u, p, t, w); out) : nothing
        jvp = all(op -> provides(op, :jvp_u), ops.ops) ?
            (out, v, u, p, t) -> (fill!(out, zero(eltype(out))); jvp_u!(ops, out, u, p, t, v); out) : nothing
        return SciMLBase.ODEFunction{true}(f!; jac, tgrad, vjp, jvp)
    else
        _T(u, p, t) = promote_type(eltype(u), eltype(p), typeof(t))
        f = function (u, p, t)
            du = zeros(_T(u, p, t), length(u))
            eval_rhs!(du, ops, u, p, t)
            return du
        end
        jac_oop = function (u, p, t)
            J = zeros(_T(u, p, t), length(u), length(u))
            jac!(ops, DenseJacobian(J), u, p, t)
            return J
        end
        tgrad_oop = function (u, p, t)
            dT = zeros(_T(u, p, t), length(u))
            ft!(ops, dT, u, p, t)
            return dT
        end
        return SciMLBase.ODEFunction{false}(f; jac = has_jac ? jac_oop : nothing, tgrad = has_tgrad ? tgrad_oop : nothing)
    end
end

odefunction(leaf::LeafNode; kw...) = odefunction(leaf.ops; kw...)
