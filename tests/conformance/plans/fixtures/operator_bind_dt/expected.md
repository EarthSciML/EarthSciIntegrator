# Operator bind_dt

An operator's `bind_dt` applies wherever the operator is advanced (spec/run-config.md §3.1, §4.4): a `leaf` or `coupled` node's bindings are its own `bind_dt` with those of the operators it names, in its list or in `frozen`, and the plan writes them all as the node's `bind_dt` (spec/plan.md §7.1). `Relax` writes $D(x) = (\text{target} - x)/\text{dt}$, so one forward Euler step of size $h$ with `Relax.dt` bound to $h$ lands $x$ on `target` (2) exactly; unbound, `Relax.dt` keeps its default 1 and $x$ moves by $h \cdot 2$.

## leaf

Operators `relax` (Relax, `bind_dt` `{"Relax.dt": "node"}`) and `decay` (Decay), each advanced by a forward Euler leaf with `dt: "step"`, in sequence, macro step 0.25. The `relax` leaf gives no `bind_dt` of its own; its resolved node has `"bind_dt": {"Relax.dt": "node"}`, from the operator. The `decay` leaf has no `bind_dt`. The `relax` plan entry has no `bind_dt`. The runtimes reach $x = 2$ after every macro step, and $y = 0.875^n$.

## frozen

One forward Euler leaf of `decay` with `dt: "step"` and `frozen: ["relax"]`, `relax` binding `Relax.dt` to `"leaf"`: the resolved leaf has `"bind_dt": {"Relax.dt": "leaf"}`, from its frozen operator. `relax` runs only frozen, so it has no Jacobian document (D151). The frozen tendency $(2 - x)/h$ at the step's start, added to the step, lands $x$ on 2 after every macro step.

## subcycle

`relax` binds `Relax.dt` to `"node"`, and its forward Euler leaf (`dt` 0.0625) is the child of a `subcycle` with `n` 2, followed in sequence by the `decay` leaf with `dt: "step"`. The resolved `relax` leaf has `"bind_dt": {"Relax.dt": "node"}`, from the operator. `"node"` is the Δ the leaf received, the substep 0.125 (spec/run-config.md §4.4, §4.8): neither the leaf's step 0.0625 nor the macro step. Each forward Euler step then halves $2 - x$, four steps per macro step, so $x = 2 - 2^{1 - 4n}$ after macro step $n$ (bound to the leaf's step, $x$ would land on 2; bound to the macro step, $2 - x$ would shrink by $3/4$ per step), and $y = 0.875^n$.

## coupled

As `subcycle` with one `coupled` node of `relax` and `decay` (forward Euler, `dt` 0.0625, no algebraic operators) as the subcycle's child: the resolved node has `"bind_dt": {"Relax.dt": "node"}`, and the runtimes give the same $x$, with $y = (1 - 0.0625 \cdot 0.5)^{4n}$.
