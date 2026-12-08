# Operator bind_dt

An operator's `bind_dt` applies wherever the operator is advanced (spec/run-config.md §3.1, §4.4): a `leaf` or `coupled` node's bindings are its own `bind_dt` with those of the operators it names, in its list or in `frozen`, and the plan writes them all as the node's `bind_dt` (spec/plan.md §7.1). `Relax` writes $D(x) = (\text{target} - x)/\text{dt}$, so one forward Euler step of size $h$ with `Relax.dt` bound to $h$ lands $x$ on `target` (2) exactly; unbound, `Relax.dt` keeps its default 1 and $x$ moves by $h \cdot 2$.

## leaf

Operators `relax` (Relax, `bind_dt` `{"Relax.dt": "node"}`) and `decay` (Decay), each advanced by a forward Euler leaf with `dt: "step"`, in sequence, macro step 0.25. The `relax` leaf gives no `bind_dt` of its own; its resolved node has `"bind_dt": {"Relax.dt": "node"}`, from the operator. The `decay` leaf has no `bind_dt`. The `relax` plan entry has no `bind_dt`. The runtimes reach $x = 2$ after every macro step, and $y = 0.875^n$.

## frozen

One forward Euler leaf of `decay` with `dt: "step"` and `frozen: ["relax"]`, `relax` binding `Relax.dt` to `"leaf"`: the resolved leaf has `"bind_dt": {"Relax.dt": "leaf"}`, from its frozen operator. `relax` runs only frozen, so it has no Jacobian document (D151). The frozen tendency $(2 - x)/h$ at the step's start, added to the step, lands $x$ on 2 after every macro step.
