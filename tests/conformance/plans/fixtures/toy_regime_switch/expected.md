# toy_regime_switch: expected plan contents

spec/toy-problems.md §1.18 (`tests/conformance/toys/regime_switch.esm`): the rhs operator `dyn` over `Box.x` (`x' = s + r on`, the observed regime `on = ifelse(x > xc, 1, 0)` at each cell) and `Box.y` (`y' = -k y`), in a subcycle with `group` `["cell"]`, `limits` `[{"max": 0.5}]`, `resolution` `"none"` and `tolerance` (spec/run-config.md §4.8; spec/methods.md §18.3; D196, D209-D211), whose child is the ROS2 leaf over `dyn` (`dt` `step`, `linsolve` `dense_lu`, `dt_scope` `global`). `step` `{"dt": 1, "hit": []}`.

## hold

The subcycle's `tolerance` is `{"abstol": 1e-08, "hold": ["Box.on"], "reltol": 0.0001}`: `hold` as written (D209). `group_dims` `{"Box.x": [1], "Box.y": [1]}`. The operator `dyn` holds `Box.on` (`"held": ["Box.on"]`, spec/plan.md §5.4.1): the leaf reads it and the subcycle's `tolerance.hold` names it, as a `freeze` entry of the leaf would. **Derived.** dyn.jacobian.esm, dyn.rhs.esm, and the held-values document of `dyn`; `Box.on` is a state of `dyn`'s documents with the zero right-hand side.

## nohold

As `hold` without `tolerance.hold`: `tolerance` `{"abstol": 1e-08, "reltol": 0.0001}`, and `dyn` holds nothing; its documents carry the definition of `Box.on`.
