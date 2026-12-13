# toy_regime_locate: expected plan contents

spec/toy-problems.md §1.19 (`tests/conformance/toys/regime_locate.esm`): the rhs operator `dyn` over `Box.x` (`x' = s + r on`, the regime `on` written per cell as the operator reference `above(x[i], xc)`, whose definition is `ifelse(v > c, 1, 0)`) and `Box.y` (`y' = -decay (1 + fast)`, `decay = k y` per cell, the regime `fast = ifelse(y < yc, 1, 0)` written elementwise), in a subcycle with `group` `["cell"]`, `limits` `[{"max": 0.5}]`, `resolution` `"none"` and `tolerance` (spec/run-config.md §4.8; spec/methods.md §18.3, §18.6; D196, D209-D212), whose child is the ROS2 leaf over `dyn` (`dt` `step`, `linsolve` `dense_lu`, `dt_scope` `global`). `step` `{"dt": 1, "hit": []}`. `group_dims` `{"Box.x": [1], "Box.y": [1]}`. The operator `dyn` holds `Box.fast` and `Box.on` (`"held": ["Box.fast", "Box.on"]`, spec/plan.md §5.4.1).

## hold

`tolerance` `{"abstol": 1e-08, "hold": ["Box.fast", "Box.on"], "reltol": 0.0001}`. **Derived.** dyn.held.esm, dyn.jacobian.esm, dyn.rhs.esm.

## locate

As `hold`, with `"locate": ["Box.on", "Box.fast"]` and `"switching": ["Box.on", "Box.fast"]` in `tolerance` (spec/plan.md §6.10, §7.1, D212): one switching function per regime. **Derived.** As `hold`, and `trials.switching.esm` (kind `switching`, operator `trials`): `FrozenEval.frozen_1` is `Box.on` and `frozen_2` `Box.fast` (each over `cell`, read cell by cell), `frozen_3` the switching function of `on`, the `faq` over `i` (`{"from": "cell"}`) of the reference `above__switching_1` with bindings `{"v": x[i], "c": xc}` (the reference's own `faq` and bindings), and `frozen_4` that of `fast`, the `faq` over `_s1` of `y[_s1] - yc` (the elementwise comparison read per cell). The component `Box` carries the definition `above`, and `FrozenEval` the derived definition `above__switching_1`, `{"params": ["v", "c"], "body": v - c}`: nothing is expanded.
