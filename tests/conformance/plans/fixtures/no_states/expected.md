# no_states: expected plan contents

A model with nothing to integrate (D226): the parameter `S.a` = 2.0 and the observed `S.b = a a + t`, no state. `solver.time_span` is 0–1.

## auto

`schedule: "auto"`, `step.dt` 0.5.

**Terms and operators.** None: `operators` is `{}`.

**Schedule.** The empty sequence, `{"id": "root", "sequence": []}` (spec/run-config.md §4.1).

**Other keys.** `step` `{"dt": 0.5, "hit": []}`; `time` `{"start": 0, "end": 1}`; `partition` `{"ranks": [1, 1], "shards": {}, "tiles": [1, 1]}`; `precision` `{}`; `validation` the `rhs_sum` entry alone, passed.

**Derived documents.** `state.esm` alone, kind `state`, no `operator` (spec/plan.md §6.11): `S` declares `a` and no state, with no equation, so a runtime reads the parameters from it and runs over the empty state vector. `S.b` is read through the observed document of the model (spec/operator-interface.md §8.5): 4.5 at `t` = 0.5.
