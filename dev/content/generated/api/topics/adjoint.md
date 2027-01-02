---
title: "Replay and adjoint"
description: "Replaying a recorded run on its frozen tape and differentiating it with the discrete adjoint."
type: "api"
---


| Operation | Kind | Bindings | Summary |
|---|---|---|---|
| [`gradient`](/generated/api/ref/gradient) | function | Julia | The discrete adjoint gradient of the run's functional on the frozen tape (spec/adjoint.md §2.2): `ū₀ = λ(t₀)` (§6.2) and `p̄` over every parameter, with NaN for every parameter… |
| [`replay`](/generated/api/ref/replay) | function | Julia | Replay the whole run on the frozen tape (spec/adjoint.md §2.2), generic over the element types of `u0` and `p`. |
| [`sensitivities`](/generated/api/ref/sensitivities) | function | Julia | The derivatives of the run's states and functional with respect to a few inputs. |
| [`gradient_result`](/generated/api/ref/gradient_result) | type | Rust | The functional and its gradient. |
| [`sensitivities_result`](/generated/api/ref/sensitivities_result) | type | Julia | What `sensitivities` returns: `names`, one per tangent; `times`, the run's start and output times; `states`, at each of those times the tangents of the model state, a column per… |
| [`tape`](/generated/api/ref/tape) | type | Rust | The tape of a run. |

[All topics](/generated/api)
