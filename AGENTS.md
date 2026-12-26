# Instructions for contributors and coding agents

## Where decisions go

Do not add entries to [`docs/decisions.md`](docs/decisions.md) or assign new D-numbers. The log is frozen: every pull request that added a row at its end conflicted with every other one. Instead:

- State the behavior that was decided in the section of [`spec/`](spec/) that governs it. If the reason is not obvious, add a sentence or two giving it.
- If the decision concerns design rather than what implementations must do, put it in [`docs/architecture.md`](docs/architecture.md).
- When a decision changes, edit that text to say what is true now. Do not keep the old rule beside it.
- Put rejected alternatives, measurements and history in the pull request description.
- In code comments and tests, cite the spec section (`spec/methods.md §15.4`), not a D-number. Existing D-number citations remain valid.

A pull request opened before the log was frozen may keep the entries it already has.
