# controller

`controller.py` runs one tutor turn: extraction, the fidelity gate, the math verifier, and the action.

| verdict from the math verifier | action |
|---|---|
| `NO_ERROR` | `CONFIRM` |
| `HAS_ERROR` with a confirmed step in range | `CORRECT`, quoting that step's span of the student's text (softly worded when the backing is model-only) |
| anything else | `CLARIFY`, quoting the suspected step when there is one |
| no key, or the math check unavailable | `UNRESOLVED` |

Policies (`guarded`, `verbatim`, `verified-edits`, `graded-edits`, `trusted-edits`) are described in the module
docstring and the root README. `graded-edits` is the one that lets an approved rewrite decide the feedback;
`trusted-edits` grades rewrites with no fidelity check and exists for the ablations.

`head.py` is the controller head for systems that produce no steps (the single-call baselines): it anchors the
model's quote in the student's text, exactly or to the closest sentence, and turns an unanchorable correction into a
question.

`cli.py` is the `tutor` command: `demo`, `run case.json [--policy ...] [--rule v4|v3|v1]`, `serve`, `artifacts`.
`examples/` has two cases, one with a rewrite that silently fixes the student's mistake.
