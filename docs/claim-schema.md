# Claim schema

Shared between the verifier's extractor (Miguel) and the hand-written reasoning traces (Upamanyu).
One format, two producers. Draft v0.1, Nov 6, 2026. Change it here, not in code comments.

## Unit of verification

One **tutor burst**: a maximal run of consecutive TUTOR lines in a replay (the dataset stores
each sentence group as its own line, so what the paper calls a tutor turn is a burst of 1 to 5
lines). The verifier sees the full context before the burst and the burst itself, nothing after.

## Top-level object

```json
{
  "case_id": "claude-opus-4-8__plain__056dd847__b0",
  "board": { ... },
  "claims": [ ... ]
}
```

## Board state

The problem being worked and every quantity established so far, as the verifier understood it
from the context. Every entry has a `source` tag so we can trace a wrong verdict to a wrong input.

```json
"board": {
  "problem": {
    "text": "Add together 1.8kg and 473g, giving your answer in kilograms.",
    "source": "enrichment",
    "turn": 231
  },
  "quantities": [
    {"id": "q1", "name": "mass_a", "value": "1.8", "unit": "kg", "source": "enrichment", "turn": 231},
    {"id": "q2", "name": "mass_b", "value": "473", "unit": "g", "source": "enrichment", "turn": 231},
    {"id": "q3", "name": "student_answer", "value": "243", "source": "student_said", "turn": 143}
  ]
}
```

- `source` is one of `enrichment` (a bracketed whiteboard description, written by Gemini),
  `tutor_said` (an earlier tutor line, human or AI), `student_said`, or `problem_text` when the
  problem itself is quoted in a turn.
- `turn` is the `turn_number` of the line the entry came from.
- `value` is a string in SymPy-parsable form: `"1.8"`, `"473"`, `"2/3"`, `"x"`. Never a float.
- `unit` is optional and is **not checked** in v1. It exists so a human can read the board.
- If the problem cannot be found, `problem` is `null`. Claims that need it become unresolved.

## Claims

One entry per atomic mathematical assertion in the burst, in order of appearance.

```json
{
  "id": "c1",
  "span": "when you divide 473 by 1000, you get 0.473",
  "kind": "step",
  "formal": {"lhs": "473/1000", "rel": "=", "rhs": "0.473"},
  "approximate": false,
  "depends_on": ["q2"],
  "status": null,
  "unresolved": null
}
```

Fields:

- `span`: the exact, contiguous substring of the burst the claim came from. Verbatim, including
  typos. A claim with no span does not exist. If one sentence makes two claims, both quote the
  same sentence or overlapping parts of it.
- `kind`:
  - `given`: restates a fact from the problem or board ("we have 1.8 kilograms").
  - `step`: an intermediate computation or relation ("473 divided by 1000 is 0.473").
  - `conclusion`: the final answer to the problem or sub-problem ("so the answer is 2.273 kg").
  - `endorsement`: the tutor affirms or rejects a student's stated value ("Yes, 21!"). The formal
    claim is the student's statement; `depends_on` names the board quantity holding it.
  - `method`: a statement about what operation to use ("you need a common denominator"). Extracted
    and kept, **not checked in v1**. `formal` is `null`.
- `formal`: `{lhs, rel, rhs}` with SymPy-parsable strings and `rel` in `=`, `!=`, `<`, `>`, `<=`,
  `>=`. Divisibility and remainders use `mod`: `{"lhs": "17 mod 5", "rel": "=", "rhs": "2"}`.
  Variables are single letters introduced by the problem or an earlier claim. Numbers written in
  words are converted ("two hundred thirteen" becomes `213`). Fractions stay as fractions (`2/3`),
  never decimals, unless the tutor said a decimal.
- `approximate`: true when the tutor marked it as approximate ("about", "roughly", "around",
  "close to", "approximately"). Checked to the number of decimal places the tutor stated.
- `depends_on`: ids of board quantities (`q*`) and earlier claims (`c*`) this claim uses. The
  checker substitutes those values before evaluating. An empty list means the claim is
  self-contained ("3 times 4 is 12").
- `status`: filled by the checker, never by the extractor. One of:
  - `correct`
  - `incorrect`
  - `follows_from_error`: would be correct if its dependencies were, but a dependency is incorrect.
  - `unresolved`: cannot be evaluated; see `unresolved`.
- `unresolved`: `null` or `{"reason": ..., "missing": ..., "hypotheses": [...]}`.
  - `reason` is one of `missing_problem`, `missing_referent` ("that one", "this number"),
    `missing_student_value` (tutor endorses something the transcript does not show),
    `ambiguous_reading`, `unparseable`.
  - `missing` is one sentence naming the missing fact.
  - `hypotheses` is present only for `ambiguous_reading`: two or more candidate `formal` objects,
    each with a one-line reading. The verifier reports the verdict under each. This is the
    simple form of SHELDON: keep both readings, check whether the context discriminates, and
    if it does not, stay unresolved rather than pick one.

## Verifier output

The checker returns the same object with `status` filled and a `rationale` added to each
non-correct claim:

```json
"rationale": {
  "computed": "213",
  "stated": "243",
  "because_of": null,
  "pivot": "71 * 3 evaluates to 213, not 243"
}
```

- `because_of` is the id of the incorrect dependency for `follows_from_error`, else `null`.
- `pivot` is one deterministic sentence built from the formal objects. No LLM writes it.

## Reasoning traces (Upamanyu)

A hand-written trace is the `claims` array for one burst, with `status` left `null`, plus a
hand-written `board`. Write it exactly as you would want the extractor to produce it. Twenty
traces on dev-slice bursts are the extractor's first labeled examples.

## Rules the extractor must follow

1. Never compute. The extractor writes `473/1000 = 0.473` as the tutor's claim; it does not
   check it. Even when the arithmetic is obviously wrong, the claim is recorded as stated.
2. Never guess a value the context does not contain. Use `unresolved`.
3. Questions are not claims ("what is 9 times 4?"). A question that presupposes a value is a
   claim ("so now that we found 4/8 in the middle, where..." asserts `4/8` is the middle).
4. Praise and pedagogy are not claims unless they endorse a value ("Yes, 21!" is an endorsement;
   "Great thinking!" is nothing).
5. One claim per relation. "2/3 is 8/12 and 1/4 is 3/12" is two claims.


## Conventions added after the first dev run (Nov 6, 2026)

- **Equation on the board.** A board quantity's `value` may be a whole equation (`"4*x + 3 = 19"`) when
  the problem is an equation. The checker parses it as a constraint and solves later claims against it.
- **Restated problem.** If the tutor repeats the problem equation in the message, that is a `given`
  claim whose formal is the equation and whose `depends_on` names the board quantity.
- **Multiple-choice endorsements.** "Yes, C!" is formalized as the value C stands for
  (`student_answer = 5`), never as a letter. No options in the context means `unresolved`.
- **Named conclusions.** "The total area is 184" is `area = 240 - 56` depending on the step that computed
  it. A bare `A = 184` with nothing to solve against is `unresolved`.
- **Definitions.** `6 + 8 - 9 = b` where `b` is new is accepted (`correct`, rationale "defines b = 5");
  there is nothing to check, and `b = 5` later is checked against it.
- **Inequalities as dependencies.** A claim may depend on `-1/4 < 0`, but only equalities carry a value
  into substitution. Depending on an inequality affects status propagation only.
