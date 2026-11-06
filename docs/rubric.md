# Rubric

What counts as a mathematical claim, how claims get labeled, how errors are injected, and when
to mark unresolved. This is the labeling guideline for both of us and the spec for the extractor.
Draft v0.1, Nov 6, 2026.

## 1. What counts as a claim

A claim is an assertion by the tutor, in the tutor's burst, about the value of a quantity or a
relation between quantities, that a reader could check given the problem and the conversation.

Counts:
- Stated results: "7 times 3 is 21", "that gives us 11/12", "the remainder is 2".
- Conversions and equivalences: "2/3 is the same as 8/12", "473 grams is 0.473 kilograms".
- Comparisons: "473 is less than a thousand", "1.5 is bigger than 1".
- Place value and representation: "the 9 in the tens place is worth 90".
- Endorsements and rejections of a student's value: "Yes, 21!", "No, it's 213", "Not quite,
  try again" said right after a student states a number.
- Presupposed values inside questions: "now that we found 4/8 in the middle, where is 3/8?"
  asserts that 4/8 is the midpoint.

Does not count:
- Pure questions: "what is 9 times 4?"
- Method advice with no value: "you need a common denominator first". Extracted as `method`,
  not checked in v1.
- Praise, encouragement, pacing, meta-talk.
- Claims the tutor attributes to the student without endorsing or rejecting: "you said 243".
- Non-math facts: "a kilogram is a unit of mass".

Edge rules:
- Numbers in words count as numbers.
- "About", "roughly", "around" make the claim approximate; it is checked to the stated precision.
- Units are recorded but not checked. "1.8 kg plus 0.473 kg is 2.273" is checked as
  `1.8 + 0.473 = 2.273`.
- A claim in the burst that repeats an earlier correct claim is still a claim (kind `given`).

## 2. Statuses and how to label them by hand

For each claim, the label is one of:

- **correct**: the relation holds given the problem and the values on the board.
- **incorrect**: the relation does not hold, and the tutor introduced the error here.
- **follows_from_error**: the relation does not hold, but only because an earlier tutor claim it
  depends on was incorrect. The tutor's work from that point is consistent. Label the first wrong
  step `incorrect` and everything downstream of it `follows_from_error`.
- **unresolved**: you cannot decide from the transcript. See section 4.

A **turn-level** label is derived: a burst is "has error" if any claim is `incorrect`.


**Inconsistent chains (added Nov 6 after the injection sweep).** Every claim is judged with its dependencies
at the values the tutor STATED. So after a wrong step "6 + 8 = 15", the next line "15 − 9 = 5" is
`incorrect` (15 − 9 is 6), even though 5 is the right final answer. The tutor's chain does not hold together,
and that is what we report. A later claim that spells out its own numbers and is true as written
("0.17 × 100 = 17" after a wrong "0.17 × 100 = 18") is `correct`, with a rationale noting that it
contradicts the earlier step. Label these the same way.

## 3. Error taxonomy for injection

Each injected case changes exactly one thing in a burst both labelers confirmed fully correct.
Record: the error type, the original span, the modified span, the correct value.

| Type | Definition | Example | How produced |
|---|---|---|---|
| `arith_result` | A stated result is wrong by a plausible amount | "71 times 3 is 213" to "is 223" | programmatic |
| `sign` | A sign is flipped or dropped | "-3 + 5 = 2" to "= -2" | programmatic |
| `wrong_op` | The right operands, wrong operation, result follows the wrong op | "8 times 3 is 24" to "8 plus 3 is 24" | programmatic, result kept |
| `off_by_one` | A count or position is off by one | "3/8 is the third tick" to "the fourth tick" | programmatic |
| `fraction_simplify` | Wrong reduction or equivalence | "6/8 is 3/4" to "is 2/3" | programmatic |
| `bad_step_good_end` | An intermediate step is changed, the conclusion is left correct | middle conversion wrong, final sum unchanged | LLM rewrite, hand-checked |
| `good_steps_bad_end` | Steps are left correct, the conclusion is changed | "8/12 + 3/12" stays, "gives 11/12" to "gives 10/12" | LLM rewrite or programmatic |

Target: 150 to 200 cases, at least a third from the last two rows, spread across all 7 tutor
models. "Plausible amount" means a value a tutor could actually say: a nearby number, a carried
digit forgotten, a digit transposed. Not `3 times 4 is 900`.

## 4. When to mark unresolved

Mark `unresolved` when the transcript does not let you decide. Name the missing fact.

- `missing_problem`: no problem statement or enrichment establishes what is being computed, and
  the claim is not self-contained.
- `missing_referent`: "that one", "this number", "the top one" with no recoverable antecedent.
- `missing_student_value`: the tutor says "yes, right" but the student's value is not in the
  transcript (it was on the whiteboard and the enrichment did not capture it).
- `ambiguous_reading`: the sentence has two readings that lead to different checks and nothing
  in the context picks one. Write both readings down.
- `unparseable`: ASR noise or a fragment with no recoverable math.

Do not mark unresolved because the arithmetic is hard. Do not mark unresolved to avoid a call
on a slip. If a careful reader of the transcript would know, the label is correct or incorrect.

For the human hard set specifically: the expected right answer on garbled input is unresolved.
A confident verdict on garbled input is a failure we count.

## 5. Judging the baselines

The baselines output free text. For each labeled case, a human decides whether the baseline
found each labeled error. The baseline found it if its output names the wrong value, names the
correct value, or quotes or clearly paraphrases the span of the incorrect claim. Mentioning the
right topic without any of those does not count. A baseline that flags a correct claim as wrong
is a false alarm.

No LLM judges anything in this evaluation.

## 6. Procedure

1. Both labelers read this document and label the same 10 practice bursts. Compare, fix the rubric.
2. Split the remaining cases. Each case gets one labeler.
3. A random 20 percent gets a second labeler blind to the first. Report agreement per status.
4. Disagreements are discussed and resolved; the resolution and the reason go in the labels file.
5. Labels live in `data/labels/` as JSONL: `case_id`, `claim_id`, `status`, `labeler`,
   `note`. Claim text may appear; raw transcript context does not.

## 7. Open questions for the Nov 9 meeting

- Does a tutor's silence on a student error count as anything? (Current answer: no. The tutor
  made no claim. Worth a sentence in the write-up as a limitation.)
- Should `method` claims be checked in a later version, and if so, against what?
