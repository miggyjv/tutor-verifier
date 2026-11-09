# Dataset: problems from public banks, solutions we generate and label

Decided Nov 8, 2026. Replaces TutorMoments as the main evaluation data (see section 5 for why).
Keep it simple: a problem bank, written solutions with a correctness label, one baseline verifier.

## 1. Problems (`data/problems/problems.jsonl`, committed)

200 text-only problems, sampled once with seed 224 by `scripts/build_problems.py`.

| subject | source | filter | n |
|---|---|---|---|
| prealgebra | MATH (Hendrycks et al. 2021), `EleutherAI/hendrycks_math`, test split | levels 3–5, no `[asy]` figure, exactly one `\boxed{}` answer | 50 |
| algebra | same | same | 50 |
| differential calculus | U-MATH (Chernyshev et al. 2024), `toloka/u-math` | `has_image == False` | 50 |
| integral calculus | same | same | 50 |

Both banks are MIT-licensed. MATH rows carry a worked LaTeX solution and the boxed answer; U-MATH rows
carry only a golden answer (free text such as `Volume = $\pi\cdot\frac{72}{5}$`). No transcripts, no
minors: the files are committed.

Fields: `id`, `source`, `source_id`, `subject`, `level` (MATH only), `problem` (LaTeX),
`answer` (reference final answer), `reference_solution` (MATH only), `license`.

Linear algebra (matrices) is out: no bank with worked text-only items was at hand and nothing in the
project needs it. Proofs are out: SymPy checks values and identities, not logical validity.

## 2. Solutions (`data/solutions/solutions.jsonl`, committed)

`scripts/gen_solutions.py` asks Claude Sonnet 5.5 to write each problem's solution the way a careful
student hands it in: numbered steps, one per line, LaTeX inline, every intermediate value written out,
last line `Final answer: $\boxed{...}$`. One record per solution:

`solution_id`, `problem_id`, `kind` (`generated`), `model`, `text`, `final_answer`, `reference_answer`,
`answer_match` (True/False), `answer_match_source` (`auto` or `judge`).

**Correctness label of a generated solution = final answer matches the bank's answer.**
`answers_match()` in `problems.py` normalizes LaTeX and compares strings or numbers; when it cannot decide
(`\dfrac{72\pi}{5}` vs `Volume = $\pi\cdot\frac{72}{5}$`) a cheap judge model (Haiku 5.5) is asked whether
the two final answers denote the same object. The judge sees only the two answers, never the problem, so it
cannot re-solve and disagree with the reference. A solution with a matching final answer may still contain a
wrong intermediate step; the verifier run (section 4) finds those and they are hand-checked.

**Wrong solutions** are made from correct ones by changing exactly one step, with `inject.py` (the same
injector used on TutorMoments). Each wrong solution records the step, the error type, the correct value and
the injected value, so the label says *where* the error is, not just that there is one. A small
hand-written set of realistic misconceptions (sign flip when moving a term, not flipping an inequality when
dividing by a negative, distributing an exponent over a sum, forgetting the chain rule, dropping the
constant of integration) is added on top. Never ask an LLM to "make a mistake at step 3": it errs elsewhere,
errs twice, or fixes it later.

## 3. The verifier on a solution

Same three stages as before (`docs/PLAN.md` section 3) with the input changed:

- **Extractor** (`extract_solution` in `extract.py`): input is the problem statement plus one written
  solution. The board holds the problem text and its givens (source `problem_text`); every step becomes a
  claim with an exact LaTeX span and a SymPy-parseable formal (`\frac{a}{b}` → `(a)/(b)`, derivatives as
  `Derivative(f, x)`, definite integrals as `Integral(f, (x, a, b))`, limits as `Limit(f, x, 0)`).
- **Checker** (`check.py`, no LLM): unchanged statuses. New rules for written solutions, each documented
  in `docs/checker-limits.md` ("Student-solution mode"): algebraic identities with free variables, equation
  chains solved from the set-up equation, substitution definitions (`u = sqrt(x)`), Taylor-series steps
  compared up to the stated order, and a numeric spot check when SymPy cannot simplify symbolically.
- **Rationale**: unchanged.

`scripts/verify_solutions.py` runs it over `solutions.jsonl` and writes `outputs/solutions/<id>.json`.

## 4. Evaluation (what the write-up reports)

- **Detection**: on wrong solutions, how often the verifier flags the planted step (`incorrect` on the
  modified span); on correct solutions, how often it flags anything (false positives). Both by subject.
- **Abstention**: how often and on what the verifier says `unresolved`, hand-sorted into "legitimately
  outside SymPy" vs "extractor miss".
- **Accountability** (the thesis): grounded (every verdict quotes a span: enforced mechanically),
  consistent (paraphrase the solution text, verdict unchanged), faithful (revert the planted step, flag
  flips; perturb an uncited number, flag stays).
- **Baseline**: a plain prompt ("find the first wrong step") on the same solutions, same metrics.

Size: 200 problems × (1 correct + 2–3 wrong) ≈ 600–800 labeled solutions.

## 5. Why we left TutorMoments as the main data

TutorMoments was built to study tutor *moves*, not tutor *correctness*. For many moments the problem being
solved is off-screen (whiteboard image), the student's work is spoken and partial, and nobody has labeled
correctness. Our 20-message dev run found zero natural tutor errors and six abstentions, all about missing
context rather than math. We were measuring context recovery, not verification. With a known problem and a
complete written solution, every abstention is about math, every label is by construction, and the data
involves no minors. The TutorMoments results (20 dev messages, 44 planted errors, 93% flagged on the planted
span, 0 false positives) stay as an appendix: the same verifier runs on messy real transcripts.

## 6. Pilot (Nov 8–9, 2026)

One generated solution per subject (4 problems), extracted and checked after the checker upgrade:

| solution | claims | correct | unresolved | note |
|---|---|---|---|---|
| prealgebra (perimeter → area) | 14 | 14 | 0 | set-up equation accepted as stated; x solved from it |
| algebra (two linear equations) | 19 | 19 | 0 | f, g solved from the cited equations |
| differential calc (limit via Taylor series) | 13 | 12 | 1 | the series *ratio* step: SymPy raises, surfaced as unresolved |
| integral calc (volume of revolution, two substitutions) | 28 | 28 | 0 | integrals under substitution evaluated and compared |

All four final answers matched the bank (two by string/number, two by the judge). Zero false positives
after hand-checking every verdict. Earlier pilot passes found and fixed seven checker gaps, each with a
regression test (67 tests).

## 7. Full generation (Nov 9, 2026)

One solution per problem, 200 in all, no generation failures. Final-answer match against the bank:

| subject | match | no match |
|---|---|---|
| prealgebra | 50 | 0 |
| algebra | 49 | 1 |
| differential calculus | 34 | 16 |
| integral calculus | 36 | 14 |
| **total** | **169** | **31** |

109 decided by string/number normalization, 91 by the judge. Of the 31 unmatched: 4 solutions ended with
no `\boxed{}` line; most of the rest are indefinite integrals and multi-part answers (domain + asymptotes +
intervals) where the judge said NO and may be wrong, since antiderivatives can differ by a constant or a
trig identity. These 31 are **not** treated as correct and not treated as wrong either: they are the
hand-check queue. Only the 169 matched solutions feed the "correct" pool and the error injector.
