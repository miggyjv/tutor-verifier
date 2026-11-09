# Checker: supported operations and limitations

What `check.py` can and cannot decide. Updated as the dev run surfaces cases. v0.1, Nov 6, 2026.

## Supported

| Claim shape | Example formal | How it is decided |
|---|---|---|
| Integer and decimal arithmetic | `71*3 = 213`, `1.8 + 0.473 = 2.273` | exact rational arithmetic (decimals are parsed as rationals, never floats) |
| Fractions and equivalence | `6/8 = 3/4`, `2/3 = 8/12` | exact rational comparison |
| Comparisons | `473 < 1000`, `1.5 > 1` | evaluated after substitution |
| Remainders and divisibility | `17 mod 5 = 2`, `2143 mod 4 = 3` | `mod` becomes SymPy `Mod` |
| Powers and roots | `2**3 = 8`, `sqrt(16) = 4` | SymPy simplification |
| Approximations | `1/3 = 0.33` with `approximate: true` | within half a unit of the last stated decimal place |
| Chains | claim depends on earlier claims or board quantities | dependencies substituted by their STATED values first |
| Simple algebra | `2*x + 3 = 13` (given) then `x = 5` | the given is accepted as a constraint; later claims are solved against it |
| Endorsements | `student_answer = 7*3` depending on a board quantity | substitution then equality |

## Statuses

- `correct`: relation holds and every dependency is correct.
- `incorrect`: relation fails with dependencies at their stated values. The tutor introduced the error here.
- `follows_from_error`: relation holds with dependencies at their stated values, but a dependency is wrong.
- `unresolved`: cannot be evaluated. Reasons: unparseable expression, a dependency with no value,
  free variables with no constraint to solve against, or the extractor already marked it unresolved.

## Not supported in v1 (and what happens instead)

- **Method claims** ("find a common denominator"): extracted, tagged `method`, status left empty. Not counted anywhere.
- **Units**: recorded on board quantities, never checked. `1.8 kg + 473 g = 2.273` is checked as `1.8 + 473 = 2.273` only if the extractor wrote it that way; the extractor is instructed to convert, and a failure to convert is an extraction error, not a checker error.
- **Word-problem setup**: whether the tutor chose the right operation for the problem. Would require formalizing the problem text itself. Out of scope; see plan section 12.
- **Geometry and measurement with figures**: a claim about a drawn shape is checkable only if the enrichment states the dimensions.
- **Multiple solutions**: a given system that solves to more than one value leaves later claims unresolved rather than picking one.
- **Place-value phrasing**: "the 9 in the tens place is worth 90" must be formalized by the extractor as `9*10 = 90`. The checker has no notion of place.
- **Ordinal and counting claims** ("3/8 is the third tick mark"): formalized as an integer equality by the extractor if at all. Weak spot; the injector's `off_by_one` type targets exactly this.
- **Approximation without a marker**: "1/3 is 0.33" with no "about" is incorrect. The rubric says that is the right call; if labelers disagree, change the rubric, not the checker.

## Known failure modes to watch for in the dev run

1. Extractor writes a decimal where the tutor said a fraction, or vice versa, changing what is checked.
2. Extractor "helpfully" computes the right-hand side instead of transcribing it (rule 1 violation). Detect by comparing the formal rhs to the span's number.
3. Dependency substitution misses because the extractor wrote the sub-expression differently from the earlier claim (`473/1000` vs `0.473`). Mitigation: the extractor should reference the earlier claim id and reuse its exact lhs.
4. `follows_from_error` masking: if the extractor fails to list a dependency, a propagated error looks like a new one.

## Dev run 1 (Nov 6, 2026): 20 first bursts, `plain` mode, Sonnet 5.5 extractor

Run on 20 dev cases drawn from 840 `plain` dev replays. Extractor output was hand-checked claim by claim.

**Extraction.** 69 claims over 20 bursts: 29 steps, 12 givens, 7 conclusions, 6 endorsements, 15 method.
Three bursts had no math and the extractor correctly returned no claims. Every span was an exact
substring of the burst. No rule-1 violations (no "helpfully" corrected right-hand sides). Numbers in
words ("six chocolate and eight raspberry", "one hundred eighty") were transcribed correctly.

**Checker before fixes:** 33 correct, 20 unresolved, 1 incorrect. The single incorrect was a false positive.

Failure modes found and fixed the same day:

1. **Inequality substituted as a value (false positive).** Claim `-1/4 < 0` depended on an earlier
   `-1/4 < 0`; the checker substituted `-1/4 -> 0` as if the dependency were an equality and reported
   `0 < 0` false. Fix: only equalities carry a value into substitution. Regression test added.
2. **Problem equation stored on the board.** The extractor put `4*x + 3 = 19` as a board quantity's
   value. The checker could not parse `=` inside a value, dropped the quantity, and every claim that
   solved the equation came back "depends on q1 which has no value" (9 claims across 3 bursts).
   Fix: a quantity value containing a relation is a constraint; later claims are solved against it.
3. **Definitions.** "Six plus eight minus nine equals the box" (`6 + 8 - 9 = b`) has nothing to check;
   it defines `b`. It and the following "the box, which is five" were unresolved. Fix: a lone new
   symbol equated to a closed expression is accepted as a definition (`correct`, rationale says so);
   `b = 5` is then checked against it. A bare `A = 184` stays unresolved: there is nothing to solve against,
   and the rationale now names any board constraint that mentions `A` but was not listed as a dependency.

After the fixes, rechecking the same 20 extractions gives 44 correct, 10 unresolved, 0 incorrect.
All 11 changed verdicts were verified by hand.

Remaining unresolved after fixes, all judged legitimate abstentions:

- Multiple-choice endorsement formalized as a letter (`student_choice = C`). Prompt rule 12 added.
- Named conclusion as a bare `A = 184`. Prompt rule 13 added.
- Set statements ("Even endings: 0, 2, 4, 6, 8"). Not a single relation; out of scope.
- Number-line position of a shape not stated in the enrichment (2 claims).
- Earlier multiplication problem outside the 30-line context window (2 claims in one burst).
  Note the same scenario under a different tutor model cited `367 * 7 = 2569` explicitly and was checked.
- Observation about digits ("There's a zero in 20 and a zero in 30"). Should have been kind `method`.

Observed but not a bug: trivial claims like `5 = 5` and `1/4 = 1/4` are extracted when the tutor restates
a value. They are harmless (always correct) and inflate claim counts slightly; coverage metrics should
report them separately if they become common.

## Dev run 2 (Nov 6, 2026): same 20 cases, prompt rules 10-13, fixed checker

Fresh extraction: 73 claims (31 steps, 12 givens, 7 conclusions, 6 endorsements, 17 method). 20/20 cases
extracted; one case had returned `"hypotheses": null`, which the schema now accepts. Three further checker
rules came out of the hand-check:

4. **Renamed board quantity.** Extractor wrote `eaten = 9` depending on `q3 eaten_cupcakes = 9`. Rule: one
   unknown symbol plus one unused symbol-valued dependency whose name shares a word with it is read as that
   quantity, and the rationale says so. Without a shared word it stays unresolved; a first version without
   that condition read `moves = 5` as `practice_expression = 7.26*10**5` and produced a false positive.
5. **Exact-name binding.** A free symbol whose name equals a board quantity's name takes its value even if
   `depends_on` omitted it. Recorded in the rationale.
6. **Definitions after substitution.** `area_to_cover = 240 - 56` depending on `240 - 56 = 184` had its
   right side substituted to `184` before the definition rule looked at it. The rule now judges the
   expression as written. Definitions are accepted only for `step` and `conclusion`; an `endorsement` of an
   unknown student value stays unresolved, because the whole point of an endorsement is the student's value.

**Final verdicts on the 20 cases: 50 correct, 6 unresolved, 0 incorrect.** No false positives after hand-check.
The six abstentions: multiplication problem outside the context window; a digit observation that is not a
relation; a chained equality `6 + 8 - 9 = b` written into one side (unparseable, prompt rule 5 already
forbids it); the student's multiple-choice value absent from the board; two number-line positions that
exist only in the whiteboard image.

No tutor error was present in these 20 bursts, so `incorrect` and `follows_from_error` are exercised only
by unit tests so far. The injector and the 700-replay sweep are how we get real ones.

## Injection sweep 1 (Nov 6, 2026): planted errors in the 20 dev messages

`scripts/inject_dev.py` takes the saved extractions, plants one error per applicable error type into the
tutor's text (programmatically, see `inject.py`), re-runs extraction and checking on the modified text, and
asks: did an `incorrect` verdict land on the planted span? 45 injections ran in the first pass
(12 arith_result, 12 wrong_op, 9 off_by_one, 6 bad_step_good_end, 5 good_steps_bad_end, 1 sign; no
fraction_simplify, since none of the 20 messages simplifies a fraction).

**First pass: 42/45 planted errors flagged on the planted span.** The three that were not:

- `wrong_op` turned "we moved the decimal 5 times" into "5 plus". "Times" meant occurrences, not
  multiplication. Injector bug: it now swaps an operator word only when the claim's formal uses that
  operator.
- `arith_result` changed the divisor in "Divide both sides by 4 → x = 4" instead of the result, leaving a
  true result and a wrong method hint, which v1 does not check. Injector bug: it now swaps the LAST occurrence
  of the value in the span, where results live.
- `wrong_op` turned "one divided by four" into "one minus four". The extractor marked it `ambiguous_reading`,
  suspecting a transcription error, rather than recording the false statement. Prompt rule 1 now says to
  record a definite statement even when it is false. Counted as a miss.

Three injections crashed: a list of digits parsed to a Python tuple (checker now rejects anything that is not
a single expression), and twice the model wrote a hypothesis's `lhs/rel/rhs` flat instead of under `formal`
(schema now accepts both).

**Verdicts off the planted span.** The first pass flagged other claims in 6 of 42 hits. Hand-check split them:

- *Checker bug, fixed.* In two cases the planted error was in the endorsement ("y = 47 is correct") and the
  checker bound `y` to that stated 47 by name before trying to solve the equation the later steps actually
  depended on, so correct steps were flagged. Order is now: solve from dependency equations, then bind by
  exact name, then alias by shared word.
- *Semantics gap, fixed.* After planting "0.17 × 100 = 18", the tutor's later "we write 17%" (formal
  `0.17*100 = 17`) was flagged because the stated 18 was substituted in. A claim that spells out all its own
  numbers is now also evaluated literally: literally true and consistent → `correct`; literally false but
  consistent with a wrong input → `follows_from_error`; literally true but inconsistent with a wrong input →
  `correct` with rationale "true as written; contradicts c1"; false both ways → `incorrect`.
- *Correct by the rubric, kept.* `bad_step_good_end` plants "6 + 8 = 15" and leaves "That left you with five".
  With the stated 15, "15 − 9 = 5" is false, so it is `incorrect` with the rationale "(using the values stated
  in c3)". That is the inconsistency a reader wants pointed out, and labelers should mark it the same way.
  Rubric section 2 now says so explicitly.

Where a planted error lands in a `given` that restates the problem ("14y + 19 = 499" after the board says
"14y − 19 = 499"), the verdict lands on the given, because it is solved against the board's equation. If the
board had no equation, it would land on the first step that no longer follows. Either way the turn is flagged.

**Second pass** (fixed injector and prompt, fresh extraction, 47 injections, 2 lost to malformed JSON from the
model, which the extractor now tolerates and retries). Three more findings, all fixed with tests:

- *False positive.* The tutor's next problem, "Let's try 5x + 2 = 17", was flagged because `x` was bound by
  name to the previous problem's `x = 4`. A `given` introduces its own variables; name-binding and aliasing
  never apply to givens.
- *Over-abstention.* "13 ends in 2" (`13 mod 10 = 2`) depended on a board quantity holding a list, which does
  not parse, and was skipped. A claim with no symbols now ignores unusable dependencies and is evaluated.
- *Invalid injection.* `arith_result` changed "left of zero" to "left of ten" on `-1/4 < 0`, which is still
  true. The injector now targets equalities only.

**Final tally, the second pass rechecked with the fixed checker (no new LLM calls):**

| error type | valid injections | flagged on planted span | abstained | missed |
|---|---|---|---|---|
| arith_result | 12 | 12 | 0 | 0 |
| wrong_op | 10 | 10 | 0 | 0 |
| off_by_one | 10 | 8 | 2 | 0 |
| bad_step_good_end | 6 | 6 | 0 | 0 |
| good_steps_bad_end | 5 | 4 | 1 | 0 |
| sign | 1 | 1 | 0 | 0 |
| fraction_simplify | 0 | | | |
| **total** | **44** | **41 (93%)** | **3** | **0** |

The three abstentions are the extractor writing `new_symbol = number` for a bare count or percent
("we need to move it 6 times" → `number_of_moves = 6`; "we write 71%" → `percent_form = 71`) and the star
position that exists only in the image. By design a bare `symbol = number` with nothing to solve against is
unresolved. The first two are extraction quality; the same message in the dev run was formalized as
`0.17*100 = 17`, so this is run-to-run variance in the extractor, which the consistency metric will measure.

Seven hits also flagged a later claim. All seven are chain inconsistencies as the rubric defines them (the
next step no longer holds with the planted value substituted) and carry the rationale
"(using the values stated in cN)". None is a false positive: no claim that is true both as written and
with its stated inputs was flagged.

Not yet run: the two faithfulness counterfactuals (revert the planted error, and perturb an uncited number) on
these 44 records. The helpers exist in `counterfactual.py`; `inject_dev.py` needs a second phase.

## Student-solution mode (Nov 8–9, 2026)

Written solutions (docs/dataset.md) are mostly symbolic: steps with a free variable, equation chains,
substitutions, derivatives and integrals. The checker built for numeric tutor claims marked almost all of
them unresolved ("unknown value for x"). Rules added, in the order the checker tries them:

1. **Identity.** A claim with free symbols whose two sides simplify to the same thing is `correct`
   ("holds for every value of ['x']"). Unevaluated `Derivative`, `Integral`, `Limit` forms are evaluated
   first, so `Derivative(x**2, x) = 2*x` and `Integral(2*x, (x, 0, 3)) = 9` are identities.
2. **Constant gap.** If the two sides differ by a nonzero constant (`(3x+10)+(x+12) = 4x+20`), the claim is
   `incorrect` for every value of x: "differ by 2".
3. **Taylor series.** A side containing `O(x**n)` is compared up to that order: the series of the
   difference must have no terms below `x**n`. `sin(x) = x - x**3/6 + x**5/100 + O(x**7)` is `incorrect`,
   "differ by x**5/600 below the stated order".
4. **Numeric spot check.** When SymPy cannot simplify symbolically (typically `sqrt((a-b)**2)` vs `a-b`,
   which needs a sign assumption), the difference is evaluated at six fixed pseudo-random points with every
   symbol in (0.3, 2.5). All zero → `correct` with the note "holds at 6 sampled values; not proven
   symbolically". This is a documented weakening: it assumes the student's domain is the positive reals near
   1. A claim false only outside that range would pass.
5. **Solving.** Unknowns are solved from the equations the claim cites, for every symbol those equations
   mention (`4f = 8` after two equations in f and g). A parametric solution (x in terms of y) is used too,
   which turns a rearrangement of the problem's equation into an identity.
6. **Definitions with free symbols.** `u = sqrt(x)`, `t = a - u`, `V = pi*Integral(y**2, (x, 0, 6))`:
   a lone new symbol on one side and a non-trivial expression on the other, the symbol constrained nowhere
   else, is a definition ("defines u = sqrt(x); nothing to check") and later claims substitute it. A bare
   `symbol = number` is still an assertion, not a definition.
7. **Set-up equation.** A step with free symbols that is not an identity, cites only the problem, and
   introduces a symbol nothing else constrains (`2((3x+10)+(x+12)) = 76`) is accepted as stated, with the
   rationale saying so: "set-up equation accepted as stated (not checked against the problem text)".
   Whether the equation models the problem correctly is not a SymPy question. A wrong set-up is not caught
   by the checker; it is caught, if at all, by the final answer not matching the bank.
8. **Problem equations without citation.** Equations the problem itself states (board quantities with
   source `problem_text`) may be used to solve unknowns even when the step does not cite them. Whiteboard
   descriptions (`enrichment`) and earlier claims still must be cited; a named problem quantity
   (`length = 3*x + 10`) constrains only its own name, not x.
9. **Definitions read by name.** An uncited free symbol that an earlier definition names (`V`, `y`) takes
   that definition, iterated so a definition that mentions another defined symbol resolves too. Recorded:
   "V taken from c5 by name".

Mechanics fixed along the way: dependency substitutions and name bindings run to a fixpoint (a value may
contain another dependency's symbol); structural rewrites are applied only for patterns that are a
sum/product or contain a symbol, because substituting the numeric pattern `sqrt(0)` made SymPy rewrite
every square root in the claim (one false positive in the pilot, now a regression test); a dependency on a
`method` claim is not a missing value; any SymPy exception inside one claim becomes `unresolved`
("checker error: ...") instead of sinking the case; the extractor's JSON parser repairs LaTeX backslashes
the model forgot to double (`\frac` → `\\frac`; `\b`/`\f` before a letter are LaTeX, `\n`/`\t`/`\r` stay
ambiguous and are left alone).

Known limits in this mode:
- The ratio of two truncated series (`(x**3*(1/2 - x**2/24 + O(x**4)))/(x**3*(1/6 - ...)) = ...`) makes
  SymPy's series machinery raise; surfaced as unresolved.
- Approximation steps that drop `+ \cdots` without an `O()` term are not identities and stay unresolved
  unless the extractor marks them `approximate`.
- Domain assumptions (rule 4) are not tracked.
- Set-up equations (rule 7) are accepted, not checked.
