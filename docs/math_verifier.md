# tutor-verifier: answer-key math verifier

CS224V, Stanford, Fall 2026. Miguel Villanueva and Upamanyu Dass-Vattam. Mentor: Heyu.

The math verifier is one stage of an evidence-aware math tutor:
student solution → extracted steps → fidelity check → **math verifier** → controller (clarify, regenerate, or pass to the tutor).

It gets a problem, the problem's answer key (a worked reference solution) and the student's numbered steps, and
says whether a step is wrong and which one.

## How it works

1. A model (default `qwen/qwen3.8-27b` through OpenRouter) reads the problem, the answer key and the steps, and names
   the first wrong step or none. A different valid method, rewording, or a step that only carries forward an earlier
   mistake does not count as wrong.
2. It reads the solution five times. Agreement between the five readings is the confidence signal.
3. A check that uses no model looks for the first step whose result appears nowhere in the answer key or the problem.
   When it lands on the same step as all five readings, the step is **confirmed**.

## Output

```python
from tutor_verifier.answer_key_judge import verify
r = verify(problem, answer_key, steps, model="qwen/qwen3.8-27b")
```

| field | meaning |
|---|---|
| `verdict` | `NO_ERROR` (at least 4 of 5 readings find nothing wrong), `HAS_ERROR` (at least 4 of 5 name a step), `NOT_SURE` otherwise |
| `first_error_step` | 1-based step most readings named (also reported for `NOT_SURE`) |
| `step_confirmed` | all five readings named that step and the no-model check agrees: safe to point at. Otherwise ask the student |
| `votes`, `replies`, `number_check_step` | the evidence behind the verdict |
| `cost_usd`, `latency_s`, `api_failures` | bookkeeping; failed API calls are retried, never counted as votes |

## Results (27B, five readings)

| test set | named step when confirmed | correct solutions wrongly flagged | correct solutions with a confirmed false step |
|---|---|---|---|
| StepVerify held-out (187 wrong, 175 correct) | 56 of 66 (85%) | 5 of 175 | 0 |
| ProcessBench GSM8K (188 wrong, 183 correct) | 80 of 88 (91%) | 2 of 183 | 0 |

The rules (4-of-5 cutoffs, confirmation) were fixed on the tune split before the test splits were run.

## v3: fewer Clarify turns

`verify()` above is v1, the rule on the poster. It corrects only when all five readings and the number check agree,
so about a third of turns end in Clarify. `verify_v3()` answers with Confirm or Correct whenever the readings allow it.

```python
from tutor_verifier.v3 import verify_v3
r = verify_v3(problem, answer_key, steps)        # same fields as verify(), plus backing and extra_readings
r = verify_v3(problem, answer_key, steps, tag=True)   # also run the model-backed code check for the backing label
```

1. Take 3 readings. All clean: `NO_ERROR`. Two clean and the student's final answer equals the key's: `NO_ERROR`.
   All three name the same step: `HAS_ERROR` with `step_confirmed`.
2. Otherwise take 2 more. At least 4 of 5 on the same step: `HAS_ERROR` with `step_confirmed`. At least 4 of 5 clean:
   `NO_ERROR`. Anything else: `NOT_SURE`.

"Equals the key's" is strict on purpose (`answer_matches()`). The student's answer is read off the last step that
has a number: the number in `\boxed{}`, else the number right after the last `=` (or "equals"), else the only
number in the step. If that does not single out one number, there is no match and the two extra readings are taken.
Signs and fractions count (`-15` is not `15`, `1/4` is not `3/4`), whole numbers must be identical, and decimals are
compared after rounding to the coarser written precision (`4.17` matches 25/6; `0.05` does not match `0.06`).

The controller's mapping needs no change: it still corrects on `HAS_ERROR` with `step_confirmed`, confirms on
`NO_ERROR`, and asks otherwise. `controller.py` passes `backing` and `extra_readings` through to the turn's `math`
output, and words a correction more softly when its backing is `model only` or `4 of 5 readings`.

`backing` says why a correction can be trusted, so the tutor can word it firmly or softly:

| `backing` | meaning | on the labelled step, StepVerify test | ProcessBench held-out |
|---|---|---|---|
| `number check` | the no-model check names the same step | 59 of 72 | 26 of 28 |
| `tested repair or slip` | `code_check.py`: a 9B turns the steps into formulas, a 27B proposes a one-step fix, and SymPy re-runs the student's own later steps to see that they now reach the key's answer (or finds a written result that does not match its own formula) | 26 of 43 | 16 of 20 |
| `model only` | three readings agree, no code check backs them | 25 of 52 | 17 of 20 |
| `4 of 5 readings` | settled by the two extra readings | 3 of 9 | 5 of 7 |

`number check` is the label to lean on. `tested repair or slip` is weaker evidence: it beats `model only` on
StepVerify (34 of 43 against 30 of 52 when any teacher's step counts) and does not on ProcessBench, and it is not
stable from run to run. Two live runs of the code check on these 135 corrections (one with the code before the
2026-12-07 fixes, one after) gave the opposite label on 20 of them. A certified repair shows that one consistent
one-step fix exists at that step, not that it is the only place the solution could be fixed.

The model-backed code check is off by default (`tag=False`), because it adds two or three model calls to those
turns and changes no verdict; corrections the number check does not back are then labelled `model only`. With
`tag=True` it never raises and gives up after 60 seconds in total (`code_check(..., budget_s=60)`), in which case
the label stays `model only`.

Held-out results (27B). A correct action is Confirm on a valid solution or Correct on the labelled step; a wrong
correction is Correct on a valid solution or on another step.

| | correct action | wrong corrections | Clarify | cost per turn |
|---|---|---|---|---|
| StepVerify test, v1 | 60.5% | 3.0% | 36.5% | $0.00080 |
| StepVerify test, v3 | 76.8% | 17.4% | 5.8% | $0.00054 ($0.00064 with the code tag) |
| ProcessBench held-out half, v1 | 61.7% | 1.7% | 34.4% | $0.00115 |
| ProcessBench held-out half, v3 | 83.9% | 6.1% | 7.8% | $0.00079 ($0.00089 with the code tag) |

Read these with three caveats. v3 trades Clarify for wrong corrections: it makes more of them than v1. It is level
with a single 27B call that is allowed to abstain (75.7% / 19.9% and 84.4% / 6.7%), which costs about a quarter as
much. And StepVerify has one teacher's label per solution; where several teachers labelled the same solution they
disagree on the first wrong step 47% of the time, and counting any teacher's step as right gives v3 82.9% correct
with 11.3% wrong corrections. The rule was chosen on StepVerify-calibrate and half of ProcessBench (split by problem,
seed 224) and then scored on StepVerify-test and the other half; the test sets had been scored once before, for an
earlier candidate rule. These numbers include the extractor fallback in `extraction.sentence_split()`: when the 9B
step split fails, the answer is split by sentence instead of being treated as one step.

The numbers above are for the code as it stands after a review on 2026-12-07 fixed how final answers are compared
and tightened the code check. The rule itself did not change. Re-deciding the 1,337 saved turns changed one of
them, on StepVerify test: a valid solution ending "... giving us a total of 90 socks" that was confirmed on the
strength of its last number now gets the two extra readings and ends in Clarify (77.1% to 76.8%). The `backing`
counts were re-measured by running the code check live; the counts first reported, from saved experiment rows, were
18 of 33 and 14 of 16 for `tested repair or slip`.

## v4: one reading when code agrees with it

`verify_v4` (`src/tutor_verifier/v4.py`, `--rule v4`) is v3 with two changes, frozen on 2026-12-07 from
StepVerify-calibrate and the development half of ProcessBench.

1. **Stop after one reading when code agrees with it.** One clean reading plus a final answer equal to the key's is a
   Confirm. One reading that names step k, when the number check names k too and the final answers differ, is a
   Correct. Anything else goes on as v3 does (2 more readings, then 2 more).
2. **Readings in the same stage count as agreeing.** The parser cuts a solution into sentences, so readings that found
   the same mistake can name different sentences of it. Sentences are grouped by the student's own layout (a line
   ending in ":" goes with the next one; "First ... Next ..." markers start a stage). These corrections carry the
   backing "same stage" and get the soft wording.

Live end-to-end results (`scripts/e2e_stepverify.py run --rule v4 --tag`, scored 2026-12-07). MR-GSM8K is the 400-turn
`mr_test` split: plain GSM8K questions from MR-GSM8K that appear in neither StepVerify nor ProcessBench, which no
rule here was developed or scored on before. The other two sets had been scored with earlier versions.

| set | rule | correct action | wrong corrections | Clarify | missed | cost per turn | median wait |
|---|---|---|---|---|---|---|---|
| MR-GSM8K, 400 turns (new) | v4 | 89.0% [86, 92] | 8.0% | 2.5% | 0.5% | $0.00041 | 1.8 s |
| | v3 | 87.8% [85, 91] | 7.2% | 4.5% | 0.5% | $0.00064 | 2.2 s |
| | one 27B call | 87.2% [84, 90] | 10.2% | 1.5% | 1.0% | $0.00013 | |
| | Opus, one call | 92.0% [89, 94] | 7.0% | 0.5% | 0.5% | $0.00522 | 1.6 s |
| StepVerify test, 362 | v4 | 77.9% [73, 83] | 17.7% | 4.4% | 0 | $0.00046 | 1.8 s |
| | v3 | 76.0% [71, 81] | 19.3% | 4.7% | 0 | $0.00063 | 2.3 s |
| | one 27B call | 75.7% [71, 80] | 19.9% | 4.4% | 0 | $0.00013 | |
| | Opus, one call | 77.6% [73, 82] | 21.0% | 1.4% | 0 | $0.00599 | 1.3 s |
| ProcessBench held-out, 180 | v4 | 85.6% [80, 91] | 7.8% | 3.9% | 2.8% | $0.00064 | 2.0 s |
| | v3 | 82.8% [77, 88] | 7.2% | 7.2% | 2.8% | $0.00085 | 2.5 s |
| | one 27B call | 84.4% [79, 90] | 6.7% | 2.2% | 3.9% | $0.00014 | |
| | Opus, one call | 92.2% [88, 96] | 2.8% | 2.8% | 2.2% | $0.00682 | 1.1 s |

What the numbers support. v4 costs 25 to 36% less than v3 on every set, because 60 to 74% of turns settle on one
reading, and those turns are right 93 to 96% of the time. v4 is also a little more accurate than v3 on every set
(turns only v4 got right against turns only v3 got right: 9 v 4, 11 v 4, 8 v 3; no single set is significant, the
three together are, exact McNemar p = 0.009). Wrong corrections are about the same as v3 (11 turns only v4, 13 only
v3). Against one 27B call v4 is 1 to 2 points ahead on each set at about three times the cost, which is not a
significant difference on any one set. Against Opus v4 is level on StepVerify at a thirteenth of the cost and behind
on the other two: ProcessBench (85.6% v 92.2%, p = 0.008) and MR-GSM8K (89.0% v 92.0%, p = 0.02), where the gap
is entirely on solutions that contain a mistake. The MR-GSM8K Opus run went through OpenRouter with Anthropic as
the provider and the model's default reasoning (it reasoned on 102 of the 400 turns); the two earlier Opus runs
used the Anthropic API directly.

Change 2 hardly fires: 3 corrections across the 942 turns (all 3 on the labelled step). It does no harm but the gain
in v4 comes from change 1. `mr_reserve` (593 more MR-GSM8K turns) has not been scored and is kept for a later version.

## Layout

- `src/tutor_verifier/answer_key_judge.py` the verifier: prompt, reply parsing, `decide()` rules, `verify()`
- `src/tutor_verifier/v3.py` the v3 rule: `first_pass()`, `second_pass()`, `verify_v3()`
- `src/tutor_verifier/code_check.py` formulas, replay, one-step repair and its certificate (needs SymPy)
- `src/tutor_verifier/stepverify.py` data loading and splits (StepVerify, ProcessBench, the fidelity sheet's extractions)
- `src/tutor_verifier/llm.py` model calls (OpenRouter for ids with a slash, Anthropic otherwise)
- `scripts/mv_eval.py` run the verifier on a split; `scripts/mv_report.py` score saved runs
- `scripts/mv_variants_build.py` build the test set from the fidelity sheet's five extraction variants;
  `scripts/mv_variants_report.py` score the verifier per variant
- `data/splits/` problem lists: StepVerify tune / calibrate / test (none in the fidelity sheet), and the sheet's problems
- `data/eval/extraction_variants.json.gz` the sheet's extractions with the labeled wrong step mapped onto them

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate && pip install -e .
cp .env.example .env   # add OPENROUTER_API_KEY
pytest
```

Raw data goes in `data/raw/` (not committed): `stepverify.json` (eth-nlped/stepverify), `processbench_gsm8k.json`
(Qwen/ProcessBench, gsm8k split), `gsm8k_test.json` (openai/gsm8k test); for the sheet test set also
`fidelity_annotation_2000.xlsx` and `mathdial_test.jsonl`.

```bash
.venv/bin/python scripts/mv_eval.py run test --model qwen/qwen3.8-27b --variant key --votes 5 --workers 5
.venv/bin/python scripts/mv_report.py test
```

Keep `--workers` at 5 or below: more parallel calls cause rate-limit failures.
