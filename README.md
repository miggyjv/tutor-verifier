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
```

1. Take 3 readings. All clean: `NO_ERROR`. Two clean and the student's final number equals the key's: `NO_ERROR`.
   All three name the same step: `HAS_ERROR` with `step_confirmed`.
2. Otherwise take 2 more. At least 4 of 5 on the same step: `HAS_ERROR` with `step_confirmed`. At least 4 of 5 clean:
   `NO_ERROR`. Anything else: `NOT_SURE`.

The controller needs no change: it still corrects on `HAS_ERROR` with `step_confirmed`, confirms on `NO_ERROR`, and
asks otherwise.

`backing` says why a correction can be trusted, so the tutor can word it firmly or softly:

| `backing` | meaning | on the labelled step, StepVerify test | ProcessBench held-out |
|---|---|---|---|
| `number check` | the no-model check names the same step | 59 of 72 | 26 of 28 |
| `tested repair or slip` | `code_check.py`: a 9B turns the steps into formulas, a 27B proposes a one-step fix, and SymPy re-runs the student's own later steps to see that they now reach the key's answer (or finds a written result that does not match its own formula) | 18 of 33 | 14 of 16 |
| `model only` | three readings agree, no code check backs them | 33 of 62 | 19 of 24 |
| `4 of 5 readings` | settled by the two extra readings | 3 of 9 | 5 of 7 |

`verify_v3(..., tag=False)` skips the model-backed code check; corrections the number check does not back are then
labelled `model only`.

Held-out results (27B). A correct action is Confirm on a valid solution or Correct on the labelled step; a wrong
correction is Correct on a valid solution or on another step.

| | correct action | wrong corrections | Clarify | cost per turn |
|---|---|---|---|---|
| StepVerify test, v1 | 60.5% | 3.0% | 36.5% | $0.00080 |
| StepVerify test, v3 | 77.1% | 17.4% | 5.5% | $0.00053 ($0.00062 with the code tag) |
| ProcessBench held-out half, v1 | 61.7% | 1.7% | 34.4% | $0.00115 |
| ProcessBench held-out half, v3 | 83.9% | 6.1% | 7.8% | $0.00079 ($0.00088 with the code tag) |

Read these with three caveats. v3 trades Clarify for wrong corrections: it makes more of them than v1. It is level
with a single 27B call that is allowed to abstain (75.7% / 19.9% and 84.4% / 6.7%), which costs about a quarter as
much. And StepVerify has one teacher's label per solution; where several teachers labelled the same solution they
disagree on the first wrong step 47% of the time, and counting any teacher's step as right gives v3 83.1% correct
with 11.3% wrong corrections. The rule was chosen on StepVerify-calibrate and half of ProcessBench (split by problem,
seed 224) and then scored on StepVerify-test and the other half; the test sets had been scored once before, for an
earlier candidate rule. These numbers include an extractor fallback that is not in this repo: when the 9B step
split fails, the answer is split by sentence instead of being treated as one step.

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
