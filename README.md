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

## Layout

- `src/tutor_verifier/answer_key_judge.py` the verifier: prompt, reply parsing, `decide()` rules, `verify()`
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
