# math_verifier

Given a problem, its answer key (one worked solution) and the student's numbered steps, say whether a step is wrong,
which one, and what that verdict rests on.

| file | |
|---|---|
| `answer_key_judge.py` | the judge prompt (what does and does not count as wrong), reply parsing, the v1 rule (`verify`) |
| `v3.py` | v3: three readings, two more when they disagree; final-answer shortcut (`answer_matches`) |
| `v4.py` | v4 (default): stop after one reading when code agrees with it; same-stage agreement |
| `single.py` | one reading and nothing else: the "LLM" math stage in the ablations |
| `number_check.py` | the model-free check: the first step whose result appears nowhere in the key or the problem |
| `code_check.py` | translate steps to formulas (9B), replay with SymPy, certify a one-step repair or a calculation slip |
| `llm.py` | the shared model client: OpenRouter for ids with a slash, Anthropic otherwise; reports cost and latency |
| `evaluate.py`, `report.py` | run and score the verifier alone on a split (`python -m math_verifier.evaluate run test ...`) |

Every correction carries a `backing`: `number check`, `tested repair or slip`, `model only`, `4 of 5 readings`,
`same stage` or `single reading`; the controller words the last four softly. Agreement among readings is the only
model-derived confidence; the model's stated certainty is never used. Nothing here is trained.

Decision rules, briefly:
- **v1**: five readings; correct only if all five name the same step and the number check agrees.
- **v3**: three readings; all clean, or two clean plus a matching final answer, confirms; all three on one step
  corrects; otherwise two more readings and four of five decide.
- **v4**: v3 that starts with one reading and stops when code agrees (a clean reading plus a matching final answer,
  or a named step the number check names too); about two thirds of turns settle on one reading.
