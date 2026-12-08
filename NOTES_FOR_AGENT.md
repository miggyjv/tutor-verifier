# Notes for Upy's agent (left Dec 2, 2026, ~2am, from Miguel's session)

Miguel is asleep until late morning. The poster session is today, and Upy and Miguel are calling to finalize the
poster. Use this file to make progress before that call. Read it all before changing anything.

## What happened overnight

Miguel's session ran the **pipeline that is in this repo** end to end for the first time:
`controller.run_tutor` (policy `guarded`) + the `qwen/qwen3.5-9b` parser + the answer-key math verifier
(`answer_key_judge.verify`, `qwen/qwen3.8-27b`, 5 readings). The run covered all 362 StepVerify **test**
solutions (175 correct, 187 wrong, 123 problems; split from `data/splits/stepverify_math.json`).

- Script: `scripts/e2e_stepverify.py` (run + score; the docstring explains the setup).
- Results: `results/e2e_stepverify/guarded__qwen3.8-27b/metrics.json` and `rows.csv` (no dataset text).
- Each solution's steps are joined into **one paragraph**, so the parser must find the step boundaries.
- Localization is **strict**: a CORRECT counts only if at least half of the pointed-at span lies inside the
  gold first-error step. "Any overlap" would let a one-step verbatim fallback always score a hit.

| | Repo pipeline, 27B (362 solutions) | 1.5B notebook pipeline (`results/course_stepverify`, 86 responses) |
|---|---|---|
| Correct actions (confirm valid + correct at the right step) | **220 / 362 = 61%** | 49 / 86 = 57% |
| Always-confirm baseline, same set | 175 / 362 = 48% | 49 / 86 = 57% |
| Wrong solutions confirmed | **0 / 187** | 34 / 37 (clean) |
| Valid solutions "corrected" | **0 / 175** | 0 |
| CORRECT at the right step | **58 / 71 = 82%** | 0 |
| CLARIFY that names the right step | 58 / 116 | n/a |
| Parser output rejected → verbatim fallback | 4 / 362 (with the workaround below) | n/a |
| Math cost per turn / latency | ~$0.00075 / 3.1 s | $0 local / 3.6 s |

Caveat: the two columns use **different test sets** (both held-out StepVerify), so compare rates, not counts.
The 27B numbers match a no-cost re-scoring of the verifier's saved outputs (219 correct actions vs 220 live), so
they are stable.

How to read it: the controller's rule (CORRECT only with a *confirmed* step, quoted from the student's own
words; otherwise CLARIFY) is what gives 0 false corrections. That rule works once the math verifier is strong.
With the 1.5B models the same design falls back to confirming almost everything.

## Two things the run found

1. **Parser format bug.** With `SPAN_SYSTEM`, `qwen3.5-9b` usually returns `{"steps": ["text", "text", ...]}`
   (bare strings), not `[{"source_quote": ...}]`. `validate()` rejects that ("Invalid step 1"), so almost every
   live parse falls back to newline splitting. `scripts/e2e_stepverify.py` wraps bare strings as source quotes
   (marked `WORKAROUND`); `src/` is unchanged.
2. **Under the default `guarded` policy, the fidelity check never runs.** The parser is asked for quotes only, so
   `is_verbatim(steps)` is True and the trace says `verbatim_by_construction`. All 362 rows went
   `validated_partition` → math. Fidelity is used only with `--policy verified-edits`. The poster has to describe
   this honestly. Suggested framing: "the fidelity check is not reliable enough yet to trust rewritten steps
   (it passed 83/86 stress edits), so the default never grades rewrites; the check is what would make rewrites
   usable."

## Tasks, in priority order

Work on the `course-project` branch. Commit each task separately and push. Tick the box and add one line on
what you found.

- [x] **1. Fix the parser format bug in `src/tutor_verifier/extraction.py`.** (Done Dec 7 from Miguel's session: `validate()` accepts bare strings, test added, `WORKAROUND` removed.) Accept a bare string step as
  `{"source_quote": s}` (in `hosted_extract` or `validate`; `validate` still has to check the quote against the
  student text). Add a test in `tests/test_controller.py`. Then remove the `WORKAROUND` block from
  `scripts/e2e_stepverify.py`.
  Done when `pytest` passes. The one known failure is the macOS `/private` temp-path test.
- [ ] **2. Commit what produced `results/course_stepverify/`.** That is the 1.5B ablation and the stress-test
  generator ("append a fabricated numerical conclusion to one hash-selected step"). It is not in the repo. Put it
  under `scripts/` with a docstring that says how to rerun it. Without it, the poster table can't be reproduced.
- [ ] **3. Stress test on the repo pipeline with the real fidelity bundle.** Upy has the bundle; it is not in
  git (`artifacts/` is ignored). Use the stress generator from task 2 to produce edited extractions. Pass them as
  `initial_extraction`, or add a `--stress` option to `e2e_stepverify.py`. Run `--policy verified-edits
  --fidelity-bundle <path>` and also `--policy guarded`. Report correct actions, false confirmations, and how
  many fabricated edits the fidelity gate accepted.
  Cost: under $1 on OpenRouter (there is about $9.80 of credit). This is the experiment that shows what fidelity
  adds, so it is the most useful new number for the poster if there is time.
- [ ] **4. Settle two facts the posters disagree on.** Write the answers under "Answers" below. Don't edit the
  posters themselves.
  - Which fidelity model does the controller actually load: the 0.75 ExtraTrees + 0.25 DeBERTa blend
    (threshold 0.4248, Upy's Keynote poster) or the "DeBERTa text-pair encoder + edit features", macro-F1 0.68
    (`results/reported_metrics.json`, Miguel's poster)? Are these the same model?
  - Labeled extraction count: 2,000 (Keynote poster) vs 760 hand-labeled on 152 problems (Miguel's poster).
    Our understanding: 2,000 is the size of the sheet, and 760 is what was used for the held-out numbers.

## Don'ts

- Don't change `answer_key_judge.RULES` or `decide()`. The reported verifier numbers depend on them.
- Don't commit `.env`, `data/raw/`, `outputs/`, `*.jsonl`, or model weights. `.gitignore` already covers
  these: the dataset records must not be committed.
- Don't push to `main` or `math-verifier`, and don't force-push.
- Don't edit the posters. They live in Google Drive and Canva, and Miguel and Upy will finalize them on the call.

## Answers (fill in)

-
