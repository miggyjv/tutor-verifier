# experiments

Everything here runs through OpenRouter and is capped by a ledger (`outputs/ledger.json`, `TV_BUDGET_USD`, default
$20). Every run resumes where it stopped; failed calls are retried on the next run and never cached.

```bash
make plan                                     # the plan and its estimated cost
nohup make experiments > /dev/null 2>&1 &     # preflight, then the suite; tail -f logs/experiments.log
make ablation SPLIT=mr_test                   # or one piece at a time
make rewrites SOURCE=annotation
make report
```

or directly:

```bash
python -m experiments.models opus             # which Opus ids OpenRouter has, and their prices
python -m experiments.preflight               # ~$0.05: data sizes, model ids, the key, the bundle, 2 real turns
python -m experiments.run_all --plan          # the plan and its estimated cost
python -m experiments.run_all                 # the whole suite, then the reports
```

If the Opus id is wrong, set `TV_OPUS_MODEL` in `.env` to one that `python -m experiments.models opus` lists.

## 1. Ablations and the Opus comparison (`ablation.py`)

Each configuration ends in the same controller head. "LLM" is the base system without the two verifiers: the 9B
parser in edit mode (so it may reword steps) and one 27B reading against the answer key.

| config | what gets graded | math stage |
|---|---|---|
| LLM only | the parser's steps as written | one 27B reading |
| LLM + fidelity verifier | rewrites only if the fidelity verifier approves (`graded-edits`) | one 27B reading |
| LLM + math verifier | the parser's steps as written | math verifier (v4) |
| **Full pipeline** | rewrites only if approved (`graded-edits`) | math verifier (v4) |
| LLM, quoted spans only | the student's spans (`guarded`) | one 27B reading |
| Math verifier, quoted spans only | the student's spans (`guarded`, the deployed default) | math verifier (v4) |
| One 27B call | the raw text; the model picks the action | |
| One Opus call | the raw text; the model picks the action | |

The pipeline configs share one parser call and one fidelity verdict per turn, and identical step lists share one
math result, so configs differ only where they differ by design. Each config's cost is its standalone cost.
Scored on StepVerify test, ProcessBench held-out and MR-GSM8K test, with problem-level bootstrap intervals, the
any-teacher rates on StepVerify, and an exact McNemar test of each config against the full pipeline.
Results: `results/ablation/summary.md` and `results/ablation/<split>/`.

### Version 2 (`v2_*`)

The first run showed the pipeline lost to a single raw-text 27B call mainly on *pointing*: in 36 of the 42 turns
where only the single call was right, the pipeline had found the error inside a span too long to count as the
labelled step, because the 9B parser merged steps. Version 2 adds three things:

1. **Pointing.** The judge also names the wrong words in the step it flags (`key+quote` prompt), and the controller
   narrows the correction to them. Steps are finer: a `fine` 9B prompt (one sentence or calculation per step) or
   plain sentence splitting; `ablation select` picks one on the dev splits (StepVerify calibrate, ProcessBench dev).
2. **Rewrites worth checking.** A 27B rewriter only writes out calculations the student states and resolves
   references; the fidelity verifier decides which rewrites may be graded (`v2_llm_fidelity`, `v2_full`).
3. **Ensemble.** `*_ens` combines a config with the raw-text 27B call; a third raw-text reading decides
   disagreements, and with no majority the tutor asks.

Every v2 choice is made on the dev splits; the test sets are scored once with it. The table's last column compares
each config with the single 27B call on the same turns (exact McNemar).

### Hard mode (`run_hard.py`)

The same harness on competition problems: `hard_math`, `hard_olympiad`, `hard_omni` (300 turns each, from
`data/hard.py`). It runs the single 27B call, the old default, the v2 configs and Opus, with symbolic answer
matching and the number check off (`ablation.HARD_ENV`). Opus runs last and with two parallel calls, because new
OpenRouter accounts are rate-limited on it. `make hard-plan` shows the cost first.

`python -m experiments.pointing` (or `make pointing`) reports, for any splits, the median length of each config's
pointed span, how much of it lies inside the labelled step, and how often valid work was told it was wrong.

## Handwritten solutions: FERMAT (`fermat.py`)

1. **Reading.** Two cheap vision models (`TV_FERMAT_READERS`, default Gemini Flash-Lite and Qwen2.5-VL-32B; check the
   ids with `python -m experiments.models vl`) transcribe the development images; the one closer to FERMAT's own LaTeX
   is chosen. It reads every split; the other reads dev and test again, so the two readings can be compared.
2. **Rewrites.** Each reading is split into steps and rewritten three ways: an OCR cleanup ("tidy", 27B), the careful
   27B rewriter, and the 9B parser's edit mode.
3. **Fidelity.** Rewrites of flawed solutions are labeled automatically from where the planted mistake is (a rewrite
   that loses it is unfaithful), the verifier is retrained on grade-school plus FERMAT labels
   (`fidelity_verifier/bundle_fermat/`), and both verifiers are scored on held-out FERMAT rewrites. A sheet of 150
   automatic labels (`outputs/fermat/handcheck.csv`) lets you measure how often they are right.
4. **Pipeline.** On dev: FERMAT's transcription (upper bound), the raw reading, the cleanup trusted, gated by the shipped
   verifier, gated by the retrained one, plus asking when the two readings disagree, plus the math verifier; one 27B
   call on the reading. "The pipeline" is chosen on dev (most correct actions without telling valid work it is wrong
   more often than the 27B call), the plan and five hypotheses are frozen (`results/fermat/plan.json`), and the test
   split runs once, adding Opus on the reading and Opus seeing the image. `fermat test` refuses to run if the code or
   the test split changed after the freeze.

## 2. The student's words v rewrites (`rewrites.py`)

The controller with the math verifier, under `guarded` (original words), `graded-edits` (approved rewrites) and
`trusted-edits` (rewrites, no gate), on three kinds of rewrites:

- **natural**: the parser's own rewrites, from the ablation runs;
- **annotation**: the hand-labeled faithful and unfaithful rewrites of the fidelity set's 152 test problems, with
  math gold from StepVerify;
- **injected**: each test solution with a fabricated conclusion appended to one step, using a number nobody wrote
  (which the rules catch) or one borrowed from elsewhere in the problem (which they cannot).

Reported per rewrite group: tutoring outcomes, how often the action differs from grading the original words, how
many of those changes fixed or broke the action, the fidelity gate's decisions, and (injected) corrections pointing
at the fabricated step of a valid solution. `verified-edits` is not run: its feedback always comes from the original
words, so its actions equal `guarded`'s by construction (`tests/test_policies.py`).

## Earlier results and legacy code

`results/previous/` holds the project's earlier aggregate results: the end-to-end runs with rules v1, v3 and v4,
the fidelity v4 run and its fix comparison, the 1.5B prototype. `legacy/` holds the Colab notebooks behind the earlier
fidelity verifiers and the prototype, converted to scripts; they keep their Colab and Drive paths, are kept for
provenance, and were not re-run after conversion.
