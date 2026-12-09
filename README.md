# Evidence-aware math tutor

A math tutor that reads a student's worked solution and decides whether to **confirm** it, **correct** a specific
step, or **ask** about it. It is built to point at a step only when it is sure, and to say what that rests on:

```
student text ──► extractor ──► fidelity verifier ──► math verifier ──► controller ──► CONFIRM / CORRECT S2 / CLARIFY
                 9B parser,     only for reworded    27B readings vs.     maps evidence to an action;
                 exact quotes,  steps: rules + a     the answer key,      every correction quotes the
                 validated      27B difference       number check,        student's exact words
                 partition      finder               SymPy code check
```

Stanford CS224V, Fall 2026. Miguel Villanueva and Upamanyu Dass-Vattam.

## Layout

| folder | what is in it |
|---|---|
| [`data/`](data/) | dataset download, loaders, fixed splits, the fidelity labels (IDs only), the parser-error generator |
| [`extractor/`](extractor/) | the parser prompts and the validation that turns a reply into a character-anchored partition |
| [`fidelity_verifier/`](fidelity_verifier/) | the verifier, its training pipeline, and the **deployed weights** in `bundle/` |
| [`math_verifier/`](math_verifier/) | the answer-key judge, decision rules v1 / v3 / v4, number check, code check, evaluation |
| [`controller/`](controller/) | policies, the controller head, the `tutor` command line |
| [`experiments/`](experiments/) | ablations, the Opus-class comparison with cost, the original-vs-rewritten study, earlier results |
| [`deployment/`](deployment/) | HTTP API, Dockerfile, compose file |

Only the fidelity verifier is trained. The extractor and the math verifier are prompted models wrapped in code that
validates, votes and checks.

## Quick start

Everything runs from a terminal. The only secret is `OPENROUTER_API_KEY` in `.env` (gitignored).

```bash
make setup                               # .venv with everything; creates .env from .env.example
make test                                # 101 offline tests (CI runs them too, plus a Docker build)
make demo                                # one offline turn with a scripted judge
# put your key in .env:  OPENROUTER_API_KEY=sk-or-...
.venv/bin/tutor run controller/examples/pencils.json
make serve                               # http://localhost:8000/docs
make docker                              # the same API in a container
```

Every `make` target has a one-line description next to it in the `Makefile`.

## Policies

| policy | what the math verifier grades | where the feedback comes from |
|---|---|---|
| `guarded` (default) | the student's quoted spans | the student's quoted spans |
| `verbatim` | the student's lines, no parser | the same |
| `verified-edits` | an approved rewrite first, then the quoted spans | always the quoted spans |
| `graded-edits` | an approved rewrite; the quoted spans if the fidelity verifier does not approve | the graded steps |
| `trusted-edits` | the parser's rewrite as written (experiments only: "no fidelity verifier") | the graded steps |

Whatever the policy, a correction names the step by the student's exact character span.

## Results so far

All numbers are on held-out test sets: StepVerify test (362 turns), ProcessBench GSM8K held-out (180), MR-GSM8K
test (400), 942 turns in all. Every system ends in the same controller head. Details and every configuration:
`experiments/results/ablation/summary.md`.

| system | correct action | cost / turn |
|---|---|---|
| first pipeline: 9B parser rewrites graded as written | 78.7% | $0.0003 |
| deployed default before v2: math verifier on the student's quoted spans | 81.4% | $0.0004 |
| **v2: finer steps, corrections narrowed to the wrong words** | **86.1%** | $0.0003 |
| one 27B call on the raw text | 86.0% | $0.0002 |
| one Opus call on the raw text (733 of 942 turns) | 86.6% | $0.0058 |

- **v2 improves on the project's own pipeline** decisively: against the previous default, 53 turns only v2 got
  right v 9 only the old one did (exact McNemar p = 1e-8).
- **v2 ties a single 27B call** on accuracy, confirmed on 593 MR-GSM8K turns nothing had been tuned or scored on
  (87.2% v 87.4% for v2 + ensemble), and **points at under half as much text** (median 30 v 70 characters) with
  the same share of the pointer inside the labelled step (about 71%).
- **Opus is level with the 27B** at about 28 times the cost. On the turns where all three systems are wrong, they
  mostly point at the same text and disagree with the label: the remaining headroom on these grade-school sets is
  largely label ambiguity (StepVerify's teachers disagree on the first wrong step 47% of the time). Hard mode
  (below) tests competition problems, where the models themselves still make mistakes.
- **Rewrites:** grading the 9B parser's rewrites as written cost 5 to 6 points (they hid students' mistakes); the
  fidelity verifier blocks them. A 27B rewriter that only spells out calculations is safe but adds nothing, so on
  these sets grading the student's own words is as good as grading approved rewrites.

**Fidelity verifier** (152 held-out problems, 110 faithful and 494 unfaithful rewrites): the shipped bundle approves
72 faithful and 7 unfaithful rewrites (precision 91%), against 68 and 95 (42%) for the project's earlier verifier.
See [`fidelity_verifier/README.md`](fidelity_verifier/README.md).

## Hard mode

ProcessBench's competition subsets (MATH, OlympiadBench, Omni-MATH) with each problem's official worked solution
from its source dataset as the answer key (matched by problem text; unmatched problems are dropped). 300 turns per
subset, balanced, from the test half of the problems. Final answers are compared symbolically (SymPy, via
`math-verify`), the grade-school number check is off, and longer solutions are allowed. Nothing is tuned on these
problems: every rule and the v2 segmentation come from the grade-school dev splits.

```bash
make data-hard        # downloads, then prints how many problems found a key
make hard-plan        # what will run and its cost
nohup make hard > /dev/null 2>&1 &
tail -f logs/hard.log
```

Report: `experiments/results/ablation/hard_summary.md`.

## Rerunning everything

```bash
make setup                               # once; then put OPENROUTER_API_KEY in .env
make data                                # public datasets into data/raw/
make plan                                # what will run and its upper-bound cost; spends nothing
nohup make experiments > /dev/null 2>&1 &
tail -f logs/experiments.log
```

`make experiments` runs a $0.05 preflight, then: the v2 segmentation choice and every v2 config on the dev splits,
every config on the three test sets, the rewrite study, and Opus last, one test set at a time. Turns already run
(for example by the first run) are cached and cost nothing. The run stops before any step that would cross
`TV_BUDGET_USD` (default $20; Opus on all three sets needs about $35). To continue after it stops, raise the
budget in `.env` and run `make experiments` again. When it finishes:

```bash
zip -r results.zip experiments/results logs
```

## Details

```bash
make data                                # public datasets into data/raw/
make plan                                # estimated cost of the experiment suite, spends nothing
nohup make experiments > /dev/null 2>&1 &   # preflight (~$0.05), then everything; progress in logs/experiments.log
tail -f logs/experiments.log
make train-fidelity                      # optional: retrain the fidelity bundle on CPU (needs data/fidelity/raw)
```

The experiment suite is capped at `TV_BUDGET_USD` (default $20, set it in `.env`), stops before a step that would
cross it, and resumes where it stopped if you run it again: no call is paid for twice. Results land in
`experiments/results/` (aggregates, safe to commit); per-turn outputs stay in `experiments/outputs/` (gitignored).
Fidelity retraining needs the labeled extractions, which quote dataset text and are not in this public repository
([how to add them](data/fidelity/README.md)).

All model calls go through OpenRouter; a model id without a slash goes to the Anthropic API instead.

## Data and labels

StepVerify, MathDial, ProcessBench, GSM8K and MR-GSM8K are downloaded from Hugging Face and keep their own licenses;
their "student" solutions were written by language models, not by children. The fidelity labels were assigned by
hand by the two authors; an AI reviewer's suggestion was copied into the label column when it matched their
judgment, which is why many labels equal the suggestion column. `data/fidelity/labels.csv` publishes the labels with
their IDs and splits but no text.

## License

MIT for the code (see `LICENSE`). Datasets keep their own terms.
