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

Correct actions on held-out turns (details: `experiments/results/ablation/summary.md` and `hard_summary.md`):

| system | grade school (942) | competition problems (869) | cost / turn (grade school) |
|---|---|---|---|
| the pipeline (all components) | 85.5% | 73.3% | $0.0013 |
| pipeline without math verifier and ensemble | 86.1% | **79.3%** | $0.0009 |
| one 27B call on the raw text | 86.0% | 75.9% | $0.0002 |
| one Opus call on the raw text | 87.0% | **84.0%** | $0.0058 |

- On grade-school problems every competent system is level; two thirds of each system's errors are shared, mostly
  corrections at which all systems point at the same text and disagree with the label.
- On competition problems the systems separate: Opus leads by 8 points; without its cautious components the pipeline
  beats the single 27B call (p = 0.03) but tells valid work it is wrong more often (61 v 13).
- Precise pointing (corrections narrowed to the wrong words) adds about 3 points and halves the pointed text.
- The fidelity verifier is a safeguard: it recovers the 4.6 points an aggressive rewriter costs, and approves
  rewrites at 91% precision on held-out problems.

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

## Handwritten solutions (FERMAT)

Tutoring on photos of handwritten work: a cheap vision model reads the page, and the question is whether cleaning up
that reading helps and whether the fidelity verifier keeps the cleanup honest. Uses FERMAT (`ai4bharat/FERMAT`), with
its LaTeX transcription as the reference for reading quality and the planted mistakes as labels. Everything is chosen
on a development split, frozen, then run once on the test split.

```bash
make fermat-data      # free: download + audit (fields, classes, gold steps, splits); check the audit first
make fermat-plan      # cost of every phase
nohup make fermat-dev > /dev/null 2>&1 &    # reading, rewrites, fidelity labels + retraining, dev run, choices frozen
make fermat-test      # the frozen plan on the test split, once
```

Report: `experiments/results/fermat/summary.md`. Details: `experiments/README.md`.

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
