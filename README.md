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

From the runs behind this repository (`experiments/results/previous/`); the experiment suite in `experiments/`
re-measures them alongside the ablations.

**End to end** (the parser splits one-paragraph solutions; `guarded`, v4 rule):

| test set | correct action | wrong corrections | clarify | cost per turn |
|---|---|---|---|---|
| StepVerify test (362) | 77.9% | 17.7% | 4.4% | $0.00046 |
| ProcessBench GSM8K held-out (180) | 85.6% | 7.8% | 3.9% | $0.00064 |
| MR-GSM8K (400) | 89.0% | 8.0% | 2.5% | $0.00041 |

**Fidelity verifier** (152 held-out problems, 110 faithful and 494 unfaithful rewrites): the shipped bundle approves
72 faithful and 7 unfaithful rewrites (precision 91%), against 68 and 95 (42%) for the project's earlier verifier.
It was chosen on train+dev among twelve combiner / threshold / veto variants; see
[`fidelity_verifier/README.md`](fidelity_verifier/README.md) for how, and for the caveats.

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
