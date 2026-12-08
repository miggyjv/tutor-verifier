# Evidence-aware math tutor

Stanford CS224V, Fall 2026. Miguel Villanueva and Upamanyu Dass-Vattam. Mentor: Heyu.

This project combines the fidelity work from our Colab notebooks with the answer-key math verifier. The controller validates the extraction against the student response, calls the math verifier, and returns a structured action and a short piece of feedback. A case contains a math problem, a worked reference solution and the student's original text.

## Run locally

From the folder containing `pyproject.toml`, use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pytest
tutor-verifier demo
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The demo uses a scripted math judge. It exercises the full controller route and catches an extraction that silently changes `8 - 2 = 5` to `8 - 2 = 6`. It needs no API key or trained model.

## Add your Colab export and run a live turn

1. Copy the entire exported `verifier_bundle/` from the ranking notebook into `artifacts/fidelity/`. See [Artifact setup](artifacts/README.md) for the exact Drive path and supported alternatives.
2. Install its dependencies with `python -m pip install -r artifacts/fidelity/requirements.txt`. Use a separate virtual environment if you switch between bundles with different pinned libraries.
3. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. The example configuration uses OpenRouter for the parser and the math judge. Explicit model options and the environment variables override the defaults.

```bash
# Exercise the actual local fidelity model without a hosted call
tutor-verifier artifacts --fidelity-bundle artifacts/fidelity --score-case examples/pencils_rewrite.json

# Run the controller with hosted parsing and answer-key math verification
tutor-verifier run examples/pencils.json --fidelity-bundle artifacts/fidelity

# Exercise the learned fidelity gate on a supplied rewrite
tutor-verifier run examples/pencils_rewrite.json --policy verified-edits --fidelity-bundle artifacts/fidelity
```

The default `guarded` policy copies all verified source spans into the math inputs. If you supply edited text with a bundle, the trace reports the fidelity decision. The `verified-edits` policy sends a full-coverage rewrite to a preliminary math check when the model approves it at the saved bundle threshold. It checks the original spans before issuing feedback. Use `--min-fidelity-score` to require a higher score in addition to the bundle verdict. `verbatim` bypasses parsing and sends the student's original lines directly to the math verifier.

| Math outcome on source text | Controller action |
|---|---|
| `NO_ERROR` | `CONFIRM` that the checks found no error |
| `HAS_ERROR` with a confirmed, in-range step | `CORRECT` by quoting that student step and asking the student to recheck it |
| Unconfirmed error or `NOT_SURE` | `CLARIFY` using an available source quote |
| Missing key or unavailable math verification | `UNRESOLVED` |

The CLI prints the action, feedback, trace, 1-based step IDs and zero-based character offsets. Live turns send problem, student text and the worked key to the hosted model as required by the stage. By default the math check uses the v3 rule: three readings, and two more only when those do not settle it ([details](docs/math_verifier.md)). `--rule v1` gives the poster rule with five readings; with it, `--votes 1` is a cheaper smoke test. An approved edit can trigger a second math call. Under v3, `math.backing` in the output says what a correction rests on (`number check`, `tested repair or slip`, `model only`, `4 of 5 readings`), and a correction that rests on the readings alone is worded more softly. `--tag` also runs the model-backed code check that can give the `tested repair or slip` label. When the parser's split is unusable, the response is split at line breaks and sentence ends.

## Results and replay

- [Notebook results](results/README.md) explains what is included and where to place your additional outputs. Run `tutor-verifier artifacts --results results` to read the aggregate JSON.
- [Math verifier and benchmark instructions](docs/math_verifier.md) preserves the original repo documentation. The math evaluator writes and resumes its hosted predictions under `outputs/math_verifier/`.
- [Colab notebooks](notebooks/README.md) lists the data generation and training sequence.

### End-to-end, live

`scripts/e2e_stepverify.py` runs the whole pipeline on each solution written as one paragraph: the 9B parser finds the steps, the 27B verifier reads them, and the controller picks the action. A correct action is `CONFIRM` on a valid solution or `CORRECT` on the labelled first wrong step (at least half of the quoted span inside it). A wrong correction is `CORRECT` on a valid solution or on another step. Brackets are 95% bootstrap intervals, resampled by problem.

| Held-out set | Rule | Correct action | Wrong corrections | Clarify | Wrong solution confirmed | Cost per turn |
|---|---|---|---|---|---|---|
| StepVerify test (362) | v1, run Dec 2 | 60.8% | 3.6% | 35.6% | 0% | $0.00075 (math only) |
| StepVerify test (362) | v3, run Dec 7 | 76.0% [71, 81] | 19.3% [15, 24] | 4.7% | 0% | $0.00063 |
| ProcessBench GSM8K, held-out half (180) | v1, run Dec 7 | 61.7% [55, 68] | 0.6% | 35.6% | 2.2% | $0.00112 |
| ProcessBench GSM8K, held-out half (180) | v3, run Dec 7 | 82.8% [77, 88] | 7.2% [4, 11] | 7.2% | 2.8% | $0.00085 |

v3 costs include the parser and the code tag (`--tag`). On the same turns v3 takes the correct action where v1 did not 57 times against 2 on StepVerify and 39 against 1 on ProcessBench (exact McNemar p < 1e-10 on both). It also makes 57 and 12 more wrong corrections, none fewer. Most of those are a correction on a wrong solution that points at a different step from the labelled one (65 of 70 on StepVerify, 10 of 13 on ProcessBench); a valid solution was corrected 5 times in 175 and 3 times in 90. StepVerify has one teacher's label per solution, and teachers who labelled the same solution often disagree: counting any teacher's step as right gives v3 83.1% correct with 12.2% wrong corrections. Median latency was 2.3 to 2.5 s per turn (90th percentile 5 to 6 s) with 12 turns running at once.

Corrections on the labelled step, by what backs them (`math.backing`):

| `backing` | StepVerify test | ProcessBench held-out |
|---|---|---|
| `number check` | 58 of 72 | 24 of 27 |
| `tested repair or slip` | 25 of 47 | 20 of 24 |
| `model only` | 26 of 51 | 14 of 17 |
| `4 of 5 readings` | 2 of 11 | 4 of 7 |

The rule was fixed before these runs, but the test sets had been scored offline three times while it was developed, so treat the numbers as a faithful live measurement and not as a fresh test. Results are in `results/e2e_stepverify/` (`guarded__qwen3.8-27b` is v1; `__v3tag` is v3 with the code tag; `__pb_held` is the ProcessBench half).

**v4 (`--rule v4`, run Dec 7)** is v3 that starts with one reading and stops there when code agrees with it (a clean reading and a final answer equal to the key's, or a named step that the number check names too). It was also scored on 400 MR-GSM8K turns (`--split mr_test`) that no rule was developed or scored on before.

| Set | Rule | Correct action | Wrong corrections | Clarify | Cost per turn |
|---|---|---|---|---|---|
| MR-GSM8K, new (400) | v4 | 89.0% [86, 92] | 8.0% | 2.5% | $0.00041 |
| | v3 | 87.8% [85, 91] | 7.2% | 4.5% | $0.00064 |
| | one 27B call | 87.2% [84, 90] | 10.2% | 1.5% | $0.00013 |
| | Opus, one call | 92.0% [89, 94] | 7.0% | 0.5% | $0.00522 |
| StepVerify test (362) | v4 | 77.9% [73, 83] | 17.7% | 4.4% | $0.00046 |
| ProcessBench GSM8K, held-out half (180) | v4 | 85.6% [80, 91] | 7.8% | 3.9% | $0.00064 |

v4 costs 25 to 36% less than v3 because 60 to 74% of turns settle on one reading, and it takes the correct action slightly more often on all three sets (28 turns only v4 against 11 only v3 in total, exact McNemar p = 0.009). It is still behind one Opus call on MR-GSM8K (p = 0.02) and ProcessBench (p = 0.008) at about a thirteenth of the cost. Details, including what did not help, are in [docs/math_verifier.md](docs/math_verifier.md#v4-one-reading-when-code-agrees-with-it).

```bash
python scripts/e2e_stepverify.py run   --split test --tag        # v3; --rule v4 for v4, --rule v1 for the poster rule
python scripts/e2e_stepverify.py score --split test --tag
```

```bash
tutor-verifier replay --split test \
  --fidelity-predictions results/local/fidelity/test_predictions.csv \
  --annotation-csv data/raw/fidelity_annotation_2000_labeled.csv \
  --math-predictions outputs/math_verifier/sheet_variants/qwen3.8-27b__key__v5.jsonl
```

Replay joins by pair ID and verifies source and candidate text before consuming cached votes. The current workbook and the repo fixture have different variant coverage. Check `join_audit` before interpreting results. Reported notebook metrics and cached replay metrics remain separate from live controller results.

## Add this to your GitHub repo

Extract this ZIP and copy its contents into the root of your clone of `miggyjv/tutor-verifier`. Keep the clone's `.git/` directory. Commit the project files and push from that clone. The ZIP includes source, notebooks, the original evaluation fixture and aggregate metrics. It uses Git ignore rules for local weights, credentials, raw data and per-example notebook results.
