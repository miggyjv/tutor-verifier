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

```bash
tutor-verifier replay --split test \
  --fidelity-predictions results/local/fidelity/test_predictions.csv \
  --annotation-csv data/raw/fidelity_annotation_2000_labeled.csv \
  --math-predictions outputs/math_verifier/sheet_variants/qwen3.8-27b__key__v5.jsonl
```

Replay joins by pair ID and verifies source and candidate text before consuming cached votes. The current workbook and the repo fixture have different variant coverage. Check `join_audit` before interpreting results. Reported notebook metrics and cached replay metrics remain separate from live controller results.

## Add this to your GitHub repo

Extract this ZIP and copy its contents into the root of your clone of `miggyjv/tutor-verifier`. Keep the clone's `.git/` directory. Commit the project files and push from that clone. The ZIP includes source, notebooks, the original evaluation fixture and aggregate metrics. It uses Git ignore rules for local weights, credentials, raw data and per-example notebook results.
