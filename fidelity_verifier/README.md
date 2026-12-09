# fidelity_verifier

Decides whether an extraction that rewords the student's steps still says what the student said, mistakes
included. Only `verified-edits` and `graded-edits` consult it; the default `guarded` policy never grades rewrites.

| path | |
|---|---|
| `verifier.py` | the verifier: per-span deterministic evidence, rules, code comparison, the 27B difference finder, NLI scoring, the combiner, `FidelityVerifier.load(folder).predict(problem, student, extraction)` |
| `loader.py` | loads a bundle the way the controller does (`FidelityBundle.load`) |
| `bundle/` | **the deployed weights**: `fidelity_verifier.py` (a copy of `verifier.py`), `combiner.joblib`, `policy.json` |
| `train/` | the training pipeline (below) |

## How a rewrite is judged (the shipped bundle)

1. Steps whose text equals their quote are copies; an extraction of copies is FAITHFUL with no model call.
2. Each reworded step is compared with the student's quote in code. Two rules reject outright: a number that
   appears in neither the response nor the problem, and an operation swapped between the same two numbers.
3. A 27B *difference finder* (`qwen/qwen3.8-27b`, three readings at temperature 0.7) lists every meaning
   difference per reworded step: number, operation, reference, condition, omission, addition, repair.
4. A logistic combiner, whose weights on the judge's DIFFERENT features are constrained to be non-positive, turns
   the evidence into P(faithful). It approves (FAITHFUL) only above the *marginal* threshold, the score at which an
   isotonic fit of P(faithful) on out-of-fold scores reaches 80%. Below the reject threshold it says UNFAITHFUL,
   otherwise AMBIGUOUS.
5. Veto: no approval when all three readings called a step DIFFERENT.

Needs `OPENROUTER_API_KEY`; about $0.0004 per reworded extraction. scikit-learn must be 1.6.1 (the combiner is a
pickle; `pyproject.toml` pins it).

## Results (152 held-out problems; 110 faithful, 494 unfaithful rewrites)

| verifier | faithful approved | unfaithful approved | precision of approvals |
|---|---|---|---|
| earlier project verifier (text-pair encoder + edit features) | 68 | 95 of 498 | 41.7% |
| v4 first export (logistic, cumulative threshold) | 96 | 40 | 70.6% |
| **shipped: sign-constrained logistic, marginal threshold, veto** | **72** | **7** | **91.1%** |
| same evidence, monotone boosted trees, marginal threshold | 69 | 6 | 92.0% |

Out of fold on train+dev, the shipped variant approves 122 of 185 faithful and 11 of 805 unfaithful rewrites. It
was chosen there by F0.5 among twelve variants (`train/fv4_fit.py`, `search_variants`). The fix was designed after
reading the first export's test errors (the combiner approved 33 rewrites that every reading called DIFFERENT, and
the cumulative threshold admitted a band of approvals only 40 to 48% faithful), so the test rows are a follow-up
comparison, not a fresh test. The test problems had also been inspected in earlier rounds. Earlier-version
results: `experiments/results/previous/fidelity_v4*`.

What the evidence groups add (out-of-fold average precision): deterministic only 0.50, code comparison only 0.31,
NLI only 0.58, difference finder only 0.82, deterministic + difference finder 0.86 (shipped), everything 0.85.
The code comparison and the NLI cross-encoder are kept in the training pipeline for these ablations but are not in
the shipped bundle.

## Training

```bash
make train-fidelity          # = python -m fidelity_verifier.train.run --no-nli --install; CPU; needs data/fidelity/raw
```

Copy the original run's reply cache from Drive (`fidelity_realistic_2000_v3/fidelity_verifier_v4/llm_cache/`) to
`fidelity_verifier/runs/llm_cache/` first and retraining makes no model calls. Stages: `fv4_data` (splits, label audit) ->
`fv4_llm` (difference finder and translator, every reply cached) -> `fv4_nli` (GPU, optional) -> `fv4_fit`
(rules decided on train+dev, evidence sets compared by problem-grouped cross-validation, the twelve-variant search,
one test evaluation, error analysis, the bundle, and a round trip that reloads the bundle and checks it reproduces
the scores). The NLI stage needs a GPU; drop `--no-nli` only on a machine that has one.

## Retraining with FERMAT

`python -m experiments.fermat dev` writes FERMAT's automatically labeled rewrites next to the grade-school labels
(`data/fidelity/combined/`), retrains with the same pipeline (reusing every cached judge reply), and installs the result
as `bundle_fermat/`; the shipped `bundle/` is not touched. Its test metrics are reported by data source, so the
grade-school test (152 problems) shows whether anything got worse and the FERMAT test whether it got better.
