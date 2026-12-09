# Fidelity bundle (deployed)

Load it like any fidelity bundle:

```python
from fidelity_verifier.loader import FidelityBundle
v = FidelityBundle.load("fidelity_verifier/bundle")
v.predict(problem, student, {"steps": [{"id": "S1", "text": "...", "source_quote": "..."}]})
```

`predict` returns `label` (FAITHFUL / AMBIGUOUS / UNFAITHFUL), `decision_score` (P(faithful) from the combiner),
`threshold` (approve), `reject_threshold`, `risky_step`, `reasons` and per-span evidence. Only FAITHFUL lets a
rewrite through.

- Evidence: deterministic comparison + the 27B difference finder (3 readings). No NLI model, no code comparison.
- Combiner: logistic regression with non-positive weights on the judge's DIFFERENT features.
- Approve if score >= 0.886 (marginal rule: isotonic P(faithful) >= 0.80 on out-of-fold train+dev).
- Reject (UNFAITHFUL) below 0.236; AMBIGUOUS between.
- Rules that reject outright: an invented number, a swapped operation. Veto: all readings say DIFFERENT.
- Held-out test: 72/110 faithful and 7/494 unfaithful rewrites approved (precision 91.1%).
- Requirements: scikit-learn 1.6.1, numpy, joblib, httpx; `OPENROUTER_API_KEY` for the judge.
