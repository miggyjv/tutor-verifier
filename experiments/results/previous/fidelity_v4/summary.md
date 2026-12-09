# Fidelity verifier v4: run b66a1f7e3a36be94

Test: 604 edited extractions on 152 problems (110 faithful, 494 unfaithful).

## 1. Labels

- Rows with two reviewer labels: 0; raw agreement n/a; Cohen's kappa None. On edited rows: kappa None.
- Rows with a final label but no reviewer label: 1779 (of those, equal to the AI suggestion: 1779).
- Verbatim rows labeled not faithful: 6.

## 4. Rules (decided on train+dev)

| rule | fires | unfaithful | precision | enabled |
|---|---|---|---|---|
| number_lost | 500 | 461 | 92.2% | no |
| number_invented | 281 | 277 | 98.6% | yes |
| operation_swapped | 63 | 63 | 100.0% | yes |

## 2, 3, 5. Evidence sets (test, edited extractions)

Enabled rules reject in every row of this table; the evidence set is what the combiner sees.

| evidence | model | calls | OOF AP | test AP | recall policy: faithful / unfaithful approved | precision policy: faithful / unfaithful approved |
|---|---|---|---|---|---|---|
| deterministic only | boosted_trees | 0 | 0.502 | 0.436 | 70/110 / 116/494 | 7/110 / 4/494 |
| code only | logistic | 1 | 0.308 | 0.246 | 61/110 / 195/494 | 9/110 / 32/494 |
| deterministic + code | boosted_trees | 1 | 0.505 | 0.472 | 75/110 / 114/494 | 15/110 / 8/494 |
| judge only | logistic | 3 | 0.820 | 0.845 | 86/110 / 15/494 | 90/110 / 21/494 |
| deterministic + judge **(deployed)** | logistic | 3 | 0.858 | 0.863 | 79/110 / 14/494 | 96/110 / 40/494 |
| nli only | boosted_trees | 0 | 0.584 | 0.541 | 74/110 / 87/494 | 11/110 / 2/494 |
| deterministic + nli | boosted_trees | 0 | 0.598 | 0.569 | 72/110 / 78/494 | 17/110 / 6/494 |
| all evidence | boosted_trees | 4 | 0.851 | 0.864 | 78/110 / 14/494 | 91/110 / 36/494 |

## Deployed (precision policy)

- Approve if score >= 0.6540; reject below 0.2347; AMBIGUOUS between. Precision target 80.0% reached on train+dev.
- Faithful rewrites approved: 96/110 (87.3%, 95% CI [0.8058, 0.9358]).
- Unfaithful rewrites approved: 40/494 (8.1%, 95% CI [0.0531, 0.1122]).
- Precision of approvals: 70.6%; macro-F1 0.862.
- Three-way: {"FAITHFUL": {"faithful": 96, "unfaithful": 40}, "UNFAITHFUL": {"faithful": 8, "unfaithful": 421}, "AMBIGUOUS": {"faithful": 6, "unfaithful": 33}}.
- At the two-thirds-recall operating point instead: 79/110 faithful, 14/494 unfaithful approved, macro-F1 0.867.

## 1. What gets through (test)

| deterministic category | edits | faithful | new false approvals | incumbent false approvals |
|---|---|---|---|---|
| number changed or removed | 310 | 32 | 10 | - |
| rewording, numbers intact | 133 | 30 | 10 | - |
| number added | 88 | 27 | 12 | - |
| scope or quantity word changed | 44 | 9 | 7 | - |
| text deleted, nothing added | 22 | 12 | 1 | - |
| operation changed | 5 | 0 | 0 | - |
| negation changed | 2 | 0 | 0 | - |

Rows behind every number: test_predictions.csv, false_approvals_test.csv, oof_predictions_train_dev.csv.
The test problems were inspected in earlier rounds; treat these as follow-up results, not a fresh test.
