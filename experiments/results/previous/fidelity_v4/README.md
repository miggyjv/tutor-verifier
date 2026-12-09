# Fidelity verifier v4: held-out results

Produced by the Colab notebook that `fidelity_verifier/train/` replaces (run `b66a1f7e3a36be94`, Colab GPU, OpenRouter judge,
2026-12-08). The files here are aggregates only. Per-example predictions contain problem and student text and stay
in Drive under `fidelity_realistic_2000_v3/fidelity_verifier_v4/b66a1f7e3a36be94/`, as does the deployable bundle.

## Headline

Test set: the 152 held-out problems used by every earlier fidelity notebook; 604 edited extractions
(110 faithful, 494 unfaithful). Everything below was chosen on train+dev (248 problems, 990 edited extractions)
with problem-grouped cross-validation before test was scored.

| verifier | faithful rewrites approved | unfaithful rewrites approved | precision of approvals | macro-F1 |
|---|---|---|---|---|
| previous bundle (text-pair encoder + edit features, threshold 0.4248)¹ | 68/110 (61.8%) | 95/498 (19.1%) | 41.7% | 0.676 |
| **v4 as deployed** (difference finder + deterministic evidence, precision policy) | **96/110 (87.3%)** [81, 94] | **40/494 (8.1%)** [5.3, 11.2] | **70.6%** [62, 79] | **0.862** |
| v4 at the two-thirds-recall point (also chosen on train+dev) | 79/110 (71.8%) [63, 81] | 14/494 (2.8%) [1.3, 4.7] | 84.9% [77, 92] | 0.867 |
| v4 + unanimous-DIFFERENT veto (post hoc, see below) | 86/110 (78.2%) | 17/494 (3.4%) | 83.5% | – |

Brackets: 95% bootstrap intervals resampling problems. ¹ From `../fidelity_legacy_reported_metrics.json`. That bundle could
not be loaded in the current Colab environment (`incumbent_report.json`), so there is no paired comparison. Its
608 edited rows include 4 that v4 sees as exact copies; all 4 are labeled unfaithful, and counting them as v4
approvals gives 44/498 (8.8%) unfaithful approved and 68.6% precision, which is the like-for-like comparison.

Threshold-free: test AUROC 0.959, average precision 0.863 (FAITHFUL as the positive class).

## What each kind of evidence adds (`ablations.csv`)

| evidence | model calls per rewrite | out-of-fold AP | test AP |
|---|---|---|---|
| deterministic only | 0 | 0.502 | 0.436 |
| code comparison only | 1 | 0.308 | 0.246 |
| deterministic + code | 1 | 0.505 | 0.472 |
| NLI only (zero-shot + fine-tuned) | 0 | 0.584 | 0.541 |
| deterministic + NLI | 0 | 0.598 | 0.569 |
| difference finder only | 3 | 0.820 | 0.845 |
| **deterministic + difference finder** (deployed) | 3 | **0.858** | 0.863 |
| all evidence | 4 | 0.851 | 0.864 |

The 27B difference finder carries almost all of the signal. The code comparison and the NLI cross-encoder (out-of-fold
extraction AUROC 0.88 on its own) add nothing on top of it, so the deployed bundle uses neither and needs no GPU.

## Rules (`rules_report.json`)

| rule | fires on train+dev | unfaithful | precision | enabled |
|---|---|---|---|---|
| a number the student wrote disappears | 500 | 461 | 92.2% | no (39 faithful edits drop a number, e.g. an echoed result) |
| a number appears that is in neither the response nor the problem | 281 | 277 | 98.6% | yes |
| an operation is swapped between the same two numbers | 63 | 63 | 100% | yes |

## What still gets through (`error_analysis.json`)

Of the 40 test false approvals, 24 are edits the generator described as attachment or role errors, 5 silent repairs,
4 entity or reference errors. 33 change a single step. **23 of the 40 were approved although all three readings of
the difference finder called the step DIFFERENT.** The logistic combiner learned to override a unanimous judge on
some patterns, most often an extraction that appends a calculation the student made in another step.

## A post-hoc fix: never approve against a unanimous DIFFERENT

This was found by reading the test false approvals, so it is not a pre-registered result. The same pattern is in the
out-of-fold train+dev predictions, which were available before test:

| | train+dev, out of fold | test |
|---|---|---|
| as deployed | 144/185 faithful, 36/805 unfaithful approved (precision 80.0%) | 96/110, 40/494 (70.6%) |
| with the veto | 133/185, 18/805 (88.1%) | 86/110, 17/494 (83.5%) |

The veto is now part of the shipped bundle (see `../fidelity_v4_fix/` and `fidelity_verifier/README.md`). Report the
deployed row as the result and the veto row as a follow-up that needs fresh data to confirm.

## Labels

The labels were assigned by hand by the two authors; an AI reviewer's suggestion was copied into the label column
when it matched their judgment. That is why `data_audit.json` finds the final label equal to the suggestion column
on 1,779 of 2,000 rows and no row with two separate reviewer columns filled. 6 verbatim rows (exact copies) are
labeled not faithful.

## Cost

1,594 edited extractions x (3 readings + 1 translation) took 15 minutes and $0.84 on OpenRouter. The deployed
bundle makes 3 calls per rewritten extraction (about $0.0004) and none for exact copies.
