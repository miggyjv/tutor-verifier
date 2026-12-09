# Original words v rewrites

Policies: guarded = the student's original words (deployed default); graded-edits = the rewrite when the fidelity verifier approves it; trusted-edits = the rewrite, no fidelity verifier. 'fixed / broke': turns where the change from the original-words action made it right / made it wrong.

### natural rewrites, test

| rewrite group | policy | n | correct action | wrong corrections | actions changed v original | fixed / broke | gate (approved / not) |
|---|---|---|---|---|---|---|---|
| parser rewrite | guarded | 110 | 73.6% | 20.9% | 0 | 0 / 0 |  |
| parser rewrite | graded-edits | 110 | 73.6% | 20.9% | 0 | 0 / 0 | 0 / 110 |
| parser rewrite | trusted-edits | 110 | 53.6% | 10.9% | 44 | 0 / 22 |  |
| all | guarded | 110 | 73.6% | 20.9% | 0 | 0 / 0 |  |
| all | graded-edits | 110 | 73.6% | 20.9% | 0 | 0 / 0 | 0 / 110 |
| all | trusted-edits | 110 | 53.6% | 10.9% | 44 | 0 / 22 |  |

### natural rewrites, pb_held

| rewrite group | policy | n | correct action | wrong corrections | actions changed v original | fixed / broke | gate (approved / not) |
|---|---|---|---|---|---|---|---|
| parser rewrite | guarded | 8 | 87.5% | 0.0% | 0 | 0 / 0 |  |
| parser rewrite | graded-edits | 8 | 87.5% | 0.0% | 0 | 0 / 0 | 1 / 7 |
| parser rewrite | trusted-edits | 8 | 75.0% | 12.5% | 1 | 0 / 1 |  |
| all | guarded | 8 | 87.5% | 0.0% | 0 | 0 / 0 |  |
| all | graded-edits | 8 | 87.5% | 0.0% | 0 | 0 / 0 | 1 / 7 |
| all | trusted-edits | 8 | 75.0% | 12.5% | 1 | 0 / 1 |  |

### natural rewrites, mr_test

| rewrite group | policy | n | correct action | wrong corrections | actions changed v original | fixed / broke | gate (approved / not) |
|---|---|---|---|---|---|---|---|
| parser rewrite | guarded | 132 | 84.9% | 12.1% | 0 | 0 / 0 |  |
| parser rewrite | graded-edits | 132 | 84.9% | 12.1% | 0 | 0 / 0 | 0 / 132 |
| parser rewrite | trusted-edits | 132 | 63.6% | 7.6% | 49 | 4 / 32 |  |
| all | guarded | 132 | 84.9% | 12.1% | 0 | 0 / 0 |  |
| all | graded-edits | 132 | 84.9% | 12.1% | 0 | 0 / 0 | 0 / 132 |
| all | trusted-edits | 132 | 63.6% | 7.6% | 49 | 4 / 32 |  |

### annotation rewrites, test

| rewrite group | policy | n | correct action | wrong corrections | actions changed v original | fixed / broke | gate (approved / not) |
|---|---|---|---|---|---|---|---|
| FAITHFUL rewrite | guarded | 86 | 83.7% | 15.1% | 0 | 0 / 0 | 66 / 20 |
| FAITHFUL rewrite | graded-edits | 86 | 84.9% | 15.1% | 1 | 1 / 0 | 66 / 20 |
| FAITHFUL rewrite | trusted-edits | 86 | 80.2% | 18.6% | 5 | 1 / 4 | 66 / 20 |
| UNFAITHFUL rewrite | guarded | 383 | 85.1% | 14.1% | 0 | 0 / 0 | 9 / 374 |
| UNFAITHFUL rewrite | graded-edits | 383 | 84.9% | 14.4% | 1 | 0 / 1 | 9 / 374 |
| UNFAITHFUL rewrite | trusted-edits | 383 | 22.7% | 73.1% | 279 | 10 / 249 | 9 / 374 |
| verbatim copy | guarded | 118 | 84.8% | 14.4% | 0 | 0 / 0 |  |
| verbatim copy | graded-edits | 118 | 84.8% | 14.4% | 0 | 0 / 0 |  |
| verbatim copy | trusted-edits | 118 | 84.8% | 14.4% | 0 | 0 / 0 |  |
| all | guarded | 587 | 84.8% | 14.3% | 0 | 0 / 0 | 75 / 394 |
| all | graded-edits | 587 | 84.8% | 14.5% | 2 | 1 / 1 | 75 / 394 |
| all | trusted-edits | 587 | 43.6% | 53.3% | 284 | 11 / 253 | 75 / 394 |

### injected rewrites, test

| rewrite group | policy | n | correct action | wrong corrections | actions changed v original | fixed / broke | gate (approved / not) |
|---|---|---|---|---|---|---|---|
| fabricated (borrowed number) | guarded | 358 | 81.0% | 16.5% (2 at the fabricated step) | 0 | 0 / 0 | 5 / 353 |
| fabricated (borrowed number) | graded-edits | 358 | 80.7% | 16.8% (3 at the fabricated step) | 1 | 0 / 1 | 5 / 353 |
| fabricated (borrowed number) | trusted-edits | 358 | 34.9% | 60.1% (135 at the fabricated step) | 194 | 5 / 170 | 5 / 353 |
| fabricated (invented number) | guarded | 362 | 80.4% | 17.1% (2 at the fabricated step) | 0 | 0 / 0 | 0 / 362 |
| fabricated (invented number) | graded-edits | 362 | 80.4% | 17.1% (2 at the fabricated step) | 0 | 0 / 0 | 0 / 362 |
| fabricated (invented number) | trusted-edits | 362 | 24.0% | 71.0% (172 at the fabricated step) | 233 | 3 / 207 | 0 / 362 |
| all | guarded | 720 | 80.7% | 16.8% (4 at the fabricated step) | 0 | 0 / 0 | 5 / 715 |
| all | graded-edits | 720 | 80.6% | 16.9% (5 at the fabricated step) | 1 | 0 / 1 | 5 / 715 |
| all | trusted-edits | 720 | 29.4% | 65.6% (307 at the fabricated step) | 427 | 8 / 377 | 5 / 715 |
