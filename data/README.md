# data

| path | what | committed |
|---|---|---|
| `download.py` | `python -m data.download` fetches StepVerify, ProcessBench (GSM8K), GSM8K test, MR-GSM8K, MathDial into `raw/` | yes |
| `loaders.py` | turns the raw files into items: problem, answer key, the solution's steps, the labeled first wrong step | yes |
| `splits/stepverify_math.json` | StepVerify tune / calibrate / test, by problem (SHA-1 of the normalized problem text), seed 224 | yes |
| `splits/fidelity_sheet_problems.json` | the 400 problems in the fidelity annotation set, kept out of every StepVerify split | yes |
| `fidelity/labels.csv` | the 2,000 fidelity labels: pair ID, problem ID, split, label, kind, source, whether edited | yes |
| `fidelity/generate_parser_errors.py` | one Colab cell that regenerates the annotation pool (Qwen2.5-3B proposals, critic screen) | yes |
| `hard.py` | hard mode: ProcessBench MATH / OlympiadBench / Omni-MATH with answer keys from the source datasets | yes |
| `raw/` | downloaded datasets (`python -m data.download hard` adds the hard-mode files) | no |
| `fidelity/raw/` | the labeled extractions with text, from Drive | no |

Splits used by the experiments (all by problem, so no problem crosses a split):

| name | source | size |
|---|---|---|
| `test` | StepVerify test | 362 solutions (175 valid, 187 with a mistake) |
| `pb_held` | ProcessBench GSM8K, held-out half (seed 224) | 180 |
| `mr_test` | MR-GSM8K problems in neither set above, about 400 turns (seed 224) | 400 |
| `calibrate`, `pb_dev` | where the decision rules were tuned | |
| `mr_reserve` | MR-GSM8K turns kept back; used once to confirm the v2 comparison | 593 |
| `hard_math`, `hard_olympiad`, `hard_omni` | ProcessBench competition subsets, test half, 150 flawed + 150 correct each | 300 each |

Every StepVerify "student" text was written by GPT-3.5, and only the first wrong step is labeled.
