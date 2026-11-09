# tutor-verifier

Accountable math-correctness verifier for AI tutor turns. CS224V, Stanford, Fall 2026.
Miguel Villanueva and Upamanyu Dass-Vattam. Mentor: Heyu.

The verifier reads a math problem plus one written solution (or a tutoring conversation plus
one tutor turn) and returns, for every mathematical claim, a verdict with evidence: the quoted
span, the formal claim, correct / incorrect / follows-from-earlier-error / unresolved, and a
rationale. An LLM translates; SymPy decides. The LLM's arithmetic is never a verdict.

**Main data (since Nov 8, 2026; see `docs/dataset.md`):** 200 text-only problems sampled from
MATH (prealgebra, algebra) and U-MATH (differential, integral calculus), LLM-written student-style
solutions in LaTeX, labels from final-answer match plus planted single-step errors. Committed under
`data/problems/` and `data/solutions/`.

**Appendix data:** `allenai/tutormoments-preview`. It involves minors: it stays in `data/cache/`
(gitignored), is never redistributed, and no re-identification is attempted.

## Layout

- `docs/dataset.md` the problem bank, solution generation, labels, and what gets reported
- `docs/checker-limits.md` every checker rule that came out of a real case, with its limits
- `docs/claim-schema.md` shared claim representation (verifier output = reasoning-trace format)
- `docs/rubric.md` what counts as a claim, error taxonomy, when to mark unresolved; also the labeling guide
- `src/tutor_verifier/` the verifier
- `scripts/` `build_problems.py` (sample the bank), `gen_solutions.py` (write + label solutions),
  `verify_solutions.py` (run the verifier); older TutorMoments scripts (`run_dev.py`, `inject_dev.py`, ...)
- `data/problems/`, `data/solutions/` the committed dataset (public bank problems + LLM text, no minors)
- `data/splits/` committed ID lists: dev/test moments, the 700-replay sweep sample, 140 clean-pool
  candidates, 50 human hard-set turns
- `data/labels/` hand labels (committed; contain claim text but no raw transcripts)
- `outputs/` regenerable LLM outputs and labeling renders (gitignored: contains transcript text)

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env   # add ANTHROPIC_API_KEY
python scripts/build_problems.py     # sample the 200-problem bank (deterministic; already committed)
python scripts/gen_solutions.py      # write + label solutions (Sonnet 5.5; skips problems already done)
python scripts/verify_solutions.py   # extract + check every solution -> outputs/solutions/
python -m pytest -q                  # checker, injection, data tests
# TutorMoments appendix:
python scripts/load_data.py          # download + cache the three subsets (~125 MB)
python scripts/explore.py            # five benchmark cases, five human segments, dataset stats
```

Data is read as raw JSONL through `huggingface_hub`; `datasets.load_dataset` rejects this
dataset's `Json` feature type.

## Running the verifier

```bash
python scripts/run_dev.py --n 1 --dry-run   # print the exact prompt for one dev case, no API call
python scripts/run_dev.py --n 20            # extract + check 20 dev cases, write outputs/dev/*.json
```

## Labeling kit

```bash
python scripts/render_for_labeling.py cleanpool   # outputs/labeling/cleanpool.md: pick ~60 fully-correct bursts
python scripts/render_for_labeling.py human       # outputs/labeling/human.md: the 50 human hard-set turns
```

Read `docs/rubric.md` first. Labels go in `data/labels/*.jsonl` as
`{case_id, claim_id, status, labeler, note}`.

## Modules

| File | Stage | LLM? |
|---|---|---|
| `data.py` | load, join, split tutor bursts, build cases | no |
| `extract.py` | claims + board state from context and one burst | yes (Sonnet 5.5) |
| `check.py` | SymPy verdicts and deterministic rationale | no |
| `inject.py` | seven synthetic error types on a correct burst | no |
| `counterfactual.py` | revert an injection; perturb an uncited number | no |
| `numwords.py` | number words to digits and back | no |
