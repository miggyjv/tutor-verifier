# Brief for Upamanyu

Nov 6, 2026. Repo: `github.com/miggyjv/tutor-verifier` (private; ask Miguel for access).

## Read first, in this order

1. `docs/PLAN.md` sections 1 to 3 and 14 (what we're building, what was decided).
2. `docs/claim-schema.md` (the format your traces use; it is also the extractor's output).
3. `docs/rubric.md` (what counts as a claim, when to say unresolved, the error taxonomy).

Push back on anything in the schema or rubric before we both start coding against them. Edit the
docs directly and commit; they are the source of truth, not the code.

## Setup

```bash
git clone <repo> && cd tutor-verifier
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
python scripts/load_data.py     # ~125 MB, cached in data/cache (gitignored, never commit)
python scripts/explore.py       # look at what a case is
```

## Your week (Nov 9)

**Survey of tutor turns.** Using `tutor_verifier.data.build_cases`, answer over the plain-prompt
first bursts: how many claims per burst, what kinds (step / conclusion / endorsement / method),
how often numbers appear as words vs digits, which models state the most numbers. Rough counts
are fine; a short markdown in `docs/survey.md` with a table or two.

**Twenty traces.** Pick 20 bursts from the dev slice (`data/splits/moments_split.json`, key `dev`),
spread across models, and hand-write the `board` and `claims` for each in the schema format. Three
examples are in `data/traces/`. Leave `status` null. Put yours in `data/traces/` too, one JSON per
case, named by `case_id`. These become the extractor's first labeled examples and the first test of
whether the schema is writable by a human.

## Baselines (Nov 16)

Two prompts, same model (Claude Sonnet 5.5), same cases the verifier runs on:

1. Zero-shot: context + tutor burst, "list every mathematical error with an explanation".
2. Chain-of-thought: same, but "work through the math step by step first".

Put them in `src/tutor_verifier/baselines.py` with the same `Case` input the extractor takes, so
one runner can drive all three systems. Output is free text, saved alongside the case id. The
judging rule for scoring free text is rubric section 5.

## Shared

- Labeling: rubric section 6. We start with the same 10 practice bursts.
- The clean pool: `python scripts/render_for_labeling.py cleanpool` renders 140 candidates to
  `outputs/labeling/cleanpool.md`. Mark each fully-correct or not. We need ~60 agreed-correct ones.
