# tutor-verifier

Accountable math-correctness verifier for AI tutor turns. CS224V, Stanford, Fall 2026.
Miguel Villanueva and Upamanyu Dass-Vattam. Mentor: Heyu.

The verifier reads a tutoring conversation plus one tutor turn and returns, for every
mathematical claim in that turn, a verdict with evidence: the quoted span, the formal
claim, correct / incorrect / follows-from-earlier-error / unresolved, and a rationale.
An LLM translates; SymPy decides. The LLM's arithmetic is never a verdict.

Developed and evaluated on `allenai/tutormoments-preview`. The data involves minors:
it stays in `data/cache/` (gitignored), is never redistributed, and no re-identification
is attempted.

## Layout

- `docs/claim-schema.md` shared claim representation (verifier output = reasoning-trace format)
- `docs/rubric.md` what counts as a claim, error taxonomy, when to mark unresolved; also the labeling guide
- `src/tutor_verifier/` the verifier
- `scripts/` data loading, exploration, splits
- `data/splits/` dev/test moment IDs (committed)
- `data/labels/` hand labels (committed; contain claim text but no raw transcripts)

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env   # add ANTHROPIC_API_KEY
python scripts/load_data.py
python scripts/explore.py
```
