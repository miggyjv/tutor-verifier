# deployment

```bash
tutor serve                                              # or: uvicorn deployment.app:app --port 8000
docker build -f deployment/Dockerfile -t math-tutor .    # from the repository root
docker compose -f deployment/docker-compose.yml up --build
```

```bash
curl -s localhost:8000/v1/turn -H 'content-type: application/json' -d '{
  "problem": "You have 8 pencils and give away 2. How many are left?",
  "answer_key": "8 - 2 = 6, so 6 pencils are left.",
  "student": "I started with 8 pencils.\nI subtracted 2: 8 - 2 = 5."}'
```

returns the action, the feedback, the student span it points at (`student_step.start`/`end`), the steps, what the
math verdict rests on (`math.backing`) and the turn's model cost. Add `"trace": true` for every stage's decision,
`"policy": "graded-edits"` to let approved rewrites decide the feedback, `"rule": "v1"` for the conservative rule.
Interactive docs at `/docs`.

Settings come from the environment (`.env` with compose): `OPENROUTER_API_KEY` (required), `TUTOR_POLICY`
(`guarded`), `TUTOR_RULE` (`v4`), `TUTOR_PARSER_MODEL`, `TUTOR_MATH_MODEL`, `TUTOR_FIDELITY_BUNDLE`
(`fidelity_verifier/bundle`), `TUTOR_CODE_TAG` (`0`). The image needs no GPU: the fidelity bundle is a small
scikit-learn model plus calls to the same 27B judge. `trusted-edits` is not served.

Version 2 options, off by default until the experiments say which to turn on: `TUTOR_SEGMENTATION`
(`span` | `fine` | `sentences`), `TUTOR_POINT_WORDS=1` (corrections point at the words the judge names),
`TUTOR_REWRITE=1` (27B rewrites, graded only where the fidelity verifier approves), `TUTOR_ENSEMBLE=1` (a raw-text
27B call alongside; a third reading breaks disagreements). `GET /v1/config` shows what is on.
