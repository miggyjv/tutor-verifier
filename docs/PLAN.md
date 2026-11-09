# Project plan: accountable math verifier for AI tutors

CS224V, Fall 2026. Miguel Villanueva and Upamanyu Dass-Vattam. Mentor: Heyu.
Written Nov 3, 2026; decisions from the Nov 6 review folded in (section 14). Revises `HANDOFF-tutor-verifier.md`; section 13 lists what changed from it and why.

## 1. Goal in one paragraph

AI tutors in the TutorMoments-Preview dataset talk to kids about grade 2 to 7 math. We build a checker that reads a tutor's message and says, for every math statement in it, whether it is right, with evidence a person can audit: the quoted words, the computation, and what would have made it right. The checker sits downstream of the tutor. It never generates tutor output and never runs a live tutor. OfficeHours is out of scope entirely.

## 2. What we are claiming

The claim is **accountability**, not raw error detection.

A plain LLM prompt ("list the math errors") will catch most errors in elementary math. We expect to tie it on that score, and the write-up says so up front. What the prompt cannot give, and our design can, is:

- **Grounded.** Every verdict points at a quoted span. No span, no claim.
- **Consistent.** Reword the tutor's sentence without changing the math and the verdict does not change.
- **Faithful.** Fix the exact claim we flagged and the verdict flips. Change something we did not cite and it does not.
- **Honest about limits.** When the problem is not recoverable from context, the output is "unresolved, missing X", not a guess.

These four are the headline numbers. Detection precision and recall are reported but are not the story.

## 3. System design

Three stages. The LLM translates; the solver decides. The LLM's own arithmetic is never a verdict.

**Stage 1, extraction (LLM).** Input: the conversation context plus one tutor turn. Output: a list of atomic claims in a fixed JSON schema. Each claim has the quoted span, a type (given, step, conclusion), and a formal expression over named quantities. The LLM also maintains a **board state**: the problem being worked, its givens, and every quantity established so far, updated as the conversation proceeds. Every entry in the board state carries a source tag: `tutor_said`, `student_said`, or `enrichment` (a Gemini-written whiteboard description). A claim that references a quantity not on the board is unresolved. Endorsements of a student's answer ("yes, 12 is right") are claims equal to the student's statement. Method claims ("you need to multiply here") are extracted and tagged `method` but not checked in v1.

**Stage 1b, resolution (LLM, part of the core from week 1).** Every claim whose meaning depends on something the context does not establish is marked `unresolved` with the missing fact named ("the student's number is not in the transcript", "'that one' has two possible referents"). When a sentence has two readings, both are kept as hypotheses and the context is checked for anything that separates them. If nothing does, the claim is unresolved. This is the SHELDON idea in its simplest form. The full hypothesis-search version is a stretch; the marker and the two-reading rule are not.

**Stage 2, checking (SymPy, no LLM).** Each formalized claim is evaluated: correct, incorrect, follows-from-earlier-error, or undetermined. A step that is wrong only because an earlier step was wrong gets the third status, so a tutor who slips once and computes consistently from the slip is charged with one error. Claims the extractor tags as approximate ("about 0.33") are checked to the precision the tutor stated. Chains are checked step by step: does claim k follow from the givens plus claims 1 to k-1. Z3 is deferred. Nothing in this math needs an SMT solver until a specific case proves otherwise.

**Stage 3, rationale (deterministic, no LLM).** For an incorrect claim: the computed correct value, the earlier claim it depended on, and the pivotal condition ("had the tutor carried the 1, the sum is 42"). For an undetermined claim: the missing fact. Every line cites its span.

Shared documents, written jointly before either side codes:
- `docs/claim-schema.md`: the claim JSON, the unresolved marker, the given/step/conclusion tags. Upamanyu's hand-written reasoning traces use this exact format and become the parser's first labeled examples.
- `docs/rubric.md`: what counts as a claim, the error taxonomy for injection, when to mark unresolved. This is also the hand-labeling guideline.

## 4. Data

`allenai/tutormoments-preview` on Hugging Face. We use three subsets, joined on `transcript_id`:

- `benchmark_520`: 7,280 AI replays (520 moments x 7 models x 2 prompts), 3 tutor turns each. The main corpus.
- `moments`: the 520 contexts that precede each replay.
- `transcripts`: 462 human sessions. Noisy, real slips. The hard set.

Rules: data involves minors. Keep it local, gitignore the cache, never redistribute records, never attempt re-identification. The Ai2 responsible-use guidelines (checked Nov 5) place no restriction on third-party API processing or on publishing per-model results; residual PII may reach the API, which the write-up notes.

**Hold-out, fixed on day one.** Split the 520 moments by ID into a dev slice (about 120) and a test slice (about 400). Prompts and schema are tuned on dev only. Every reported number comes from test. Write the split to a file and commit it.

**Context handling.** A moment's context runs 250 to 300 items with whiteboard descriptions folded in as bracketed text. The verifier scans the full context for the latest `[PROBLEM_CHANGE ...]` marker and enrichment text to build the board state, then uses the recent turns for claims. The unit of verification is one tutor turn with everything before it as context. The labeled set uses the first generated tutor turn of each replay and the `plain` prompt variant only; the automated sweep covers all three turns and both prompt variants.

## 5. First measurement: can the problem be recovered?

Before building anything else, answer this on 100 random replays: for what fraction of tutor turns can a reader recover the actual problem being worked on from the context plus enrichments? Bucket as: stated explicitly in text, inferable from enrichments, not recoverable.

This number decides the project's shape. If most turns are recoverable, proceed as planned. If not, we restrict the main evaluation to recoverable turns and report coverage as a first-class result ("the verifier could formalize N percent of claims; here is what it does on those and how it abstains on the rest").

## 6. The labeled evaluation set

The dataset has no correctness labels. We build about 350 labeled cases from three sources.

**Source 1, synthetic errors (150 to 200 cases).** Hand-pick about 60 tutor turns from the test slice, spread across the 7 models, that both people confirm are mathematically correct by reading them. Do not use the verifier to pick the pool; that would drop every turn the parser already fails on and inflate recall. For each turn, inject errors of known type: wrong arithmetic result, sign error, wrong operation, off-by-one, wrong fraction simplification, correct conclusion from a wrong intermediate step, wrong conclusion from correct steps. Record the injected claim and its correct value. Numeric swaps are done programmatically; the structural types (wrong conclusion from correct steps, correct conclusion from a wrong step) are LLM rewrites, and every case is hand-checked. The structural types are at least a third of the set.

**Source 2, natural AI errors (whatever we find).** Run the verifier over a stratified sample of 700 replays (100 per model) from the test slice, not all 7,280. Hand-label every flagged turn as true error, false alarm, or unresolvable. Also hand-check 100 turns the verifier passed, looking for misses. Expand to the full 7,280 only if API cost and time allow after Nov 23.

**Source 3, human tutor turns (50 cases, grows to 100 if labeling is ahead).** Sample tutor turns from `transcripts` that contain a digit or a number word. Hand-label. The right verdict on garbled input is undetermined. This set measures abstention.

Both people label. A 20 percent sample gets a second pass; report agreement. Labeling guidelines (`docs/rubric.md`) are final before labeling starts.

## 7. Baselines (Upamanyu)

Two, both run on exactly the cases the verifier runs on, same model, same context:

1. **Zero-shot.** One call: "list every mathematical error in this tutor turn with an explanation." No examples, no reasoning instruction. This is what a product would ship today.
2. **Chain-of-thought.** Same prompt, told to work through the math step by step before listing errors. This is the honest opponent; beating only the zero-shot version would not convince anyone.

Neither baseline produces structured claims. Whether a baseline "found" an error is judged by a human reading its output against the label, using a rule written into the rubric (the explanation must name the wrong value, the correct value, or quote the span). No LLM judge anywhere in the evaluation.

## 8. Metrics

Headline (where the architecture should win):
- **Consistency.** For 100 test turns, generate 3 paraphrases each with Claude Haiku (a different model from the verifier's), hand-confirm the math is unchanged, run all systems. Report the rate at which verdicts agree across paraphrases.
- **Counterfactual faithfulness.** For every claim the verifier flags, programmatically fix the value and rerun: the verdict must flip. Separately, perturb a number the verifier did not cite: the verdict must not change. Report both rates. Run on the synthetic set for every system including the baselines: the injected error is known, so applying the fix or perturbing an uncited number is mechanical and the baseline's output is judged by the same human rule.
- **Abstention.** On the human hard set: rate of undetermined on garbled claims versus rate of confident wrong verdicts.
- **Coverage.** Fraction of claims the verifier could formalize at all.

Secondary:
- Per-claim accuracy and per-turn precision and recall against labels, verifier versus both baselines.
- Per-model breakdown of natural error rate (a finding in itself; see open decision 3).
- Cost and latency per turn.

## 9. Milestones

| Due | Miguel | Upamanyu | Joint |
|---|---|---|---|
| Nov 9 | Repo, venv, data loaded and cached. Exploration script. Problem-recoverability measurement (section 5). Extraction plus resolution working on 20 dev replays, hand-checked. Unresolved marker in from the start. | Survey of tutor turns: how often they state numbers, what claim types appear. 20 hand-written traces in the schema format. | `docs/claim-schema.md` and `docs/rubric.md` drafted. Dev/test split committed. |
| Nov 16 | SymPy checker with chain checking. Unit tests. Supported operations and limits documented. Injection tool working. | Both baselines running on the 20 dev replays. Output-matching rule for scoring baseline free text. | Clean pool of 60 turns hand-confirmed. Rubric final. |
| Nov 23 | Rationale generator. Pipeline end to end. Paraphrase and counterfactual tooling. Known failure modes listed with examples. | Baselines run on the full labeled set. | Labeled set complete: synthetic, natural flags from the 700-replay sample, human hard set. Second-pass agreement computed. |
| Nov 30 | Held-out run on test. Metrics table. | Baseline numbers in the same table. | Report draft, slides. |
| Dec 4 | | | Presentation. |

Progress doc updated every Monday by noon.

## 10. Risks and what we do about them

- **Verifier ties the baselines on detection.** Expected. The write-up leads with the headline metrics. Decide this now so Nov 30 is not read as a failure.
- **Problem not recoverable for most turns.** Measured in week 1. If low, restrict and report coverage.
- **Labeling slips.** The 700-replay sample and the shrinkable human set are the release valves. Synthetic cases come first because their labels are free.
- **Extraction is the real failure point.** Hand-check every output on the 20 dev replays before scaling. Every failure mode goes in the Nov 23 list.
- **API cost.** About 2,100 tutor turns in the sample, two LLM calls each, plus paraphrases and baselines. Budget it once the model is chosen.
- **Z3 eats a week.** Deferred until a real claim needs it.

## 11. Open decisions for Miguel

1. Whether to contact the Ai2 authors before publishing per-model error rates. Miguel is in touch with Stanford SCALE and will decide later.
2. API budget: Sonnet 5.5 for now; revisit if cost is a problem after the 20-replay dev run.

## 12. Stretch, only if section 8 has numbers by week 8

Full SHELDON hypothesis search for ambiguous claims. Pedagogical conformance (the paper's own scorer made accountable) is a different project and stays out.

## 13. What changed from the handoff and why

| Change | Why |
|---|---|
| Thesis stated as accountability, with detection accuracy demoted to secondary | Strong models on elementary math make few errors; a prompt will tie us on detection. Say so first. |
| Synthetic clean pool picked by hand, not by the verifier | Verifier-selected pool drops every turn the parser fails on and inflates recall. |
| Problem-recoverability measurement added as week 1 work | Extraction, not solving, is where this breaks. Need the number before designing around it. |
| Z3 deferred; SymPy only | No grade 2 to 7 claim needs an SMT solver. Avoid spending a week on optics. |
| Chain-of-thought baseline added | Zero-shot alone is a strawman. |
| Full 7,280 sweep replaced by 700-replay stratified sample | Nov 23 was overloaded; 22,000 turns of LLM calls plus three hand-labeled sets does not fit. |
| Unresolved marker and two-reading rule moved into the core | The course rule requires more than a prompted LLM; abstention is part of that argument and should not be a stretch goal. |
| Coverage added as a reported metric | Abstention only means something next to how much the tool could handle. |
| Dev/test split fixed on day one | Prevents tuning on reported cases. |
| Privacy check on API use added to week 1 | Data involves minors; confirm before sending anything out. |

## 14. Decisions from the Nov 6 review

| Decision | Choice |
|---|---|
| Thesis | Accountability. Tying the baselines on detection is expected; say so to Heyu. |
| LLM | Claude Sonnet 5.5 for extraction, board state, and both baselines. Haiku for paraphrases. Opus only if Sonnet's extraction fails on the dev set. |
| Unit of verification | One tutor turn at a time, all prior turns as context. |
| Context | Full context for the board state, recent turns for claims. |
| Labeled set | First generated turn, `plain` variant only. Sweep: all turns, both variants. |
| Claims | Numeric and algebraic. Endorsements of student answers count. Method claims extracted, tagged, not checked. |
| Statuses | correct, incorrect, follows-from-earlier-error, unresolved. |
| Approximations | Checked to stated precision when tagged approximate. |
| Board state | Structured table of problem, givens, and established quantities, with source tags (`tutor_said`, `student_said`, `enrichment`). Miguel's "synthetic whiteboard" idea in text form. |
| Z3 | Not used unless a claim needs it. |
| Injection | Programmatic numeric swaps; LLM rewrites for structural types; all hand-checked. |
| Baseline judging | Human, by a written rule. No LLM judge. |
| Faithfulness | Synthetic set, all systems. |
| Human hard set | 50 turns, grows to 100 if ahead. |
| Repo | One private GitHub repo, both push to main. |
| Write-up | Overleaf, LaTeX, from day one. |
| Nov 9 | Start now. Docs and exploration first (Upamanyu is blocked on them), extraction best-effort by Sunday, done by the Tuesday meeting. |

## References

- Zhou et al. Accountable AI with Grounded, Faithful, Consistent, Actionable Rationale (VERDICT). EMNLP 2026. arXiv:2609.03366.
- Joshi, Shethia, Lam. Sheldon: Reasoning through Dual Search over Hypotheses and Observation Spaces. Submitted 2026.
- Ai2. TutorMoments-Preview: When Help is Unhelpful. 2026. tutormoments.allen.ai.
- Macina et al. MathTutorBench. EMNLP 2025.
- Yang et al. MMTutorBench. ACL 2026. arXiv:2510.23477.
- Turpin et al. Language Models Don't Always Say What They Think. NeurIPS 2023.
- Meurer et al. SymPy. PeerJ CS 2017.

## 15. Nov 8 pivot: bank problems and generated solutions

The main evaluation data is no longer TutorMoments (section 4) but 200 problems from MATH and U-MATH with
LLM-written, final-answer-labeled solutions and planted single-step errors. Sections 1–3 (goal, claim,
system design) stand; the input to stage 1 is a problem plus a written solution. Section 4's data and
sections 5–6's samples become the appendix. Full description, reasons and the pilot: `docs/dataset.md`.
