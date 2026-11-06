# Handoff: Accountable math-correctness verifier for AI tutors on TutorMoments

You are starting a fresh session on a CS224V (Stanford, Fall 2026) course project. Read this whole file before doing anything. It replaces all prior context.

## Who and what

- Project owner: Miguel Villanueva (miggyjv@stanford.edu). Partner: Upamanyu Dass-Vattam (udvattam@stanford.edu).
- Course: CS224V (Monica Lam's lab). Assigned course mentor: **Heyu** (heyu@stanford.edu), weekly meetings. Cyrus Zhou (zikai@stanford.edu) wrote VERDICT and is a resource for the formalization design. Separate capstone mentor: Prof. Susanna Loeb (Stanford GSE, SCALE), whose group uses TutorMoments and is waiting on a whiteboard-modality release (contact: Julian Bernado).
- Progress doc with weekly milestones (update it every Monday by noon): https://docs.google.com/document/d/1wf6-SVM1JtDQBoqi-7hekCZmMmT2QE58alYm_EYQ2V4/edit
- Proposal slides: https://docs.google.com/presentation/d/1H2b08som7189yuKizDllu-UopSTD_2qo50CEy5kR-58/edit
- Working directory: `/Users/miguelvillanueva/Desktop/CS224V`. No git repo yet. Create one for this project.
- Course rule that governs everything: the project must use state-of-the-art agent techniques and "cannot be built with vanilla LLMs by simply prompting them with the problem statement." An LLM asked "is this math right?" is not an acceptable deliverable.

## The scope change (important)

The original proposal was an accountable step-checker for OfficeHours, Miguel's iPad tutoring app, over multimodal input (handwritten ink, voice, text). **That scope is cut.** Do not touch the OfficeHours repos (`~/Desktop/office-hours-rework`, `~/Desktop/office-hours-backend`) and do not design around ink, recognition, or voice.

The new scope: **build a verifier that checks the mathematical correctness of what an AI tutor says, developed and evaluated on the TutorMoments-Preview dataset.** Text-only. The verifier takes a tutoring transcript context plus a tutor's turns, and produces an accountable verdict on every mathematical claim the tutor makes: its reasoning steps and its conclusions.

The verifier judges **math**, not teaching style. Whether the tutor chose a good pedagogical move is out of scope (see "Stretch" at the end).

## What stays from the original proposal

The research question and the technique. The question: can a tutor's judgments be made **verifiable, consistent, faithful, and actionable** by separating language understanding from the decision? The technique is the VERDICT architecture from Lam's lab (arXiv:2609.03366): an LLM translates unstructured text into a formal representation, a solver makes the decision, and the output carries the evidence, the assumptions, and the pivotal condition that would flip the result. Secondary technique, SHELDON (Joshi, Shethia, Lam, submitted 2026): maintain competing hypotheses and pick the observation that best separates them; here it applies to deciding what an ambiguous tutor statement meant before checking it.

## The dataset: allenai/tutormoments-preview

- Hugging Face: https://huggingface.co/datasets/allenai/tutormoments-preview (CC BY 4.0, research use, Ai2 responsible-use guidelines).
- Paper: "TutorMoments-Preview" / "When Help is Unhelpful: Evaluating AI Tutors for Productive Struggle", Ai2, 2026. PDF: https://tutormoments.allen.ai/static/paper/tutormoments-preview.pdf. Extract its text with pdftotext.
- Code: https://github.com/allenai/tutormoments (Python 3.11+, `pip install -e .`). We do not need to run their benchmark; the repo is useful for the prompts under `src/tutormoments/prompts/` and the JSON schemas.
- Data involves minors (grades 2 to 7). De-identified with surrogates, residual PII possible. Never redistribute records, never attempt re-identification, keep the data local, gitignore the cache.

What it is: 462 real one-on-one K-12 math tutoring sessions (text transcripts of audio, plus "enrichments" that describe whiteboard activity in text), from one US tutoring provider. Math is grades 2 to 7: arithmetic, fractions, decimals, long division, early algebra, word problems. Teachers marked **key moments** (points where a tutor should scaffold or push for rigor) and the paper replays 520 of those moments with 7 LLM tutors to study teaching behavior. **None of the annotations concern whether the math is correct.** That is the gap we fill.

Subsets (all one `train` split, join key `transcript_id`):

| Subset | Rows | One row is | Use for us |
|---|---|---|---|
| `transcripts` | 462 | A full human session: `turns[]` (turn_number, role, text, timestamps), `session` metadata, `enrichments[]` | Human tutor turns with real slips and ASR noise: the hard cases |
| `moments` | 520 | A frozen key moment: `context[]` (transcript up to the cut), `dimension`, `student.trait`, `provenance` | The context that precedes each AI replay |
| `benchmark_520` | 7,280 | One AI-tutor replay: 520 moments x 7 models x 2 prompts. `exchange.generated_turns[]` holds 3 tutor turns and 2 synthetic-student turns | The main corpus of AI tutor math claims |
| `ground_truth` | 207 | A session's teacher-labeled key moments | Not needed for math verification |
| `annotations` | 1,584 | One teacher's annotation pass | Not needed |
| `action_taxonomy` | 51,246 | Model-labeled tutor actions A to M | Not needed |

Why this dataset despite the missing labels: it supplies thousands of tutor turns with full preceding context, from seven different models and from humans, on math simple enough that a solver can check nearly every claim. The tutor models in the replays are named in `tutor_model`, so results can be broken out per model.

## What the verifier is

Input: the conversation context (the problem being worked on and prior turns) plus one or more tutor turns.

Output: for every mathematical claim in the tutor turns, a verdict with evidence.

Pipeline, following VERDICT:

1. **Claim extraction (LLM).** Read the tutor turns and emit a list of atomic mathematical claims, each with the quoted span it came from. A claim is anything checkable: "3 times 4 is 12", "so x equals 5", "you need a common denominator here, which is 12", "the remainder is 2". The LLM also pulls the problem statement and any givens from the context. Anything stated in words gets translated to an expression. Claims that cannot be pinned to a quote do not exist.
2. **Formalization (LLM).** Each claim becomes a formal object: an equation, inequality, or relation over the problem's quantities, in a fixed schema. Where a claim depends on something the context does not establish (what number the student actually wrote, what the problem's givens are, a referent like "that one"), the claim is marked **unresolved** with the missing fact named. Never guess. This is where SHELDON applies: when a statement has two readings, keep both as hypotheses, and ask whether the context can discriminate; if not, unresolved.
3. **Checking (solver, no LLM).** SymPy evaluates arithmetic and algebraic claims. Z3 handles claims with conditions or cases (divisibility, inequalities, "if the denominator is zero"). Every claim gets correct, incorrect, or undetermined. Chains of reasoning are checked step by step: does claim k follow from the givens plus prior claims.
4. **Rationale (deterministic).** For an incorrect claim: the computed correct value, the earlier claim it depends on, and the pivotal condition ("had the tutor carried the 1, the sum is 42"). For an undetermined claim: the missing fact. Every item cites its span.

The LLM translates and the solver decides. The LLM's own arithmetic is never used as a verdict.

## Building the evaluation set (this is real work; it must be done by Nov 23)

The dataset has no correctness labels, so we make them. Three sources, combined:

1. **Synthetic errors (primary, free labels).** Take tutor turns from `benchmark_520` that the verifier marks fully correct and a human spot-check confirms. Inject one error per turn with a known type: wrong arithmetic result, sign error, wrong operation, off-by-one in a count, wrong fraction simplification, a correct conclusion stated from a wrong intermediate step, and a wrong conclusion from correct steps. Record the injected claim and its correct value. Target 150 to 200 cases across error types and across the 7 tutor models.
2. **Natural AI errors (small, hand-labeled).** Run the verifier over all 7,280 replays, collect every turn it flags, and hand-label those flags: true error, false alarm, or unresolvable. Expect few true errors; each one is valuable. Also sample 100 turns the verifier passed and hand-check them for misses.
3. **Human tutor turns (hard set).** Sample 100 math-bearing turns from `transcripts`. These have ASR noise and real slips. Hand-label. This set measures abstention: the right answer on garbled input is undetermined, not a guess.

Hand labeling is done by Miguel and Upamanyu, with a second pass on a 20 percent sample to report agreement. Write the labeling guidelines down before labeling.

## Division of labor and the shared schema

- **Miguel (this session's user):** the verifier (extraction, formalization, solver checker, rationale) and the synthetic error injection tool.
- **Upamanyu:** the zero-shot baseline and the reasoning trace.
  - *Zero-shot baseline* means: one LLM call given the context and a tutor turn, prompted to list every mathematical error with an explanation, no examples, no tuning. It runs on exactly the cases the verifier runs on. Note that `benchmark_520` already contains seven models' zero-shot *tutor* outputs; we do not regenerate those. Upamanyu's first task is to survey them: how often tutor turns state numbers, what kinds of claims appear, where errors show up.
  - *Reasoning trace* means: a tutor turn rewritten as an ordered list of atomic mathematical claims, each with its quoted span and tagged as given, step, or conclusion. Not token by token. This is the same unit the verifier's parser emits, so the trace format and the parser's output schema are **one document**, `docs/claim-schema.md`, written jointly before either side codes. Upamanyu's hand-written traces on a sample become the parser's first labeled examples.
- **Both:** the rubric, which is the labeling guideline: what counts as a claim, the error taxonomy for injection, and when to mark unresolved. Lives in `docs/rubric.md`.

## Milestones (from the progress doc; already committed to the mentor)

| Due | Milestone |
|---|---|
| Nov 2 (done) | Dataset selected (TutorMoments). Zero-shot LLM runs explored. |
| Nov 9 | Formal parser built. Structured derivations for a representative subset. Examples of correct and failed conversions. |
| Nov 16 | Solver-based checker. Documented supported operations and limitations. Unit tests and comparison against ground truth. |
| Nov 23 | Rationale generator. Whole pipeline end to end. Example set: original turn, formal representation, verdict, explanation. Known failure modes listed. |
| Nov 30 | Run on held-out evaluation set. Metrics, report, presentation. SHELDON only if time. |
| Dec 4 | Presentation. |

The labeled evaluation set has to exist by Nov 23 for the Nov 30 run to happen. Start the injection tool in the Nov 9 week in parallel with the parser.

## Evaluation plan

- **Baseline:** one LLM call given the same context and tutor turns, asked to list the tutor's mathematical errors with explanations. This is what a tutoring product would do today. Upamanyu owns it.
- **Metrics, verifier vs baseline, on the same cases:**
  - Per-claim accuracy and per-turn error detection (precision, recall) against the labels.
  - Consistency: rephrase a tutor turn without changing its math; the verdicts must match.
  - Counterfactual faithfulness: fix the claim the verifier called wrong and the verdict must flip; alter a claim it did not cite and the verdict must not change.
  - Abstention: on the human-transcript hard set, rate of undetermined on garbled claims vs rate of confident wrong verdicts.
  - Per-model breakdown: which tutor models produce the most natural errors (a finding in itself).
  - Cost and latency per turn.
- Hold out: tune prompts and the formal schema on one slice of moments, report on a disjoint slice. Never tune on the reported cases.
- Deliverables: the verifier, the labeled set with guidelines, a results table, and a short paper-style write-up by week 10.

## First steps for this session

1. `git init` a project under `/Users/miguelvillanueva/Desktop/CS224V/tutor-verifier`. Python 3.11, venv, pin `datasets`, `sympy`, `z3-solver`, `anthropic`, `pytest`.
2. Load `moments`, `benchmark_520`, and `transcripts` with `datasets.load_dataset("allenai/tutormoments-preview", "<subset>")`. Cache locally, gitignore it.
3. Exploration script: print 5 replays with context, the tutor turns, and `tutor_model`; print 5 human-transcript segments with math in them. Confirm field names against the bundled JSON schemas; the names above came from the dataset card and may drift.
4. Write `docs/claim-schema.md` (the claim representation, the unresolved marker, the given/step/conclusion tags) and `docs/rubric.md` (what counts as a claim, the error taxonomy for injection, when to mark unresolved). Both are shared with Upamanyu; review with Miguel before coding.
5. Build extraction, formalization, and the SymPy checker on 20 replays. Hand-check every output with Miguel.
6. Then the injection tool, then the baseline, then the full comparison.

## Open decisions for Miguel (ask, do not assume)

- Which LLM and API key for extraction and formalization, and whether the baseline uses the same model. The paper used Claude Opus; confirm what the course provides.
- Whether word-problem setup claims ("you need to multiply here") count as checkable claims or only numeric and algebraic claims. Recommend starting numeric and algebraic only.
- Whether to contact the Ai2 authors (Lucy Li, Kyle Lo, Ryan Knight, on the dataset card) before publishing error rates per tutor model.

## Stretch, only if the above has numbers by week 8

Pedagogical conformance: an accountable version of the paper's own scorer (typed action trace with quoted spans, a fixed rule layer mapping to scaffold / rigor / over-scaffold). The dataset has gold labels for this, so evaluation is cheap, but it is a different project and must not displace the math verifier.

## References to cite

- Zhou, Jin, Xu, Wang, Chao, Lam. Accountable AI with Grounded, Faithful, Consistent, Actionable Rationale: A Case Study in Clinical Trial Matching with VERDICT. EMNLP 2026. arXiv:2609.03366.
- Joshi, Shethia, Lam. Sheldon: Reasoning through Dual Search over Hypotheses and Observation Spaces. Submitted, 2026.
- Ai2. TutorMoments-Preview: When Help is Unhelpful: Evaluating AI Tutors for Productive Struggle. 2026. tutormoments.allen.ai.
- Macina, Sachan, et al. MathTutorBench. EMNLP 2025.
- Yang, Jiang, et al. MMTutorBench. ACL 2026. arXiv:2510.23477.
- Turpin, Michael, Perez, Bowman. Language Models Don't Always Say What They Think. NeurIPS 2023.
- Meurer et al. SymPy: Symbolic Computing in Python. PeerJ CS 2017.
- de Moura, Bjørner. Z3: An Efficient SMT Solver. TACAS 2008.
