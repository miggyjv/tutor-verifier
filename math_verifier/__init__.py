"""Answer-key math verifier: a 27B judge read several times, a model-free number check, a SymPy code check, and
the decision rules v1 (answer_key_judge.verify), v3 (v3.verify_v3), v4 (v4.verify_v4) and a single reading
(single.verify_single). llm.complete is the shared model client used by every stage of the tutor."""
