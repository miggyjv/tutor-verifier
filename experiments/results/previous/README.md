# Earlier results (aggregates only)

| folder | what |
|---|---|
| `e2e_pipeline/` | end-to-end runs of the guarded pipeline: rule v1 (`guarded__qwen3.8-27b`), v3 and v4 with the code tag, on StepVerify test, the ProcessBench held-out half and MR-GSM8K test. `rows.csv`: ids, actions, spans; no text |
| `fidelity_v4/` | the first v4 fidelity run: evidence-set ablations, rules, error analysis, label audit |
| `fidelity_v4_fix/` | the twelve combiner / threshold / veto variants on that run's evidence; the shipped bundle is the chosen row |
| `fidelity_legacy_reported_metrics.json` | the earlier fidelity verifiers (LLM classifier through the ranking ensemble) on the same test set |
| `prototype_1p5b_verifiers/`, `prototype_1p5b_controller/` | the fully local 1.5B prototype: two LoRA verifiers and its controller |

The single-call baselines in the e2e READMEs of the original repository ("one 27B call", "Opus, one call") replaced
the math stage on extracted steps, as far as the original records show; `experiments/ablation.py` re-measures single calls on the raw text.
