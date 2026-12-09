# Fidelity data

`labels.csv` (committed) has every label with its IDs but no text. Training the fidelity verifier and the
annotation part of the rewrite study also need the extractions themselves, which quote dataset text, so they stay
out of this public repository. Copy them from the Drive folder of the generator run
(`MyDrive/fidelity_realistic_2000_v3/`) into `data/fidelity/raw/`, keeping the layout:

```
data/fidelity/raw/
  exports/fidelity_annotation_2000_labeled.csv     the labeled extractions (pair_id, problem, student, candidate_steps, label, ...)
  prepared/fidelity_pairs.jsonl                    the generator's split for every pair (keeps the 152 test problems fixed)
  generation/*.json                                the generator's stated mechanism per edit (error analysis only)
```

Download the folder from Drive (right-click, Download) and unzip it so that `data/fidelity/raw/exports/` exists.
To retrain without new model calls, also copy `fidelity_verifier_v4/llm_cache/` from the same Drive folder to
`fidelity_verifier/runs/llm_cache/`, and set `TV_FIDELITY_CACHE_DIR=fidelity_verifier/runs/llm_cache` in `.env` so
the annotation rewrite study reuses those judge replies too.

## How the labels were made

400 student responses (200 MathDial wrong solutions, 200 StepVerify correct responses), five extractions each: the
verbatim segmentation and four rewrites in which Qwen2.5-3B-Instruct introduced a plausible parser error (wrong
attachment, wrong entity, lost condition, silent repair of the student's mistake, ...) that a critic pass kept.
The two authors labeled every extraction FAITHFUL, UNFAITHFUL or AMBIGUOUS by hand; an extraction that preserves a
student's mistake is faithful. An AI reviewer's suggestion was copied into the label column whenever it matched
the authors' judgment, so the label and suggestion columns often agree. Held-out test: 760 extractions of 152
problems: 152 verbatim and 608 rewrites (110 faithful, 498 unfaithful); 4 of the unfaithful "rewrites" turn out to be character-identical to the student's text, so the verifier counts 604.

`generate_parser_errors.py` regenerates a pool like this one. It was written for Colab (one cell, T4 GPU, Drive
paths) and is kept for provenance; set its paths before running it elsewhere. It is sampled, so a new pool
gets new pair IDs and needs new labels.
