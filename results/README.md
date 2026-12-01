# Notebook results

- `reported_metrics.json` records the later fidelity notebook tables shared in the project conversation.
- `pilot_notebook/` contains aggregate JSON from the uploaded evaluation archive. This is the earlier pilot, with its own thresholds and splits.
- Copy additional notebook results into `results/local/<run-name>/`. Keep `test_metrics.json` or `metrics.json`, comparison tables and predictions together so their thresholds and identifiers stay traceable.

Use `tutor-verifier artifacts --results results` to read the aggregate reports. The controller results from a smoke demo are scripted. The paper's answer-key math results are in the root README. These sources measure different systems or datasets.

For replay against the bundled variant fixture, use a test predictions CSV that includes `pair_id`, the predicted label and the student/candidate text. The ranking notebook exports a leaner CSV. Supply the matching `fidelity_annotation_2000_labeled.csv` with `--annotation-csv` to attach the text by ID and gold label. For the math side, use the `*__v5.jsonl` produced by the repo's `mv_eval.py run sheet_variants`.

The replay output reports matched IDs, text mismatches and cases without an exact cached math input. It scores the same replayable rows for both policies. The ZIP's older five-variant data and the final labeled workbook overlap only partially. Use join counts as the denominator for the replay and keep full-dataset verifier results separate.
