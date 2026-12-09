# extractor

`extraction.py` asks a hosted parser (default `qwen/qwen3.5-9b`, temperature 0) for the student's steps and never
trusts the reply as-is.

- **Span prompt** (`SPAN_SYSTEM`, used by the `guarded` default): each step is only a `source_quote` copied from the
  response.
- **Edit prompt** (`EDIT_SYSTEM`, used by `verified-edits`, `graded-edits`, `trusted-edits`): a step may also carry
  reworded `text` that "must preserve every claim, condition, conclusion and mistake".
- **`validate()`** accepts a reply only if the quotes form a complete, ordered partition of the response: no skipped
  text, no reordering, no quote ending inside a word or number, at most 40 steps. Each step gets character offsets,
  so a correction can highlight exactly what the student wrote. Bare strings are accepted as quotes.
- **`sentence_split()`** is the fallback when a reply does not validate: line breaks and sentence ends, so a
  correction still points at a sentence rather than at a whole paragraph.
- **`source_steps()`** replaces every rewrite by its quote; **`is_verbatim()`** says whether any step was reworded.

Nothing here is trained. How often the parser's rewrites change the tutor's answer is measured in
`experiments/rewrites.py` (the "natural" rewrites).
