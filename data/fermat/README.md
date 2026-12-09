# FERMAT

`data/fermat.py` downloads `ai4bharat/FERMAT` (Nath et al., ACL 2025: handwritten solutions with planted mistakes,
grades 7-12) into `data/raw/fermat/` and turns each record into an item: the problem, the answer key (the original,
correct solution), FERMAT's LaTeX transcription of what is written, the handwritten image, and the first wrong line
(found by comparing the written solution with the original line by line).

`config.json` controls what the audit cannot know for certain:
- `fields`: column names, if the automatic detection (see `python -m data.fermat audit`) picks the wrong ones
- `valid_keywords`: words in FERMAT's category fields that mark a harmless change (the valid class)
- `drop_bad_images`: leave out images FERMAT flags for poor quality
- `max`: how many items each split uses (balanced flawed / valid)

Splits are by problem: 40% fidelity training, 20% development, 40% test. The images and records are not committed.
