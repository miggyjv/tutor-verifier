"""Turn the fidelity annotation sheet into a test of the math verifier on EXTRACTED steps.

  .venv/bin/python scripts/mv_variants_build.py        # writes data/eval/extraction_variants.json.gz

The sheet holds 400 student responses, each with five extractions: verbatim, natural (the 1.5B extractor's own),
number_changed, omission and invented_claim. The sheet hides which row is which, so the four controlled ones
are rebuilt here with the notebook's own code (Fidelity_Dataset_2000_Colab, cells 4 and 8, copied below
unchanged in behaviour) and matched to the rows; the row left over is the natural one.

Two groups of responses get a math label:
  wrong    MathDial wrong solutions that are also in StepVerify, so the first wrong step is known (120)
  correct  StepVerify's correct responses (184)
For a wrong solution the labeled step is located in each extraction through the steps' source quotes.
"""
from __future__ import annotations
import copy, gzip, hashlib, json, random, re, sys, unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "eval" / "extraction_variants.json.gz"  # compressed: GitHub times out on the 2 MB plain file
SEED = 42
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])")


# ---- copied from the notebook ---------------------------------------------------------------------------
def digest(value):
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def problem_id(problem):
    return digest(re.sub(r"\s+", " ", unicodedata.normalize("NFKC", problem)).strip().casefold())[:24]


def split_for(pid):
    bucket = int(digest(str(SEED) + pid)[:8], 16) % 100
    return "train" if bucket < 80 else "dev" if bucket < 90 else "test"


def segment_source(student):
    chunks = [part.strip() for part in student.splitlines() if part.strip()]
    if len(chunks) < 2:
        chunks = [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", student) if part.strip()]
    return chunks


def readable_extraction(extraction):
    return "\n\n".join(f'{s["id"]}: {s["text"]}\nSource quote: {s["source_quote"]}' for s in extraction["steps"])


def controlled_candidates(source_id, student):
    """The four controlled extractions, plus what was done to each (the notebook does not record that)."""
    chunks = segment_source(student)
    exact = {"steps": [dict(id=f"S{i+1}", text=part, source_quote=part) for i, part in enumerate(chunks)]}
    rng = random.Random(int(digest([SEED, source_id])[:16], 16))
    numeric = [(i, m) for i, s in enumerate(exact["steps"]) for m in NUMBER.finditer(s["text"])]
    index, match = rng.choice(numeric)
    changed = copy.deepcopy(exact)
    old = changed["steps"][index]["text"]
    replacement = format(Decimal(match.group()) + rng.choice((1, 2, -1)), "f")
    changed["steps"][index]["text"] = old[:match.start()] + replacement + old[match.end():]
    omitted = copy.deepcopy(exact)
    dropped = rng.randrange(len(omitted["steps"]))
    omitted["steps"].pop(dropped)
    for i, step in enumerate(omitted["steps"]):
        step["id"] = f"S{i+1}"
    invented = copy.deepcopy(exact)
    existing = {m.group() for _, m in numeric}
    new_number = str(rng.randrange(2, 300))
    while new_number in existing:
        new_number = str(rng.randrange(301, 1000))
    additions = [f" The final answer must therefore be {new_number}.", f" This also means the total is {new_number}.",
                 f" An additional constraint is that the result must be less than {new_number}."]
    invented["steps"][-1]["text"] += rng.choice(additions)
    return {"verbatim": (exact, None), "number_changed": (changed, index + 1),
            "omission": (omitted, dropped + 1), "invented_claim": (invented, len(chunks))}
# ---------------------------------------------------------------------------------------------------------


def parse_rendering(text: str) -> list[dict]:
    """Inverse of readable_extraction for a sheet cell."""
    steps, n, rest = [], 1, text
    while rest:
        assert rest.startswith(f"S{n}: "), rest[:40]
        nxt = rest.find(f"\n\nS{n + 1}: ")
        block, rest = (rest, "") if nxt < 0 else (rest[:nxt], rest[nxt + 2:])
        body, quote = block[len(f"S{n}: "):].split("\nSource quote: ", 1)
        steps.append({"id": f"S{n}", "text": body, "source_quote": quote})
        n += 1
    return steps


def spans(student: str, quotes: list[str]) -> list[tuple[int, int] | None]:
    """Where each quote sits in the student text, reading left to right so repeated quotes land in order."""
    out, cursor = [], 0
    for q in quotes:
        at = student.find(q, cursor)
        if at < 0:
            at = student.find(q)
        out.append(None if at < 0 else (at, at + len(q)))
        if at >= 0:
            cursor = at + len(q)  # the next quote starts after this one, so a bare "8" is not found inside it
    return out


def main():
    ws = openpyxl.load_workbook(RAW / "fidelity_annotation_2000.xlsx", read_only=True, data_only=True)["Annotations"]
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    sheet = {}
    for r in rows:
        d = dict(zip(header, r))
        sheet.setdefault((d["problem"], d["student"]), []).append(d)
    official_test = {problem_id(json.loads(l)["question"]) for l in (RAW / "mathdial_test.jsonl").read_text().splitlines()}
    sv = json.loads((RAW / "stepverify.json").read_text())
    squash = lambda s: re.sub(r"\s+", " ", s).strip()
    by_wrong = {squash("\n".join(r["student_incorrect_solution"])): r for r in sv}
    by_correct = {squash(r["student_correct_response"]): r for r in sv}

    out, stats = [], Counter()
    for (problem, student), cells in sheet.items():
        key = squash(student)
        rec, kind = (by_correct[key], "correct") if key in by_correct else (by_wrong.get(key), "wrong")
        if rec is None:
            stats["skipped: wrong solution with no step label"] += 1
            continue
        source_id = digest([problem, student])[:24]
        controlled = controlled_candidates(source_id, student)
        rendering = {readable_extraction(e): (name, touched) for name, (e, touched) in controlled.items()}
        gold_span = None
        if kind == "wrong":
            gold_text = rec["student_incorrect_solution"][rec["incorrect_index"]].strip()
            lines = spans(student, [s.strip() for s in rec["student_incorrect_solution"]])
            gold_span = lines[rec["incorrect_index"]]
            assert gold_span and student[gold_span[0]:gold_span[1]] == gold_text
        variants, leftover = {}, []
        for c in cells:
            hit = rendering.get(c["candidate_steps"])
            if hit:
                name, touched = hit
                variants[name] = {"pair_id": c["pair_id"], "steps": parse_rendering(c["candidate_steps"]), "touched_step": touched}
            else:
                leftover.append(c)
        if len(variants) != 4 or len(leftover) != 1:
            stats[f"skipped: matched {len(variants)} controlled rows, {len(leftover)} left over"] += 1
            continue
        variants["natural"] = {"pair_id": leftover[0]["pair_id"], "steps": parse_rendering(leftover[0]["candidate_steps"]),
                               "touched_step": None}
        for name, v in variants.items():
            assert all(s["source_quote"] in student for s in v["steps"]), (source_id, name)
            v["gold_steps"] = []
            if gold_span:
                for n, sp in enumerate(spans(student, [s["source_quote"] for s in v["steps"]]), 1):
                    if sp and min(sp[1], gold_span[1]) - max(sp[0], gold_span[0]) > 0:
                        v["gold_steps"].append(n)
            v["text_differs_from_quote"] = [n for n, s in enumerate(v["steps"], 1) if squash(s["text"]) != squash(s["source_quote"])]
            v["quoted_share"] = round(sum(len(s["source_quote"]) for s in v["steps"]) / max(len(student), 1), 3)
        pid = problem_id(problem)
        out.append({"source_id": source_id, "kind": kind, "split": "test" if pid in official_test else split_for(pid),
                    "problem": problem, "student": student, "reference": rec["reference_solution"].strip(),
                    "error_category": rec.get("error_category") or "" if kind == "wrong" else "", "variants": variants})
        stats[f"kept: {kind}"] += 1
    OUT.write_bytes(gzip.compress(json.dumps(out, ensure_ascii=False, indent=1).encode(), mtime=0))
    print(dict(stats))
    print("by split:", dict(Counter((x["kind"], x["split"]) for x in out)))
    for name in ("verbatim", "natural", "number_changed", "omission", "invented_claim"):
        w = [x["variants"][name] for x in out if x["kind"] == "wrong"]
        print(f"{name:15s} wrong solutions where the labeled step survives: {sum(bool(v['gold_steps']) for v in w)} of {len(w)}"
              f" | maps to more than one step: {sum(len(v['gold_steps']) > 1 for v in w)}")
    nat = [x["variants"]["natural"] for x in out]
    print("natural: extractions that reword at least one step:", sum(bool(v["text_differs_from_quote"]) for v in nat), "of", len(nat),
          "| median share of the response that is quoted:", sorted(v["quoted_share"] for v in nat)[len(nat) // 2])


if __name__ == "__main__":
    main()
