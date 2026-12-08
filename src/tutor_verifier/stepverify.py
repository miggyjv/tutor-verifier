"""StepVerify (Daheim et al. 2024) as a test bed for the math verifier.

One item = one student solution already split into steps, plus the problem and the dataset's reference
solution (the "answer key"). `first_error` is the 0-based index of the first wrong step, or None when the
solution is correct. Wrong solutions come from `student_incorrect_solution` (steps and label are the
dataset's own). Correct solutions come from `student_correct_response`, split into sentences here.

Caveats that belong next to any number computed from this file:
  - every "student" text was written by GPT-3.5, not by a child;
  - only the FIRST wrong step is labeled, so steps after it have no label;
  - the correct responses are close paraphrases of the reference, so the correct class is easier than
    real correct student work would be.

The raw files are not in git (data/raw/ is ignored). Put them there by hand:
  stepverify.json          Hugging Face eth-nlped/stepverify, revision c80445dd
  processbench_gsm8k.json  Hugging Face Qwen/ProcessBench, gsm8k split, revision 3bdcd537
  gsm8k_test.json          Hugging Face openai/gsm8k, config main, test split, as a JSON list of rows

Problems that also appear in the fidelity annotation sheet are kept out of every split here, so the
sheet's test rows stay untouched for the end-to-end run (data/splits/fidelity_sheet_problems.json).
"""
from __future__ import annotations
import gzip, hashlib, json, random, re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "stepverify.json"
SHEET = ROOT / "data" / "splits" / "fidelity_sheet_problems.json"
SPLITS = ROOT / "data" / "splits" / "stepverify_math.json"
SEED = 224
SHARES = (("tune", 0.20), ("calibrate", 0.40), ("test", 0.40))


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def problem_key(problem: str) -> str:
    return hashlib.sha1(norm(problem).encode()).hexdigest()


def skeleton(problem: str) -> str:
    """Problem text with numbers and names blurred, to catch near-duplicate problems."""
    return re.sub(r"\d[\d,.]*", "#", norm(problem))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"$])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def build_splits() -> dict:
    """Assign whole problems to tune / calibrate / test. Deterministic; writes SPLITS."""
    raw = json.loads(RAW.read_text())
    sheet = set(json.loads(SHEET.read_text())["sha1"])
    keys = sorted({problem_key(r["problem"]) for r in raw})
    free = [k for k in keys if k not in sheet]
    # a problem whose blurred text matches a sheet problem or another free problem travels with its twin
    skel = {}
    for r in raw:
        skel.setdefault(skeleton(r["problem"]), set()).add(problem_key(r["problem"]))
    sheet_twins = {k for ks in skel.values() if ks & sheet for k in ks} - sheet
    free = [k for k in free if k not in sheet_twins]
    group_of = {}
    for ks in skel.values():
        g = min(ks)
        for k in ks:
            group_of[k] = g
    groups = sorted({group_of[k] for k in free})
    random.Random(SEED).shuffle(groups)
    out, start = {}, 0
    for i, (name, share) in enumerate(SHARES):
        end = len(groups) if i == len(SHARES) - 1 else start + round(share * len(groups))
        chosen = set(groups[start:end])
        out[name] = sorted(k for k in free if group_of[k] in chosen)
        start = end
    out["_meta"] = {"seed": SEED, "problems_total": len(keys), "in_fidelity_sheet": len(sheet & set(keys)),
                    "dropped_as_near_duplicate_of_sheet": len(sheet_twins),
                    "note": "values are sha1 of the normalized problem text; split is by problem"}
    SPLITS.write_text(json.dumps(out, indent=0))
    return out


def clean_gsm8k_key(answer: str) -> str:
    """GSM8K's answer in the same shape as the StepVerify keys: no <<a*b=c>> marks, bare final number last."""
    return re.sub(r"####\s*", " ", re.sub(r"<<[^>]*>>", "", answer)).strip()


def load_processbench() -> list[dict]:
    """ProcessBench's GSM8K part (Zheng et al. 2024): solutions written by other models, each already split into
    steps, with the first wrong step labeled by people. The answer key is GSM8K's own solution. Unlike
    StepVerify's correct responses, the correct solutions here were written without sight of the key, so they
    test whether a valid solution that follows a different route gets flagged. Problems that also occur in
    StepVerify are left out, because the prompt was written while looking at StepVerify's tune split."""
    raw = json.loads((ROOT / "data" / "raw" / "processbench_gsm8k.json").read_text())
    keys = {norm(r["question"]): r["answer"] for r in json.loads((ROOT / "data" / "raw" / "gsm8k_test.json").read_text())}
    seen = {norm(r["problem"]) for r in json.loads(RAW.read_text())}
    items = []
    for r in raw:
        q = norm(r["problem"])
        if q in seen:
            continue
        wrong = r["label"] != -1
        items.append({"id": f"pb-{r['id']}-{'wrong' if wrong else 'correct'}", "kind": "wrong" if wrong else "correct",
                      "problem": r["problem"].strip(), "reference": clean_gsm8k_key(keys[q]), "problem_key": problem_key(q),
                      "steps": [s.strip() for s in r["steps"]], "first_error": r["label"] if wrong else None,
                      "error_category": "", "generator": r["generator"]})
    return items


def load_mr_gsm8k() -> list[dict]:
    """MR-GSM8K (Zeng et al. 2024, Apache-2.0), the plain GSM8K questions only: model-written solutions with the
    first wrong step labeled by people. Used as a test set no rule here was developed on, so problems that also
    occur in StepVerify or in ProcessBench are left out. data/raw/mr_gsm8k_test.csv is test.csv from
    huggingface.co/datasets/Randolphzeng/Mr-GSM8K.

    Each solution is stored as "Step n: ..." lines with GSM8K's <<a*b=c>> marks, then a "#### N" line and usually
    "The answer is: N". Here the prefixes and marks are removed and the last lines become one "The answer is: N"
    step, so the text reads like a student's."""
    import ast, csv
    csv.field_size_limit(10 ** 9)
    seen = {norm(r["problem"]) for r in json.loads(RAW.read_text())}
    seen |= {norm(r["problem"]) for r in json.loads((ROOT / "data" / "raw" / "processbench_gsm8k.json").read_text())}
    items = []
    with open(ROOT / "data" / "raw" / "mr_gsm8k_test.csv", newline="") as f:
        for r in csv.DictReader(f):
            q = norm(r["question"])
            if r["question_type"] != "original" or q in seen:
                continue
            raw = [re.sub(r"<<[^>]*>>", "", re.sub(r"^\s*Step \d+:\s*", "", x)).strip()
                   for x in ast.literal_eval(r["model_output_steps"])]
            cut = next((i for i, x in enumerate(raw) if x.startswith("####")), len(raw))
            tail = raw[cut:]
            last = tail[-1] if tail and not tail[-1].startswith("####") else \
                ("The answer is: " + tail[0].lstrip("# ").strip()) if tail else None
            steps = [x for x in raw[:cut] if x] + ([last] if last else [])
            wrong = r["model_output_solution_correctness"] == "wrong"
            first = min(int(float(r["model_output_solution_first_error_step"])) - 1, len(steps) - 1) if wrong else None
            items.append({"id": f"mr-{r['uuid']}-{'wrong' if wrong else 'correct'}", "kind": "wrong" if wrong else "correct",
                          "problem": r["question"].strip(), "reference": clean_gsm8k_key(r["ground_truth_solution"]),
                          "problem_key": problem_key(q), "steps": steps, "first_error": first, "error_category": ""})
    return items


VARIANT_KINDS = ("verbatim", "natural", "number_changed", "omission", "invented_claim")


def load_sheet_variants() -> list[dict]:
    """Every extraction in the fidelity sheet that has a math label, as one item each (built by
    scripts/mv_variants_build.py). The verifier sees the extracted step TEXT, as it would in the pipeline.
    `gold_steps` are the extracted steps (1-based) that quote the labeled wrong step; empty when the extraction
    dropped it. `touched_step` is the step a controlled variant altered (for omission, the step it removed)."""
    data = json.loads(gzip.decompress((ROOT / "data" / "eval" / "extraction_variants.json.gz").read_bytes()))
    items = []
    for x in data:
        for name in VARIANT_KINDS:
            v = x["variants"][name]
            items.append({"id": f"{x['source_id']}:{name}", "source_id": x["source_id"], "variant": name,
                          "kind": x["kind"], "sheet_split": x["split"], "problem": x["problem"].strip(),
                          "reference": x["reference"], "problem_key": problem_key(x["problem"]),
                          "steps": [s["text"].strip() for s in v["steps"]], "gold_steps": v["gold_steps"],
                          "first_error": v["gold_steps"][0] - 1 if v["gold_steps"] else None,
                          "touched_step": v["touched_step"], "error_category": x["error_category"]})
    return items


def load_items(split: str) -> list[dict]:
    """Items for one split: every wrong solution on the split's problems, plus each distinct correct response."""
    if split == "processbench":
        return load_processbench()
    if split == "mr_gsm8k":
        return load_mr_gsm8k()
    if split == "sheet_variants":
        return load_sheet_variants()
    raw = json.loads(RAW.read_text())
    keys = set(json.loads(SPLITS.read_text())[split])
    items, seen_correct = [], set()
    for i, r in enumerate(raw):
        k = problem_key(r["problem"])
        if k not in keys:
            continue
        base = {"problem": r["problem"].strip(), "reference": r["reference_solution"].strip(), "problem_key": k}
        items.append({**base, "id": f"sv{i:04d}-wrong", "kind": "wrong",
                      "steps": [s.strip() for s in r["student_incorrect_solution"]],
                      "first_error": r["incorrect_index"], "error_category": r.get("error_category") or ""})
        text = r["student_correct_response"].strip()
        if (k, norm(text)) not in seen_correct:
            seen_correct.add((k, norm(text)))
            items.append({**base, "id": f"sv{i:04d}-correct", "kind": "correct", "steps": split_sentences(text),
                          "first_error": None, "error_category": ""})
    return items


# ---- checks that use no model -------------------------------------------------------------------------

NUM = r"\d[\d,]*(?:\.\d+)?"
EQ = re.compile(r"((?:\(?\s*\$?%s%%?\s*\)?\s*[-+*/x×÷]\s*)+\(?\s*\$?%s%%?\s*\)?)\s*=\s*\$?(%s)" % (NUM, NUM, NUM))


def _frac(s: str) -> Fraction:
    return Fraction(s.replace(",", "").rstrip("."))


def numbers(text: str) -> set[Fraction]:
    return {_frac(x) for x in re.findall(NUM, text)}


def result_numbers(step: str) -> set[Fraction]:
    """What the step concludes: the right-hand sides of its equations, else its last number."""
    rhs = {_frac(m.group(2)) for m in EQ.finditer(step)}
    if rhs:
        return rhs
    found = re.findall(NUM, step)
    return {_frac(found[-1])} if found else set()


def reference_flags(item: dict) -> list[bool]:
    """Per step: True when the step's result appears in neither the reference solution nor the problem."""
    known = numbers(item["reference"]) | numbers(item["problem"])
    return [bool(res) and not (res <= known) for res in map(result_numbers, item["steps"])]


def evidence_lines(item: dict) -> list[str]:
    """The same check, worded for a prompt. Evidence only: it wrongly flags about 1 in 5 correct steps."""
    known = numbers(item["reference"]) | numbers(item["problem"])
    out = []
    for n, step in enumerate(item["steps"], 1):
        odd = sorted(result_numbers(step) - known)
        if odd:
            shown = ", ".join(str(float(x)).rstrip("0").rstrip(".") for x in odd)
            out.append(f"Step {n} arrives at {shown}, which appears nowhere in the answer key or the problem.")
    return out
