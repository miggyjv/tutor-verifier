"""FERMAT (ai4bharat/FERMAT; Nath et al., ACL 2025): handwritten math solutions, grades 7-12, with planted mistakes.

    python -m data.fermat download      # images + records into data/raw/fermat/
    python -m data.fermat audit         # free: fields, classes, gold steps, splits -> experiments/results/fermat/audit.json

Each record has an image of the handwritten question and solution, the solution in LaTeX (``pert_a``: exactly what is
written, mistakes included), and an explanation of the planted mistake. The answer key is the original, correct
solution; the wrong step is found by comparing the original solution with the written one line by line. Field names
are detected from a list of candidates; data/fermat/config.json overrides them if the audit shows the guess is wrong.

Splits are by problem (seed 224): 40% for fidelity training, 20% development, 40% test. Sizes used by the
experiments are capped in the config (balanced flawed / valid where possible) to keep costs predictable.
"""
from __future__ import annotations
import difflib, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fermat"
CONFIG = ROOT / "data" / "fermat" / "config.json"
AUDIT = ROOT / "experiments" / "results" / "fermat" / "audit.json"
SEED = 224
CANDIDATES = {
    "question": ["orig_q", "question", "q", "problem", "pert_q"],
    "key": ["orig_a", "original_answer", "orig_answer", "correct_answer", "solution", "answer", "a"],
    "written": ["pert_a", "perturbed_answer", "pert_answer", "student_answer"],
    "reasoning": ["pert_reasoning", "reasoning", "explanation"],
    "category": ["pert_type", "perturbation_type", "category", "pert_category", "error_type", "error_category", "axis"],
    "subcategory": ["pert_subtype", "subcategory", "sub_category", "perturbation", "pert_name"],
    "quality": ["image_quality", "quality"],
    "has_error": ["has_error", "is_error", "error_present"],
    "id": ["new_custom_id", "id", "uid", "qid", "idx"],
}
MARK = re.compile(r"\\textcolor\{[^{}]*\}\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")
# keywords in the category fields that mark a change that does not make the solution wrong; never a bare "correct",
# which would also match "incorrect ..."
DEFAULT = {"fields": {}, "valid_keywords": ["superficial", "no error", "no_error", "equivalent", "cosmetic", "harmless"],
           "drop_bad_images": False, "max": {"fid_train": 600, "dev": 200, "test": 400}}


def config() -> dict:
    c = json.loads(json.dumps(DEFAULT))
    if CONFIG.exists():
        user = json.loads(CONFIG.read_text())
        c.update({k: v for k, v in user.items() if k != "fields"})
        c["fields"].update(user.get("fields", {}))
    return c


def download():
    from datasets import load_dataset
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "images").mkdir(exist_ok=True)
    ds = load_dataset("ai4bharat/FERMAT")
    n = 0
    with (RAW / "records.jsonl").open("w", encoding="utf-8") as f:
        for split in ds:
            for i, r in enumerate(ds[split]):
                rec = {k: v for k, v in r.items() if k != "image"}
                rid = str(next((rec[c] for c in CANDIDATES["id"] if c in rec and rec[c] not in (None, "")),
                               f"{split}-{i}"))
                rec["_id"], rec["_hf_split"] = rid, split
                img = r.get("image")
                if img is not None:
                    path = RAW / "images" / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', rid)}.png"
                    if not path.exists():
                        img.convert("RGB").save(path, "PNG")
                    rec["_image"] = str(path.relative_to(ROOT))
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                n += 1
    print(f"Saved {n} records to {RAW}")


def records() -> list[dict]:
    p = RAW / "records.jsonl"
    if not p.exists():
        sys.exit("FERMAT is not downloaded: run `make fermat-data` (python -m data.fermat download).")
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def field(rec: dict, name: str, cfg: dict):
    key = cfg["fields"].get(name)
    if key:
        return rec.get(key)
    return next((rec[c] for c in CANDIDATES[name] if c in rec and rec[c] not in (None, "")), None)


def field_name(recs: list[dict], name: str, cfg: dict):
    if cfg["fields"].get(name):
        return cfg["fields"][name]
    return next((c for c in CANDIDATES[name] if any(c in r and r[c] not in (None, "") for r in recs)), None)


def strip_marks(text: str) -> str:
    """FERMAT highlights every changed part as \\textcolor{red}{...}; the handwriting has no highlighting."""
    prev = None
    while prev != text:
        prev, text = text, MARK.sub(lambda m: m.group(1), text)
    return text


def marked_numbers(text: str) -> set:
    """Numbers inside FERMAT's highlighted (changed) parts."""
    from fidelity_verifier.verifier import numbers
    out = set()
    for m in MARK.finditer(text or ""):
        out |= numbers(m.group(1))
    return out


def lines(latex: str) -> list[str]:
    """A written solution as its lines: LaTeX line breaks and newlines, environment markers dropped."""
    text = str(latex or "").replace("\r\n", "\n")
    text = re.sub(r"\\(?:begin|end)\{(?:align\*?|aligned|gather\*?|equation\*?|array)\}(?:\{[^}]*\})?", "\n", text)
    parts = re.split(r"\\\\|\n", text)
    return [p.strip().strip("&").strip() for p in parts if p.strip().strip("&").strip() not in ("", "$", "$$")]


def norm(s: str) -> str:
    return re.sub(r"\s+|\$|\\[,;!:]|\\(?:left|right|displaystyle|text|mathrm)\b|&", "", str(s)).lower()


def first_changed_line(key: str, written: str) -> int | None:
    """0-based index of the first line of the written solution that differs from the original, else None."""
    a, b = [norm(x) for x in lines(key)], [norm(x) for x in lines(written)]
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            return j1 if j1 < len(b) else (len(b) - 1 if b else None)
    return None


def is_valid(rec: dict, cfg: dict) -> bool:
    """A solution whose planted change does not make it wrong (FERMAT's superficial variations): has_error is
    false when the dataset has that column, else a keyword in the category fields."""
    flag = field(rec, "has_error", cfg)
    if flag is not None:
        return str(flag).strip().lower() in ("false", "0", "no")
    text = " ".join(str(field(rec, n, cfg) or "") for n in ("category", "subcategory")).lower()
    return any(k in text for k in cfg["valid_keywords"])


def problem_key(q: str) -> str:
    return hashlib.sha1(norm(q).encode()).hexdigest()[:16]


def items(cfg: dict | None = None) -> tuple[list[dict], dict]:
    """Every usable record as an item, with its split. Returns (items, audit counts)."""
    cfg = cfg or config()
    out, why = [], Counter()
    for r in records():
        q, key, written = field(r, "question", cfg), field(r, "key", cfg), field(r, "written", cfg)
        if not (q and key and written and r.get("_image")):
            why["missing question, key, written solution or image"] += 1
            continue
        if cfg["drop_bad_images"] and field(r, "quality", cfg) in (False, "False", "false", 0):
            why["poor image quality (dropped by config)"] += 1
            continue
        valid = is_valid(r, cfg)
        raw_lines = lines(written)                                # with FERMAT's highlighting
        wl = [strip_marks(x) for x in raw_lines]
        step = None
        if not valid:                                             # the first highlighted line, else the first change
            step = next((i for i, x in enumerate(raw_lines) if "\\textcolor" in x), None)
            if step is None:
                step = first_changed_line(key, strip_marks(written))
        if not valid and step is None:
            why["flawed but identical to the original line by line (cannot locate the mistake)"] += 1
            continue
        written_marked, written = written, strip_marks(written)
        out.append({"id": r["_id"], "problem_key": problem_key(q), "problem": str(q).strip(), "reference": str(key).strip(),
                    "written": str(written).strip(), "written_lines": wl, "first_error": step,
                    "error_numbers": sorted(str(x) for x in marked_numbers(written_marked)) if not valid else [],
                    "image": r["_image"], "category": field(r, "category", cfg), "reasoning": field(r, "reasoning", cfg),
                    "quality": field(r, "quality", cfg)})
        why["kept"] += 1
    keys = sorted({it["problem_key"] for it in out})
    random.Random(SEED).shuffle(keys)
    n = len(keys)
    split_of = {k: ("fid_train" if i < 0.4 * n else "dev" if i < 0.6 * n else "test") for i, k in enumerate(keys)}
    for it in out:
        it["split"] = split_of[it["problem_key"]]
    return out, dict(why)


def load(split: str, cfg: dict | None = None) -> list[dict]:
    """Items of one split, capped by config (balanced flawed / valid), deterministic."""
    cfg = cfg or config()
    part = [it for it in items(cfg)[0] if it["split"] == split]
    cap = cfg["max"].get(split)
    if not cap or len(part) <= cap:
        return sorted(part, key=lambda x: x["id"])
    rng = random.Random(SEED)
    valid = sorted([x for x in part if x["first_error"] is None], key=lambda x: x["id"])
    flawed = sorted([x for x in part if x["first_error"] is not None], key=lambda x: x["id"])
    nv = min(len(valid), cap // 2)
    pick = rng.sample(valid, nv) + rng.sample(flawed, min(len(flawed), cap - nv))
    return sorted(pick, key=lambda x: x["id"])


def audit():
    cfg = config()
    recs = records()
    fields = {n: field_name(recs, n, cfg) for n in CANDIDATES}
    its, why = items(cfg)
    by_split = Counter((it["split"], "valid" if it["first_error"] is None else "flawed") for it in its)
    located = Counter("highlighted" if it["error_numbers"] or it["first_error"] is not None else "none" for it in its
                      if it["first_error"] is not None)
    used = {s: len(load(s, cfg)) for s in ("fid_train", "dev", "test")}
    cats = Counter(str(field(r, "category", cfg)) for r in recs)
    subs = Counter(str(field(r, "subcategory", cfg)) for r in recs)
    example = {k: (str(v)[:160] if not isinstance(v, (int, float, bool)) else v) for k, v in recs[0].items()}
    out = {"records": len(recs), "columns": sorted(recs[0].keys()), "detected_fields": fields, "example": example,
           "categories": dict(cats.most_common(30)), "subcategories": dict(subs.most_common(40)),
           "valid_keywords": cfg["valid_keywords"], "kept_and_dropped": why,
           "by_split": {f"{a}/{b}": c for (a, b), c in sorted(by_split.items())}, "used_per_split": used,
           "problems": len({it["problem_key"] for it in its}),
           "mean_lines": round(sum(len(it["written_lines"]) for it in its) / max(len(its), 1), 1),
           "flawed_with_numbers_in_the_highlighted_change": sum(bool(it["error_numbers"]) for it in its)}
    problems = []
    if not fields["key"] or fields["key"] == fields["written"]:
        problems.append("No original (correct) solution field was found: there is no answer key. Set fields.key in "
                        "data/fermat/config.json to the right column, or tell Claude what the columns are.")
    if not any(b == "valid" for (_, b) in by_split):
        problems.append("No valid solutions were found from the category keywords: set valid_keywords in "
                        "data/fermat/config.json after reading the categories above.")
    out["problems"] = problems
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print("\nAudit written to", AUDIT, "" if not problems else "\nPROBLEMS:\n- " + "\n- ".join(problems))


if __name__ == "__main__":
    {"download": download, "audit": audit}[sys.argv[1] if len(sys.argv) > 1 else "audit"]()
