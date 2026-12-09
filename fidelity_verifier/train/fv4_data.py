"""Fidelity training, stage 1: read the labeled CSV, assign splits, attach generator mechanisms, audit the labels.

Writes <run>/data/rows.jsonl, <run>/data_audit.json, <run>/split_assignments.csv and <work>/run_path.txt.
"""
from __future__ import annotations
import csv, hashlib, json, sys
from collections import Counter
from pathlib import Path

from fidelity_verifier import verifier as F

SPLIT_ALIASES = {"val": "dev", "validation": "dev", "valid": "dev", "development": "dev"}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def hash_split(pid: str) -> str:
    bucket = int(F.digest("42" + pid)[:8], 16) % 100
    return "train" if bucket < 80 else "dev" if bucket < 90 else "test"


def mechanisms(root: Path) -> dict:
    """pair_id -> the generator's stated mechanism, recomputed the way the generator built pair IDs."""
    out = {}
    for path in sorted((root / "generation").glob("*.json")):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for item in state.get("accepted", []):
            ext = item.get("extraction")
            mech = (item.get("proposal") or {}).get("mechanism")
            if ext and mech:
                out[F.digest([path.stem, ext])[:24]] = mech
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


def prepare(settings: dict) -> tuple[list[dict], dict]:
    csv_path, root = Path(settings["csv_path"]), Path(settings["root"])
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [h.strip() for h in reader.fieldnames or []]
        raw = [r for r in reader if any((v or "").strip() for k, v in r.items() if k)]
    need = {"pair_id", "problem", "student", "candidate_steps", "label"}
    if need - set(raw[0] if raw else {}):
        raise ValueError(f"The CSV needs the columns {sorted(need)}")
    meta = {}
    pair_path = root / "prepared" / "fidelity_pairs.jsonl"
    if pair_path.is_file():
        for line in pair_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                meta[m["pair_id"]] = m
    mech = mechanisms(root)
    rows, audit = [], Counter()
    for r in raw:
        pid = r["pair_id"].strip()
        m = meta.get(pid, {})
        group = F.problem_key(r["problem"])
        split = (m.get("split") or (r.get("split") or "").strip().lower() or hash_split(group)).lower()
        split = SPLIT_ALIASES.get(split, split)
        if split not in ("train", "dev", "test"):
            raise ValueError(f"{pid}: unknown split {split!r}")
        label = (r.get("label") or "").strip().upper()
        if not label:
            audit["blank_label"] += 1
            continue
        if label not in F.LABELS:
            raise ValueError(f"{pid}: unexpected label {label!r}")
        steps = F.parse_steps(r["candidate_steps"])
        changed = F.changed_steps(steps)
        rows.append({"pair_id": pid, "problem_id": group, "split": split, "label": label,
                     "problem": r["problem"].replace("\r\n", "\n"), "student": r["student"].replace("\r\n", "\n"),
                     "candidate_steps": r["candidate_steps"].replace("\r\n", "\n"),
                     "kind": m.get("kind") or r.get("kind") or "", "source": m.get("source") or r.get("source") or "",
                     "edited": bool(changed), "n_changed": len(changed), "mechanism": mech.get(pid, ""),
                     "reviewer_1": (r.get("reviewer_1") or "").strip().upper(),
                     "reviewer_2": (r.get("reviewer_2") or "").strip().upper(),
                     "adjudicated": (r.get("adjudicated") or "").strip().upper(),
                     "ai_label": (r.get("ai_label") or r.get("suggested_label") or "").strip().upper()})
    groups = {}
    for r in rows:
        if groups.setdefault(r["problem_id"], r["split"]) != r["split"]:
            raise ValueError(f"Problem {r['problem_id']} appears in more than one split")
    return rows, {"blank_labels": audit["blank_label"], "split_source": "generation metadata" if meta else
                  "CSV split column or problem hash", "mechanisms_found": sum(bool(r["mechanism"]) for r in rows)}


def label_audit(rows: list[dict]) -> dict:
    both = [r for r in rows if r["reviewer_1"] in F.LABELS and r["reviewer_2"] in F.LABELS]
    a, b = [r["reviewer_1"] for r in both], [r["reviewer_2"] for r in both]
    edited_both = [r for r in both if r["edited"]]
    ea, eb = [r["reviewer_1"] for r in edited_both], [r["reviewer_2"] for r in edited_both]
    no_reviewer = [r for r in rows if not r["reviewer_1"] and not r["reviewer_2"]]
    return {
        "rows_with_two_reviewer_labels": len(both),
        "raw_agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 4) if a else None,
        "cohen_kappa": cohen_kappa(a, b),
        "edited_rows_with_two_reviewer_labels": len(edited_both),
        "edited_raw_agreement": round(sum(x == y for x, y in zip(ea, eb)) / len(ea), 4) if ea else None,
        "edited_cohen_kappa": cohen_kappa(ea, eb),
        "disagreements": sum(x != y for x, y in zip(a, b)),
        "rows_with_no_reviewer_label": len(no_reviewer),
        "of_those_label_equals_ai_label": sum(bool(r["ai_label"]) and r["ai_label"] == r["label"] for r in no_reviewer),
        "verbatim_rows_labeled_not_faithful": sum((not r["edited"]) and r["label"] != "FAITHFUL" for r in rows),
        "note": ("Rows with a final label but no reviewer label may have been filled another way (for example from "
                 "an AI suggestion). Check them before reporting the labels as human."),
    }


def main(work: Path):
    settings = json.loads((work / "settings.json").read_text())
    rows, info = prepare(settings)
    csv_sha = hashlib.sha256(Path(settings["csv_path"]).read_bytes()).hexdigest()
    sig_settings = {k: v for k, v in settings.items() if k not in ("workers", "root", "csv_path", "work",
                                                                    "incumbent_bundle", "runs_dir")}
    here = Path(__file__).resolve().parent
    code = sorted(here.glob("*.py")) + [here.parent / "verifier.py"]
    impl = F.digest("".join(p.read_text() for p in code))
    sig = F.digest([csv_sha, sig_settings, impl])[:16]
    run = Path(settings["runs_dir"]) / sig
    (run / "data").mkdir(parents=True, exist_ok=True)
    (work / "run_path.txt").write_text(str(run))
    with (run / "data" / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    splits = {}
    for s in ("train", "dev", "test"):
        part = [r for r in rows if r["split"] == s]
        ed = [r for r in part if r["edited"]]
        splits[s] = {"rows": len(part), "problems": len({r["problem_id"] for r in part}),
                     "labels": dict(Counter(r["label"] for r in part)),
                     "edited": len(ed), "edited_labels": dict(Counter(r["label"] for r in ed)),
                     "edited_multi_step": sum(r["n_changed"] > 1 for r in ed)}
    audit = {"csv_path": settings["csv_path"], "csv_sha256": csv_sha, "run_signature": sig, **info,
             "splits": splits, "labels": label_audit(rows),
             "kinds": dict(Counter(r["kind"] for r in rows)), "sources": dict(Counter(r["source"] for r in rows))}
    atomic_json(run / "data_audit.json", audit)
    atomic_json(run / "settings.json", settings)
    write_csv(run / "split_assignments.csv", rows, ["pair_id", "problem_id", "split", "label", "kind", "source",
                                                   "edited", "n_changed"])
    print("Run folder:", run)
    print(json.dumps({k: audit[k] for k in ("split_source", "blank_labels", "mechanisms_found", "splits")}, indent=1))
    print("Label audit:", json.dumps(audit["labels"], indent=1))
    return run


if __name__ == "__main__":
    main(Path(sys.argv[1]))
