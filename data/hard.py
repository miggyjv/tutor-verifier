"""Hard mode: ProcessBench's competition subsets (MATH, OlympiadBench, Omni-MATH) with answer keys.

ProcessBench gives each problem, a model's step-by-step solution and the experts' first-error label, but no
worked solution. Every problem comes from a public dataset that has one, so the key is the source's official
solution, matched by normalized problem text:
  math           MATH test set (EleutherAI/hendrycks_math): the solution, which ends in \\boxed{answer}
  olympiadbench  OlympiadBench, English text-only competition math: solution(s) and final_answer
  omnimath       Omni-MATH: solution and answer
A problem whose source cannot be found is dropped (never given a model-written key). Each key ends with the final
answer in \\boxed{} so the symbolic matcher can read it.

Splits, per subset, by problem (seed 224): half of the problems are dev, half test. hard_<subset> is a balanced
sample of the test half: up to 150 flawed and 150 correct solutions. hard_<subset>_dev is the same from dev.
"""
from __future__ import annotations
import difflib, json, random, re
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
SUBSETS = {"math": "math", "olympiad": "olympiadbench", "omni": "omnimath"}
PER_CLASS, SEED = 150, 224


def norm(text: str) -> str:
    t = re.sub(r"\\(?:left|right|displaystyle|,|;|!|quad|qquad)", "", str(text))
    return re.sub(r"[\s$]+", "", t).lower()


def _boxed(answer) -> str:
    if isinstance(answer, list):
        answer = ", ".join(str(a) for a in answer)
    a = str(answer).strip().strip("$")
    return f"\n\nFinal answer: $\\boxed{{{a}}}$" if a else ""


def sources(subset: str) -> list[tuple[str, str]]:
    """[(problem text, answer key)] for a subset's source dataset."""
    if subset == "math":
        rows = json.loads((RAW / "math_test.json").read_text())
        return [(r["problem"], r["solution"].strip()) for r in rows if r.get("solution")]
    if subset == "olympiadbench":
        out = []
        for r in json.loads((RAW / "olympiadbench_en.json").read_text()):
            sol = r.get("solution")
            sol = "\n\n".join(sol) if isinstance(sol, list) else (sol or "")
            if sol.strip():
                out.append((r.get("question") or r.get("problem", ""), sol.strip() + _boxed(r.get("final_answer", ""))))
        return out
    out = []
    for r in json.loads((RAW / "omnimath.json").read_text()):
        sol = (r.get("solution") or "").strip()
        if sol:
            out.append((r["problem"], sol + _boxed(r.get("answer", ""))))
    return out


def keyed(subset: str) -> tuple[list[dict], dict]:
    """ProcessBench rows of a subset with their answer keys; unmatched problems dropped. Returns (items, audit)."""
    pb = json.loads((RAW / f"processbench_{subset}.json").read_text())
    src = sources(subset)
    exact = {norm(p): k for p, k in src}
    by_prefix = {}
    for p, k in src:
        by_prefix.setdefault(norm(p)[:40], []).append((norm(p), k))
    items, audit = [], {"processbench_rows": len(pb), "exact": 0, "fuzzy": 0, "dropped": 0}
    for r in pb:
        n = norm(r["problem"])
        key = exact.get(n)
        if key is not None:
            audit["exact"] += 1
        else:
            cands = by_prefix.get(n[:40], [])
            best = max(cands, key=lambda c: difflib.SequenceMatcher(None, c[0], n).ratio(), default=None)
            if best and difflib.SequenceMatcher(None, best[0], n).ratio() >= 0.9:
                key = best[1]
                audit["fuzzy"] += 1
            else:
                audit["dropped"] += 1
                continue
        label = int(r["label"])
        items.append({"id": f"{subset}:{r['id']}", "problem": r["problem"].strip(), "reference": key,
                      "steps": [s.strip() for s in r["steps"] if s.strip()],
                      "first_error": None if label < 0 else label, "problem_key": n[:64],
                      "subset": subset, "generator": r.get("generator", "")})
    return [it for it in items if it["steps"] and (it["first_error"] is None or it["first_error"] < len(it["steps"]))], audit


def load(name: str) -> list[dict]:
    """hard_math | hard_olympiad | hard_omni, or the same with _dev."""
    dev = name.endswith("_dev")
    subset = SUBSETS[name.replace("hard_", "").replace("_dev", "")]
    if not (RAW / f"processbench_{subset}.json").exists():
        raise SystemExit("Hard-mode data is missing: run `make data-hard` (python -m data.download hard).")
    items, _ = keyed(subset)
    keys = sorted({it["problem_key"] for it in items})
    random.Random(SEED).shuffle(keys)
    dev_keys = set(keys[: len(keys) // 2])
    part = [it for it in items if (it["problem_key"] in dev_keys) == dev]
    rng = random.Random(SEED)
    flawed = sorted([it for it in part if it["first_error"] is not None], key=lambda x: x["id"])
    correct = sorted([it for it in part if it["first_error"] is None], key=lambda x: x["id"])
    pick = rng.sample(flawed, min(PER_CLASS, len(flawed))) + rng.sample(correct, min(PER_CLASS, len(correct)))
    return sorted(pick, key=lambda x: x["id"])


if __name__ == "__main__":
    for sub in SUBSETS.values():
        items, audit = keyed(sub)
        print(sub, audit, "kept", len(items))
