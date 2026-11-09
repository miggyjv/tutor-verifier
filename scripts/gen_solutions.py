"""Generate student-style solutions for the problem bank (docs/dataset.md section 2).

  .venv/bin/python scripts/gen_solutions.py [--limit N] [--subjects a,b] [--workers 5]

Writes/extends data/solutions/solutions.jsonl, one line per solution:
  solution_id, problem_id, kind ("generated"), model, text, final_answer, answer_match (True/False/None)
Skips problems that already have a generated solution. answer_match compares the \\boxed answer with the
bank's reference answer; None means the two could not be compared automatically.
"""
from __future__ import annotations
import argparse, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutor_verifier.problems import load_problems, extract_boxed, answers_match  # noqa: E402

load_dotenv(ROOT / ".env")
MODEL = os.environ.get("TV_GEN_MODEL", "claude-sonnet-5-5")
JUDGE = os.environ.get("TV_JUDGE_MODEL", "claude-haiku-5-5")
OUT = ROOT / "data" / "solutions" / "solutions.jsonl"

SYSTEM = """You write worked solutions to math problems the way a careful student would hand them in.

Format, exactly:
- Numbered steps, one per line: "1. ...", "2. ...". Each step does ONE thing and states its result.
- All math inline in LaTeX between $...$. Short plain-English phrases between the math are fine
  ("so", "substituting", "by the product rule").
- Write every intermediate value explicitly (do not skip arithmetic).
- Last line: "Final answer: $\\boxed{...}$" with only the answer inside the box (a number, expression,
  or interval; no units, no words).
- No headings, no restating the problem, no commentary before step 1 or after the final line.
- 4 to 12 steps."""


JUDGE_SYSTEM = ("You compare two final answers to the same math problem. Do NOT solve the problem and do not "
                "re-derive anything: only decide whether the two given answers denote the same mathematical object "
                "(same value, set, or expression), ignoring formatting, units, prefixes like 'Volume =', variable "
                "naming and wording. Simplify at most a line or two if needed. "
                "Your reply MUST end with a line containing only YES or NO.")


def judge(problem, got: str, want: str, client) -> bool:
    """Cheap model decides whether two final answers are the same mathematical object. Used only when
    answers_match() returns None (e.g. "\\frac{72\\pi}{5}" vs "Volume = $\\pi\\cdot\\frac{72}{5}$")."""
    q = f"Reference answer: {want}\nStudent answer: {got}"
    resp = client.messages.create(model=JUDGE, max_tokens=1500, system=JUDGE_SYSTEM,
                                  messages=[{"role": "user", "content": q}])
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    verdicts = re.findall(r"\b(YES|NO)\b", text.upper())
    return bool(verdicts) and verdicts[-1] == "YES"


def generate(problem, client) -> dict:
    resp = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM,
                                  messages=[{"role": "user", "content": "Problem:\n" + problem.problem}])
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    boxed = extract_boxed(text)
    final = boxed[-1] if boxed else None
    match = answers_match(final, problem.answer) if final else False
    source = "auto"
    if match is None:
        match, source = judge(problem, final, problem.answer, client), "judge"
    return {"solution_id": f"{problem.id}__g1", "problem_id": problem.id, "kind": "generated", "model": MODEL,
            "text": text, "final_answer": final, "reference_answer": problem.answer,
            "answer_match": match, "answer_match_source": source}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subjects", default=None, help="comma-separated subject filter")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if OUT.exists():
        have = {json.loads(l)["problem_id"] for l in OUT.open() if l.strip()}
    probs = [p for p in load_problems() if p.id not in have]
    if a.subjects:
        probs = [p for p in probs if p.subject in a.subjects.split(",")]
    if a.limit:
        # one of each subject first, so a small pilot covers the whole bank
        by = {}
        for p in probs:
            by.setdefault(p.subject, []).append(p)
        probs = [p for i in range(max(map(len, by.values()))) for ps in by.values() if i < len(ps) for p in [ps[i]]][: a.limit]
    print(f"generating {len(probs)} solutions with {MODEL}")
    n_ok = n_bad = n_unk = 0
    with OUT.open("a") as f, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(generate, p, client): p for p in probs}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # keep going; the problem stays un-generated for a re-run
                print(f"  FAIL {p.id}: {e}")
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            m = rec["answer_match"]
            n_ok += m is True; n_bad += m is False; n_unk += m is None
            print(f"  {p.id:28s} match={m} ({rec['answer_match_source']})  got={str(rec['final_answer'])[:30]!r}  want={p.answer[:30]!r}")
    print(f"done: {n_ok} match, {n_bad} mismatch, {n_unk} undecided -> {OUT}")


if __name__ == "__main__":
    main()
