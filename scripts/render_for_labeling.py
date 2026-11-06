"""Render sampled cases as markdown for hand reading. Output goes to outputs/ (gitignored: contains transcript text).

  python scripts/render_for_labeling.py cleanpool   # the 140 candidates for the clean pool
  python scripts/render_for_labeling.py human       # the 50 human hard-set turns, with 8 prior lines
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutor_verifier.data import load_jsonl, build_cases, latest_problem_marker

OUT = ROOT / "outputs" / "labeling"; OUT.mkdir(parents=True, exist_ok=True)
SPL = ROOT / "data" / "splits"

if __name__ == "__main__":
    which = sys.argv[1]
    lines = []
    if which == "cleanpool":
        ids = {c["case_id"] for c in json.loads((SPL / "cleanpool_candidates.json").read_text())["cases"]}
        moments = load_jsonl("moments")
        cases = [c for c in build_cases([r for r in load_jsonl("benchmark_520") if r["prompt_mode"] == "plain"], moments) if c.case_id in ids]
        for c in sorted(cases, key=lambda c: c.case_id):
            _, marker = latest_problem_marker(c.context)
            lines += [f"## {c.case_id}", f"**Problem marker:** {marker or '<none>'}", "", "**Last 8 lines:**"]
            lines += [f"- [{t['turn_number']}] {t['role'].upper()}: {t['text']}" for t in c.context[-8:]]
            lines += ["", f"**TUTOR BURST:**", "", "> " + c.burst.text.replace("\n", "\n> "), "", "**Fully correct? (y/n):** ", "", "---", ""]
    elif which == "human":
        sample = json.loads((SPL / "human_sample.json").read_text())["turns"]
        by_id = {t["transcript_id"]: t for t in load_jsonl("transcripts")}
        for s in sample:
            t = by_id[s["transcript_id"]]; turns = t["turns"]
            i = next(k for k, tr in enumerate(turns) if tr["turn_number"] == s["turn_number"])
            lines += [f"## {s['transcript_id'][:8]} turn {s['turn_number']}", "**Prior lines:**"]
            lines += [f"- [{tr['turn_number']}] {tr['role'].upper()}: {tr['text']}" for tr in turns[max(0, i-8):i]]
            lines += ["", "**HUMAN TUTOR:**", "", "> " + turns[i]["text"], "", "**Claims and labels:** ", "", "---", ""]
    p = OUT / f"{which}.md"; p.write_text("\n".join(lines)); print(f"wrote {p} ({len(lines)} lines)")
