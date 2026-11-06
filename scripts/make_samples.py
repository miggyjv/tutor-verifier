"""Fix the evaluation samples (plan section 6). Run once; outputs are committed as ID lists only.

- sweep_sample.json: 700 replays from the TEST slice, 50 per model per prompt mode. Verifier runs
  on all tutor bursts of these; flags get hand-labeled.
- cleanpool_candidates.json: 140 plain first-burst cases from the TEST slice, 20 per model, that
  mention a number. Both labelers read these and pick ~60 fully-correct ones for injection.
- human_sample.json: 50 human tutor turns (digit or number word, >40 chars) from transcripts.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tutor_verifier.data import load_jsonl, build_cases, has_math, ROOT

OUT = ROOT / "data" / "splits"
SEED = 224


def write(name, obj):
    p = OUT / name
    if p.exists():
        print(f"{p.name} exists; not overwriting"); return
    p.write_text(json.dumps(obj, indent=1)); print(f"wrote {p.name}")


if __name__ == "__main__":
    rng = random.Random(SEED)
    test = set(json.loads((OUT / "moments_split.json").read_text())["test"])
    moments = load_jsonl("moments")
    replays = [r for r in load_jsonl("benchmark_520") if "balanced_520:" + r["scenario_id"] in test]
    models = sorted({r["tutor_model"] for r in replays})

    sweep = []
    for m in models:
        for mode in ("plain", "scaffolding_rigor"):
            pool = [r for r in replays if r["tutor_model"] == m and r["prompt_mode"] == mode]
            sweep += [{"cell": r["cell"], "scenario_id": r["scenario_id"]} for r in rng.sample(pool, 50)]
    write("sweep_sample.json", {"seed": SEED, "n": len(sweep), "replays": sweep})

    plain = [r for r in replays if r["prompt_mode"] == "plain"]
    cases = [c for c in build_cases(plain, moments) if has_math(c.burst.text)]
    cands = []
    for m in models:
        pool = [c for c in cases if c.tutor_model == m]
        cands += [{"case_id": c.case_id, "moment_id": c.moment_id, "tutor_model": m} for c in rng.sample(pool, 20)]
    write("cleanpool_candidates.json", {"seed": SEED, "n": len(cands), "cases": cands})

    hits = []
    for t in load_jsonl("transcripts"):
        for tr in t["turns"]:
            if tr["role"].lower() == "tutor" and has_math(tr["text"]) and len(tr["text"]) > 40:
                hits.append({"transcript_id": t["transcript_id"], "turn_number": tr["turn_number"]})
    write("human_sample.json", {"seed": SEED, "n": 50, "pool_size": len(hits), "turns": rng.sample(hits, 50)})
