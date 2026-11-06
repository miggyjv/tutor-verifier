"""Fix the dev/test split of the 520 moments. Run once; the output is committed.

Dev (120) is for tuning prompts and the schema. Test (400) is for every reported number.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tutor_verifier.data import load_jsonl, ROOT

OUT = ROOT / "data" / "splits" / "moments_split.json"
SEED = 224

if __name__ == "__main__":
    if OUT.exists():
        print(f"{OUT} exists; refusing to overwrite a committed split."); sys.exit(0)
    ids = sorted(m["id"] for m in load_jsonl("moments"))
    rng = random.Random(SEED)
    rng.shuffle(ids)
    split = {"seed": SEED, "dev": sorted(ids[:120]), "test": sorted(ids[120:])}
    OUT.write_text(json.dumps(split, indent=1))
    print(f"dev={len(split['dev'])} test={len(split['test'])} -> {OUT}")
