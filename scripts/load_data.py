"""Download and cache the TutorMoments-Preview subsets we use, as raw JSONL.

We read the JSONL directly (via huggingface_hub) rather than `datasets.load_dataset`,
because the dataset card declares a `Json` feature type that `datasets` 3.x rejects.

Cache lives in data/cache/ (gitignored). Data involves minors: never commit, never redistribute.
"""
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
REPO = "allenai/tutormoments-preview"
SUBSETS = ["moments", "benchmark_520", "transcripts"]
SCHEMAS = [f"{s}.schema.json" for s in SUBSETS] + ["moments.manifest.json"]


def fetch(filename: str) -> Path:
    return Path(hf_hub_download(REPO, filename, repo_type="dataset", cache_dir=str(CACHE)))


def load(subset: str) -> list[dict]:
    """Return all rows of a subset as a list of dicts."""
    path = fetch(f"{subset}.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_schema(subset: str) -> dict:
    with open(fetch(f"{subset}.schema.json")) as f:
        return json.load(f)


if __name__ == "__main__":
    for name in SCHEMAS:
        fetch(name)
    for name in SUBSETS:
        rows = load(name)
        print(f"{name:14s} rows={len(rows):6d} top-level keys={sorted(rows[0].keys())}")
