"""Download the public datasets into data/raw/ in the shapes data/loaders.py expects.

    python -m data.download              # all of them
    python -m data.download stepverify processbench

  stepverify.json          eth-nlped/stepverify (StepVerify, Daheim et al. 2024)
  processbench_gsm8k.json  Qwen/ProcessBench, gsm8k split (Zheng et al. 2024)
  gsm8k_test.json          openai/gsm8k, main config, test split (answer keys for ProcessBench)
  mr_gsm8k_test.csv        Randolphzeng/Mr-GSM8K, test split (Zeng et al. 2023)
  mathdial_test.jsonl      eth-nlped/mathdial, test split (the fidelity generator keeps its problems held out)

Revisions are pinned where the project's results were produced on a known one; data/raw/SOURCES.json records the
revision actually downloaded. Nothing in data/raw/ is committed: redistribute these files only under their own terms.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
PINNED = {"eth-nlped/stepverify": "c80445dd", "Qwen/ProcessBench": "3bdcd537"}


def load(name, config=None, split=None):
    from datasets import load_dataset
    rev = PINNED.get(name)
    try:
        return load_dataset(name, config, split=split, revision=rev), rev
    except Exception as exc:                 # a short commit id some hub versions cannot resolve
        if rev is None:
            raise
        print(f"  could not load {name} at revision {rev} ({type(exc).__name__}); using the latest revision")
        return load_dataset(name, config, split=split), "main"


def rows(ds):
    if hasattr(ds, "keys"):                  # a DatasetDict: every split, in a fixed order
        out = []
        for k in sorted(ds.keys(), key=lambda s: (s != "train", s)):
            out += [dict(r) for r in ds[k]]
        return out
    return [dict(r) for r in ds]


def stepverify():
    ds, rev = load("eth-nlped/stepverify")
    data = rows(ds)
    (RAW / "stepverify.json").write_text(json.dumps(data, ensure_ascii=False))
    return {"file": "stepverify.json", "rows": len(data), "revision": rev}


def processbench():
    ds, rev = load("Qwen/ProcessBench", split="gsm8k")
    data = rows(ds)
    (RAW / "processbench_gsm8k.json").write_text(json.dumps(data, ensure_ascii=False))
    g, _ = load("openai/gsm8k", "main", split="test")
    (RAW / "gsm8k_test.json").write_text(json.dumps(rows(g), ensure_ascii=False))
    return {"file": "processbench_gsm8k.json + gsm8k_test.json", "rows": len(data), "revision": rev}


def mr_gsm8k():
    """The repository's own test.csv, byte for byte (what the project used); the datasets loader if that fails."""
    try:
        from huggingface_hub import hf_hub_download
        import shutil
        path = hf_hub_download("Randolphzeng/Mr-GSM8K", "test.csv", repo_type="dataset")
        shutil.copy(path, RAW / "mr_gsm8k_test.csv")
        with (RAW / "mr_gsm8k_test.csv").open(newline="", encoding="utf-8") as f:
            csv.field_size_limit(10 ** 9)
            n = sum(1 for _ in csv.DictReader(f))
        return {"file": "mr_gsm8k_test.csv", "rows": n, "revision": "main (test.csv)"}
    except Exception as exc:
        print(f"  test.csv not downloadable ({type(exc).__name__}); converting the datasets split instead")
    ds, rev = load("Randolphzeng/Mr-GSM8K", split="test")
    data = rows(ds)
    fields = sorted({k for r in data for k in r})
    with (RAW / "mr_gsm8k_test.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in data:
            w.writerow({k: (repr(v) if isinstance(v, list) else v) for k, v in r.items()})
    return {"file": "mr_gsm8k_test.csv", "rows": len(data), "revision": rev}


def mathdial():
    ds, rev = load("eth-nlped/mathdial", split="test")
    with (RAW / "mathdial_test.jsonl").open("w", encoding="utf-8") as f:
        for r in rows(ds):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"file": "mathdial_test.jsonl", "rows": len(ds), "revision": rev}


JOBS = {"stepverify": stepverify, "processbench": processbench, "mr_gsm8k": mr_gsm8k, "mathdial": mathdial}

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    want = sys.argv[1:] or list(JOBS)
    src = json.loads((RAW / "SOURCES.json").read_text()) if (RAW / "SOURCES.json").exists() else {}
    for name in want:
        print("downloading", name, flush=True)
        src[name] = JOBS[name]()
        print("  ", src[name])
    (RAW / "SOURCES.json").write_text(json.dumps(src, indent=1))
