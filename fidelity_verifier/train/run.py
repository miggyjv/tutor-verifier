"""Train the fidelity verifier end to end and (optionally) install the bundle into fidelity_verifier/bundle/.

    python -m fidelity_verifier.train.run                       # defaults: data/fidelity/raw, runs in fidelity_verifier/runs
    python -m fidelity_verifier.train.run --no-nli --install    # CPU only: skip the NLI stage, then install the bundle
    make train-fidelity                                          # the same, logged to logs/train_fidelity.log

Inputs (see data/fidelity/README.md), under --data (default data/fidelity/raw):
  exports/fidelity_annotation_2000_labeled.csv   the labeled extractions
  prepared/fidelity_pairs.jsonl                  the generator's splits (keeps the held-out problems fixed)
  generation/*.json                              the generator's mechanisms (error analysis only; optional)
Every model reply is cached under --runs/llm_cache, so a rerun after a disconnect costs nothing for calls already
made. Copy the original run's cache (Drive: fidelity_realistic_2000_v3/fidelity_verifier_v4/llm_cache/) to
fidelity_verifier/runs/llm_cache/ and retraining makes no model calls at all.
Needs OPENROUTER_API_KEY (from .env) for the difference finder and translator. The NLI stage needs a GPU; the
shipped bundle does not use it, so --no-nli is the normal choice on a laptop or server.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
STAGES = ("fv4_data", "fv4_llm", "fv4_nli", "fv4_fit")


def settings_from(a) -> dict:
    data = Path(a.data).resolve()
    return dict(csv_path=str(data / "exports" / "fidelity_annotation_2000_labeled.csv"), root=str(data),
                runs_dir=str(Path(a.runs).resolve()), work=str(Path(a.runs).resolve()), incumbent_bundle="",
                llm_backend=a.backend, judge_model=a.judge_model, translator_model=a.translator_model,
                vllm_model=a.vllm_model, vllm_kwargs=dict(dtype="half", gpu_memory_utilization=0.85,
                                                          max_model_len=6144, seed=224) if a.backend == "vllm" else {},
                judge_readings=3, workers=a.workers, use_judge=True, use_code=not a.no_code, use_nli=not a.no_nli,
                nli_base="cross-encoder/nli-deberta-v3-small", force_nli=False, nli_folds=5, nli_max_epochs=4,
                nli_lr=3e-5, nli_batch=16, nli_max_length=256, rule_min_fires=5, rule_min_precision=0.95,
                target_precision=0.80, target_recall=2 / 3, min_approvals=5, deploy_policy="precision",
                variant_search=True, seed=224, roundtrip_rows=20)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "fidelity" / "raw"))
    ap.add_argument("--runs", default=str(ROOT / "fidelity_verifier" / "runs"))
    ap.add_argument("--backend", choices=("openrouter", "vllm"), default="openrouter")
    ap.add_argument("--judge-model", default="qwen/qwen3.8-27b")
    ap.add_argument("--translator-model", default="qwen/qwen3.5-9b")
    ap.add_argument("--vllm-model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-nli", action="store_true", help="skip the GPU stage (the deployed bundle does not use it)")
    ap.add_argument("--no-code", action="store_true", help="skip the code comparison (the deployed bundle does not use it)")
    ap.add_argument("--install", action="store_true", help="copy the exported bundle to fidelity_verifier/bundle/")
    a = ap.parse_args(argv)
    settings = settings_from(a)
    if not Path(settings["csv_path"]).is_file():
        sys.exit(f"Labeled CSV not found: {settings['csv_path']}. See data/fidelity/README.md.")
    work = Path(settings["work"])
    work.mkdir(parents=True, exist_ok=True)
    (work / "settings.json").write_text(json.dumps(settings, indent=2))
    for stage in STAGES:
        if stage == "fv4_nli" and a.no_nli:
            continue
        print(f"\n===== {stage} =====", flush=True)
        p = subprocess.run([sys.executable, "-u", "-m", f"fidelity_verifier.train.{stage}", str(work)], cwd=ROOT,
                           env={**os.environ, "PYTHONPATH": str(ROOT)})
        if p.returncode:
            sys.exit(f"{stage} failed (exit {p.returncode}); fix the error above and run again: finished calls are cached.")
    run = Path((work / "run_path.txt").read_text())
    print("\nRun folder:", run)
    if a.install:
        dest = ROOT / "fidelity_verifier" / "bundle"
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(run / "verifier_bundle", dest)
        print("Installed the new bundle at", dest)


if __name__ == "__main__":
    main()
