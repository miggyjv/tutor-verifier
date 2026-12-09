"""Fidelity training, stage 2: the difference finder (several readings) and the translator for the code comparison.

Every reply is cached in <runs_dir>/llm_cache/, so a disconnect or a rerun costs nothing for the
calls already made. Writes <run>/evidence/llm.jsonl: per edited extraction, the parsed judge and code evidence.
"""
from __future__ import annotations
import json, re, sys, time
from pathlib import Path

from fidelity_verifier import verifier as F
from fidelity_verifier.train.fv4_data import atomic_json


def make_llm(settings: dict, role: str) -> F.LLM:
    backend = settings["llm_backend"]
    model = settings[f"{role}_model"] if backend == "openrouter" else settings["vllm_model"]
    cache = Path(settings["runs_dir"]) / "llm_cache" / f"{backend}__{F.slug(model)}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    return F.LLM(backend, model, cache, workers=settings["workers"], vllm_kwargs=settings.get("vllm_kwargs"))


def main(work: Path, llms: dict | None = None):
    settings = json.loads((work / "settings.json").read_text())
    run = Path((work / "run_path.txt").read_text())
    rows = [json.loads(l) for l in (run / "data" / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    todo = [r for r in rows if r["edited"] and r["label"] in ("FAITHFUL", "UNFAITHFUL")]
    if not (settings["use_judge"] or settings["use_code"]):
        print("Judge and code comparison are both off; nothing to do.")
        return
    if llms is None:
        llms = {"judge": make_llm(settings, "judge")}
        same = settings["llm_backend"] == "vllm" or settings["translator_model"] == settings["judge_model"]
        llms["translator"] = llms["judge"] if same else make_llm(settings, "translator")
    t0 = time.time()
    steps = {r["pair_id"]: F.changed_steps(F.parse_steps(r["candidate_steps"])) for r in todo}
    reqs = {r["pair_id"]: F.llm_requests(r["problem"], r["student"], steps[r["pair_id"]],
                                         settings["judge_readings"], True) for r in todo}
    say = lambda n, total, cost: print(f"  {n}/{total} calls, ${cost:.3f}", flush=True)
    judge_out = trans_out = {}
    if settings["use_judge"]:
        print(f"Difference finder: {len(todo)} extractions x {settings['judge_readings']} readings", flush=True)
        ids = [r["pair_id"] for r in todo]
        replies = llms["judge"].generate([reqs[i][0] for i in ids], progress=say)
        judge_out = dict(zip(ids, replies))
    if settings["use_code"]:
        print(f"Translator: {len(todo)} extractions", flush=True)
        ids = [r["pair_id"] for r in todo]
        replies = llms["translator"].generate([reqs[i][1] for i in ids], progress=say)
        trans_out = dict(zip(ids, replies))
    out, failed = [], {"judge": 0, "translator": 0}
    for r in todo:
        pid, ch = r["pair_id"], steps[r["pair_id"]]
        j = F.judge_features(judge_out[pid], [s["id"] for s in ch]) if pid in judge_out else None
        t = F.translate_features(trans_out[pid][0], ch) if pid in trans_out else None
        failed["judge"] += bool(j is not None and not j["valid_readings"])
        failed["translator"] += bool(t is not None and not t["ok"])
        out.append({"pair_id": pid, "judge": j, "trans": t})
    (run / "evidence").mkdir(parents=True, exist_ok=True)
    with (run / "evidence" / "llm.jsonl").open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    report = {"extractions": len(todo), "judge_readings": settings["judge_readings"],
              "unreadable_judge": failed["judge"], "unreadable_translation": failed["translator"],
              "cost_usd_this_run": round(sum(l.cost for l in {id(v): v for v in llms.values()}.values()), 4),
              "minutes": round((time.time() - t0) / 60, 1), "backend": settings["llm_backend"],
              "judge_model": llms["judge"].model, "translator_model": llms["translator"].model}
    atomic_json(run / "evidence" / "llm_report.json", report)
    print(json.dumps(report, indent=1))
    missing = sum(1 for r in todo for rep in (judge_out.get(r["pair_id"]) or []) if not rep)
    if missing:
        print(f"{missing} replies are missing (failed calls). Run this cell again to retry only those.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
