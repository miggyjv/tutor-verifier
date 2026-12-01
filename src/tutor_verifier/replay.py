"""Evaluate cached controller routes only where notebook and repo fixtures align."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re

from .answer_key_judge import decide
from .controller import run_tutor
from .extraction import compact, validate, ExtractionError

ROOT = Path(__file__).resolve().parents[2]
BLOCK = re.compile(r"(?:^|\n\n)S\d+: (.*?)\nSource quote: (.*?)(?=\n\nS\d+: |\Z)",re.S)

class MissingMath(LookupError):
    pass

class CachedFidelity:
    def __init__(self,label,score,threshold):
        self.result={"label":label,"decision_score":score,"threshold":threshold}
    def predict(self,problem,student,extraction):
        return self.result

def indexed(records,key):
    rows={}
    for r in records:
        value=r[key]
        if not value or value in rows:
            raise ValueError(f"Empty or duplicate {key}: {value!r}")
        rows[value]=r
    return rows

def result_of(row):
    if "votes" in row:
        votes=row["votes"]
        if not isinstance(votes,list) or not votes:
            raise ValueError("A cached math row needs votes.")
        return {**decide(votes,row.get("number_check_step")),"votes":votes,
                "number_check_step":row.get("number_check_step")}
    return row

def same_row(row,source,variant):
    if any(k not in row for k in ("problem","student","candidate_steps")):
        return False
    if compact(row["problem"])!=compact(source["problem"]) or compact(row["student"])!=compact(source["student"]):
        return False
    parts=[(compact(t),compact(q)) for t,q in BLOCK.findall(row["candidate_steps"].replace("\r\n","\n"))]
    return parts==[(compact(s["text"]),compact(s["source_quote"])) for s in variant["steps"]]

def prediction(row):
    label=next((row[k] for k in ("selected_label","predicted_label") if row.get(k)),None)
    if label not in ("FAITHFUL","UNFAITHFUL","AMBIGUOUS"):
        raise ValueError("Prediction CSV requires selected_label or predicted_label.")
    score=next((float(row[k]) for k in ("selected_score","decision_score","p_faithful") if row.get(k)),None)
    return CachedFidelity(label,0. if score is None else score,
                          float(row["threshold"]) if row.get("threshold") else None)

def count(summary,outcome,gold_spans,kind):
    action=outcome["action"]
    summary["rows"]+=1
    summary["action_"+action.lower()]+=1
    summary["student_error_rows"]+=kind=="wrong"
    summary["correct_student_rows"]+=kind=="correct"
    summary["correct_students_flagged"]+=action=="CORRECT" and kind=="correct"
    s=outcome["student_step"]
    hit=s and any(max(s["start"],a)<min(s["end"],b) for a,b in gold_spans)
    summary["correctly_localized_student_errors"]+=bool(action=="CORRECT" and hit)
    summary["corrections_off_gold_span"]+=bool(action=="CORRECT" and kind=="wrong" and not hit)
    summary["math_checks"]+=outcome["usage"]["math_checks"]

def replay_results(fidelity_predictions,math_predictions,split,fixture=None,annotation_csv=None):
    with Path(fidelity_predictions).open(encoding="utf-8-sig",newline="") as f:
        fidelity=indexed(csv.DictReader(f),"pair_id")
    annotations={}
    if annotation_csv:
        with Path(annotation_csv).open(encoding="utf-8-sig",newline="") as f:
            annotations=indexed(csv.DictReader(f),"pair_id")
    with Path(math_predictions).open(encoding="utf-8") as f:
        math=indexed((json.loads(line) for line in f if line.strip()),"id")
    fixture=Path(fixture or ROOT/"data"/"eval"/"extraction_variants.json.gz")
    with gzip.open(fixture,"rt",encoding="utf-8") as f:
        source_rows=json.load(f)
    audit=Counter();counts={"guarded":Counter(),"verified-edits":Counter()}
    for row in source_rows:
        if split!="all" and row["split"]!=split:
            continue
        student=row["student"];variants=row["variants"];literal=variants["verbatim"]
        try:
            source_steps=validate({"steps":literal["steps"]},student)
        except ExtractionError:
            audit["invalid_verbatim_source_group"]+=1
            continue
        gold=[(source_steps[i-1].start,source_steps[i-1].end) for i in literal["gold_steps"]]
        cached={}
        for variant,view in variants.items():
            entry=math.get(f"{row['source_id']}:{variant}")
            if entry:
                cached[tuple(s["text"].strip() for s in view["steps"])]=result_of(entry)
        def verify(problem,reference,steps):
            key=tuple(s.strip() for s in steps)
            if key not in cached:
                raise MissingMath()
            return cached[key]
        for v in variants.values():
            audit["fixture_candidates"]+=1
            f=fidelity.get(v["pair_id"])
            if f is None:
                audit["no_matching_pair_id"]+=1
                continue
            if not all(k in f for k in ("problem","student","candidate_steps")) and v["pair_id"] in annotations:
                a=annotations[v["pair_id"]]
                if a.get("label","").strip().upper()!=f.get("gold_label","").strip().upper():
                    audit["annotation_label_mismatch"]+=1
                    continue
                f={**a,**f}
            if not same_row(f,row,v):
                audit["candidate_or_source_mismatch"]+=1
                continue
            audit["matching_fidelity_rows"]+=1
            try:
                outcomes={p:run_tutor(row["problem"],row["reference"],student,
                          math_verify=verify,initial_extraction={"steps":v["steps"]},
                          fidelity=prediction(f),policy=p) for p in counts}
            except MissingMath:
                audit["missing_cached_math_for_route"]+=1
                continue
            for p,r in outcomes.items():
                count(counts[p],r,gold,row["kind"])
            audit["paired_replays"]+=1
    return {"split":split,"join_audit":dict(audit),"policies":{k:dict(v) for k,v in counts.items()},
            "note":"Counts describe matched, replayable rows only. Source rechecks may require fresh math calls for uncached boundaries."}
