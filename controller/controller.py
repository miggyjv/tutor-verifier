"""Orchestrate extraction, fidelity gating, answer-key verification, and tutor feedback.

Policies (what may reach the math verifier, and what the feedback is based on):
  guarded         default. Rewrites are always replaced by the student's quoted spans before any math check.
  verbatim        no parser: the student's own lines go to the math verifier.
  verified-edits  a rewrite the fidelity gate approves gets a preliminary math check, but the feedback always
                  comes from a recheck on the student's quoted spans.
  graded-edits    a rewrite the fidelity gate approves is graded and the feedback comes from it; rejected or
                  unscored rewrites fall back to the quoted spans. Feedback still quotes the student's own words.
  trusted-edits   experiments only: rewrites are graded as written, with no fidelity gate. This is what the
                  pipeline would do without a fidelity verifier.
Whatever the policy, a correction names a step by the student's exact quoted span.
"""
from dataclasses import asdict
import math

from extractor.extraction import Step, is_verbatim, sentence_split, source_steps, validate, verbatim

POLICIES = ("guarded", "verbatim", "verified-edits", "graded-edits", "trusted-edits")
GATED = ("verified-edits", "graded-edits")
# corrections that rest on the readings alone (see v3.py, v4.py)
SOFT_BACKING = ("model only", "4 of 5 readings", "same stage", "single reading")

def narrow(step, quote):
    """The part of a step's student span that the judge named as wrong, if it can be found there; else the step.
    Offsets stay relative to the student's whole response, and the step keeps its id."""
    from controller.head import anchor
    sub=anchor(step.source_quote,quote)
    if sub is None or sub.end-sub.start>=len(step.source_quote.strip()):
        return step
    text=step.source_quote[sub.start:sub.end]
    return Step(step.id,text,text,step.start+sub.start,step.start+sub.end)


def run_tutor(problem, answer_key, student, *, math_verify, extractor=None, fidelity=None,
              initial_extraction=None, policy="guarded", min_fidelity_score=None):
    """Run a single turn. Every direct correction names a source-backed step."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown controller policy {policy!r}.")
    if not isinstance(problem,str) or not isinstance(answer_key,str) or not isinstance(student,str):
        raise ValueError("problem, answer_key and student must be strings.")
    if min_fidelity_score is not None and not math.isfinite(min_fidelity_score):
        raise ValueError("Fidelity cutoff must be finite.")
    steps=[];trace=[]
    totals={"math_checks":0,"reported_math_cost_usd":0.,"parser_attempted":False}
    def finish(action,message,step=None,math_result=None):
        return dict(action=action,feedback=message,policy=policy,trace=trace,
                    steps=[asdict(s) for s in steps],student_step=asdict(step) if step else None,
                    math=math_result,usage=totals)
    if not student.strip():
        return finish("CLARIFY","Can you show the step or calculation you used?")
    if not problem.strip() or not answer_key.strip():
        return finish("UNRESOLVED","I need the problem and a worked reference solution to check this work.")
    if policy=="verbatim":
        steps=verbatim(student)
        trace.append(dict(stage="extraction",route="verbatim"))
    elif initial_extraction is None and extractor is None:
        steps=verbatim(student)
        trace.append(dict(stage="extraction",route="verbatim",reason="no_parser"))
    else:
        try:
            candidate=initial_extraction
            if candidate is None:
                totals["parser_attempted"]=True
                candidate=extractor(problem,student)
            steps=validate(candidate,student)
            trace.append(dict(stage="extraction",route="validated_partition"))
        except (ValueError,RuntimeError,KeyError) as exc:
            # Not verbatim(): a one-paragraph response would become one step, and a correction would point at all of it.
            steps=sentence_split(student)
            trace.append(dict(stage="repair",reason="invalid_or_unavailable_extraction",
                              error_type=type(exc).__name__,route="sentence_split"))

    edited=not is_verbatim(steps)
    accepted=False
    if edited and policy=="trusted-edits":
        trace.append(dict(stage="fidelity",status="not_consulted"))
    elif edited and fidelity is not None:
        try:
            pred=fidelity.predict(problem,student,{"steps":[s.payload() for s in steps]})
            raw_score=pred["decision_score"]
            score=float(raw_score)
            if isinstance(raw_score,bool) or not math.isfinite(score):
                raise ValueError("Invalid fidelity score")
            label=pred["label"]
            accepted=label=="FAITHFUL" and (min_fidelity_score is None or score>=min_fidelity_score)
            trace.append(dict(stage="fidelity",label=label,score=score,accepted=accepted,
                              bundle_threshold=pred.get("threshold"),extra_minimum=min_fidelity_score,
                              # v4 bundles also say which step looked riskiest and why
                              **{k:pred[k] for k in ("risky_step","reasons","version") if k in pred}))
        except (ValueError,RuntimeError,TypeError,KeyError) as exc:
            trace.append(dict(stage="fidelity",status="unavailable",error_type=type(exc).__name__))
    elif edited:
        trace.append(dict(stage="fidelity",status="verifier_unavailable"))
    else:
        trace.append(dict(stage="fidelity",status="verbatim_by_construction"))
    grade_rewrite=edited and (policy=="trusted-edits" or (policy in GATED and accepted))
    if edited and not grade_rewrite:
        steps=source_steps(steps)
        trace.append(dict(stage="repair",reason="source_only_policy" if policy in ("guarded","verbatim") else "fidelity_not_accepted",
                          route="copy_anchored_spans"))
    elif edited:
        trace.append(dict(stage="routing",route=policy.replace("-","_")))

    def check(to_check,stage):
        totals["math_checks"]+=1
        try:
            result=math_verify(problem,answer_key,[s.text for s in to_check])
        except (ValueError,RuntimeError,KeyError) as exc:
            trace.append(dict(stage=stage,status="unavailable",error_type=type(exc).__name__))
            return None
        if not isinstance(result,dict) or result.get("verdict") not in ("NO_ERROR","HAS_ERROR","NOT_SURE"):
            trace.append(dict(stage=stage,status="invalid_verdict"))
            return None
        result={k:result[k] for k in ("verdict","first_error_step","step_confirmed","confidence","votes",
                    "number_check_step","cost_usd","latency_s","api_failures","model",
                    "backing","extra_readings","readings","quote") if k in result}
        result["api_failure_count"]=len(result.pop("api_failures",[]) or [])
        cost=result.get("cost_usd")
        if isinstance(cost,(int,float)) and math.isfinite(cost):
            totals["reported_math_cost_usd"]+=cost
        trace.append(dict(stage=stage,**result))
        return result

    result=check(steps,"math")
    if policy=="verified-edits" and not is_verbatim(steps):
        steps=source_steps(steps)
        trace.append(dict(stage="repair",reason="recheck_on_student_words",route="copy_anchored_spans"))
        result=check(steps,"math_source_recheck")
    if result is None:
        return finish("UNRESOLVED","The math check was unavailable. The student's work has been preserved.")
    if result["verdict"]=="NO_ERROR":
        return finish("CONFIRM","I didn't find a math error in the steps you provided.",math_result=result)
    # under graded-edits and trusted-edits the steps may be rewrites; feedback still quotes the student's span
    n=result.get("first_error_step")
    step=steps[n-1] if type(n) is int and 1<=n<=len(steps) else None
    if step and result.get("quote"):
        narrowed=narrow(step,result["quote"])
        if narrowed is not step:
            trace.append(dict(stage="pointing",route="narrowed_to_wrong_words",
                              step_chars=[step.start,step.end],chars=[narrowed.start,narrowed.end]))
        step=narrowed
    if result["verdict"]=="HAS_ERROR" and result.get("step_confirmed") is True and step:
        if result.get("backing") in SOFT_BACKING:
            # v3 and v4: the readings agree but no code check backs them, so the wording leaves room to be wrong.
            return finish("CORRECT",f"I think there may be a mistake in {step.id} (“{step.source_quote.strip()}”). "
                          "Can you walk me through how you got that?",step,result)
        return finish("CORRECT",f"Please recheck {step.id} (“{step.source_quote.strip()}”). "
                      "Can you verify the calculation or explain how that result follows?",step,result)
    if step:
        return finish("CLARIFY",f"Can you explain how you got the result in {step.id}, "
                      f"“{step.source_quote.strip()}”?",step,result)
    return finish("CLARIFY","Can you show the calculation or reasoning between your steps?",math_result=result)
