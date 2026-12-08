import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tutor_verifier.artifacts import FidelityBundle, find_bundle
from tutor_verifier.cli import main
from tutor_verifier.controller import run_tutor
from tutor_verifier.extraction import ExtractionError, sentence_split, validate, verbatim
from tutor_verifier.replay import replay_results

PROBLEM = "How many pencils are left after giving away two of eight?"
KEY = "8 - 2 = 6"
STUDENT = "I started with 8 pencils.\n8 - 2 = 5."
EDIT = {"steps":[{"source_quote":"I started with 8 pencils."},
                 {"source_quote":"8 - 2 = 5.","text":"8 - 2 = 6."}]}

def result(verdict,step=None,confirmed=False):
    return {"verdict":verdict,"first_error_step":step,"step_confirmed":confirmed}

class FakeFidelity:
    def __init__(self,label,score):
        self.output={"label":label,"decision_score":score,"threshold":.42}
        self.calls=0
    def predict(self,problem,student,extraction):
        self.calls+=1
        return self.output

class ControllerTests(unittest.TestCase):
    def test_span_validation_rejects_missing_reordered_and_mid_token_quotes(self):
        for candidate in ({"steps":[EDIT["steps"][1]]},
                          {"steps":EDIT["steps"][::-1]},
                          {"steps":[{"source_quote":"a1"},{"source_quote":"2"}]}):
            text="a12" if candidate["steps"][0]["source_quote"]=="a1" else STUDENT
            with self.assertRaises(ExtractionError):
                validate(candidate,text)

    def test_valid_length_cap_keeps_source(self):
        text="\n".join(f"line {n}" for n in range(60))
        steps=verbatim(text)
        self.assertEqual(len(steps),40)
        self.assertEqual(" ".join(s.text for s in steps).split(),text.split())

    def test_guarded_uses_original_words_even_if_edits_are_approved(self):
        f=FakeFidelity("FAITHFUL",.9)
        def judge(p,k,steps):
            self.assertEqual(steps,STUDENT.splitlines())
            return result("HAS_ERROR",2,True)
        out=run_tutor(PROBLEM,KEY,STUDENT,math_verify=judge,initial_extraction=EDIT,fidelity=f)
        self.assertEqual(f.calls,1)
        self.assertEqual(out["action"],"CORRECT")
        s=out["student_step"]
        self.assertEqual(STUDENT[s["start"]:s["end"]],"8 - 2 = 5.")

    def test_verified_edits_runs_source_recheck_before_feedback(self):
        recorder=[]
        def judge(p,k,steps):
            recorder.append(steps)
            return result("NO_ERROR") if len(recorder)==1 else result("HAS_ERROR",2,True)
        out=run_tutor(PROBLEM,KEY,STUDENT,math_verify=judge,initial_extraction=EDIT,
                      fidelity=FakeFidelity("FAITHFUL",.9),policy="verified-edits")
        self.assertEqual([s[-1] for s in recorder],["8 - 2 = 6.","8 - 2 = 5."])
        self.assertEqual(out["action"],"CORRECT")
        self.assertNotIn("8 - 2 = 6",out["feedback"])

    def test_additional_cutoff_falls_back_to_source(self):
        out=run_tutor(PROBLEM,KEY,STUDENT,math_verify=lambda *a:result("NOT_SURE",2),
                      initial_extraction=EDIT,fidelity=FakeFidelity("FAITHFUL",.55),
                      policy="verified-edits",min_fidelity_score=.7)
        self.assertEqual(out["action"],"CLARIFY")
        self.assertEqual(out["usage"]["math_checks"],1)
        self.assertIn("8 - 2 = 5",out["feedback"])

    def test_invalid_parser_output_and_no_step_confirmation(self):
        out=run_tutor(PROBLEM,KEY,STUDENT,math_verify=lambda *a:result("HAS_ERROR",2),
                      extractor=lambda *a:{"steps":[EDIT["steps"][1]]})
        self.assertEqual(out["action"],"CLARIFY")
        self.assertEqual(out["trace"][0]["reason"],"invalid_or_unavailable_extraction")

    def test_provider_unavailable_returns_unresolved(self):
        def unavailable(*args):
            raise RuntimeError("provider error")
        out=run_tutor(PROBLEM,KEY,STUDENT,math_verify=unavailable)
        self.assertEqual(out["action"],"UNRESOLVED")

    def test_live_cli_with_mocked_hosted_calls(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"case.json"
            p.write_text(json.dumps(dict(problem=PROBLEM,answer_key=KEY,student=STUDENT)))
            calls=[]
            def backend(model,system,user,**kwargs):
                calls.append(user)
                if '"student_response"' in user:
                    return json.dumps({"steps":[{"source_quote":s} for s in STUDENT.splitlines()]}),{}
                return '{"first_error_step": 2}',{"cost_usd":.001,"latency_s":.1}
            with patch.dict("os.environ",{"OPENROUTER_API_KEY":"test"}), \
                 patch("tutor_verifier.llm.complete",side_effect=backend), \
                 patch("tutor_verifier.answer_key_judge.complete",side_effect=backend), \
                 patch("tutor_verifier.cli.output") as emit:
                self.assertEqual(main(["run",str(p)]),0)
                self.assertEqual(len(calls),4)                  # v3: one parse, three readings
                out=emit.call_args.args[0]
                self.assertEqual((out["action"],out["math"]["backing"]),("CORRECT","number check"))
                self.assertIn("Please recheck S2",out["feedback"])
                calls.clear()
                self.assertEqual(main(["run",str(p),"--rule","v1"]),0)
                self.assertEqual(len(calls),6)                  # v1: one parse, five readings
            self.assertEqual(emit.call_args.args[0]["action"],"CORRECT")

    def test_parser_may_return_bare_strings(self):
        steps=validate({"steps":STUDENT.splitlines()},STUDENT)
        self.assertEqual([s.source_quote for s in steps],STUDENT.splitlines())

    def test_failed_parse_falls_back_to_sentences_not_one_block(self):
        para="I started with 8 pencils. Then 8 - 2 = 5. So 5 are left."
        self.assertEqual([s.source_quote for s in sentence_split(para)],
                         ["I started with 8 pencils.","Then 8 - 2 = 5.","So 5 are left."])
        out=run_tutor(PROBLEM,KEY,para,math_verify=lambda *a:result("HAS_ERROR",2,True),
                      extractor=lambda *a:{"steps":"nonsense"})
        self.assertEqual((out["action"],out["student_step"]["source_quote"]),("CORRECT","Then 8 - 2 = 5."))
        self.assertEqual(out["trace"][0]["route"],"sentence_split")
        long=" ".join(f"Step {i} is {i}." for i in range(60))
        steps=sentence_split(long)
        self.assertLessEqual(len(steps),40)
        self.assertEqual("".join(long[s.start:s.end] for s in steps).replace(" ",""),long.replace(" ",""))

    def test_backing_reaches_the_result_and_softens_a_model_only_correction(self):
        def judge(backing):
            return lambda *a:dict(result("HAS_ERROR",2,True),backing=backing,extra_readings=False,replies=["x"])
        firm=run_tutor(PROBLEM,KEY,STUDENT,math_verify=judge("number check"))
        soft=run_tutor(PROBLEM,KEY,STUDENT,math_verify=judge("model only"))
        self.assertEqual((firm["action"],soft["action"]),("CORRECT","CORRECT"))
        self.assertEqual((firm["math"]["backing"],soft["math"]["backing"]),("number check","model only"))
        self.assertIn("Please recheck S2",firm["feedback"])
        self.assertIn("I think there may be a mistake in S2",soft["feedback"])
        self.assertIn("8 - 2 = 5",soft["feedback"])
        self.assertNotIn("replies",soft["math"])

    def test_loads_nested_bundle_and_normalizes_legacy_scores(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/"model";folder.mkdir()
            (folder/"fidelity_verifier.py").write_text(
                "class FidelityVerifier:\n"
                " @classmethod\n def load(cls,path,device=None): return cls()\n"
                " def predict(self,*args): return {'label':'FAITHFUL','scores':{'FAITHFUL':.8}}\n")
            self.assertEqual(find_bundle(tmp)[0],folder)
            self.assertEqual(FidelityBundle.load(tmp).predict(PROBLEM,STUDENT,EDIT)["decision_score"],.8)

    def test_ranking_export_prefers_ranker_over_phrase_feature_module(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/"verifier_bundle"
            folder.mkdir()
            (folder/"ranking_model.py").touch()
            (folder/"experiments_model.py").touch()
            self.assertEqual(find_bundle(tmp)[1].name,"ranking_model.py")

    def test_replay_matches_candidate_and_uses_original_vote(self):
        literal=[{"text":s,"source_quote":s} for s in STUDENT.splitlines()]
        edit=[literal[0],EDIT["steps"][1]]
        data=[dict(source_id="id",problem=PROBLEM,reference=KEY,student=STUDENT,split="test",kind="wrong",
                   variants=dict(verbatim={"pair_id":"v","gold_steps":[2],"steps":literal},
                                 number_changed={"pair_id":"e","gold_steps":[2],"steps":edit}))]
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);fixture=folder/"eval.gz";math=folder/"math.jsonl";fid=folder/"fid.csv";annotations=folder/"ann.csv"
            fixture.write_bytes(gzip.compress(json.dumps(data).encode()))
            math.write_text('\n'.join(json.dumps(r) for r in [
                         dict(id="id:verbatim",votes=[2]*5,number_check_step=2),
                         dict(id="id:number_changed",votes=[None]*5,number_check_step=None)]))
            with fid.open("w",newline="") as f:
                w=csv.writer(f);w.writerows([["pair_id","selected_label","selected_score","gold_label"],["e","FAITHFUL",.9,"UNFAITHFUL"]])
            with annotations.open("w",newline="") as f:
                w=csv.writer(f);w.writerows([["pair_id","problem","student","candidate_steps","label"],
                    ["e",PROBLEM,STUDENT,"S1: I started with 8 pencils.\nSource quote: I started with 8 pencils.\n\nS2: 8 - 2 = 6.\nSource quote: 8 - 2 = 5.","UNFAITHFUL"]])
            report=replay_results(fid,math,"test",fixture=fixture,annotation_csv=annotations)
        self.assertEqual(report["join_audit"]["paired_replays"],1)
        self.assertEqual(report["policies"]["guarded"]["math_checks"],1)
        self.assertEqual(report["policies"]["verified-edits"]["math_checks"],2)
        self.assertEqual(report["policies"]["verified-edits"]["correctly_localized_student_errors"],1)

if __name__=="__main__":
    unittest.main()
