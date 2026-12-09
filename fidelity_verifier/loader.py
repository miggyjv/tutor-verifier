"""Load trusted local fidelity verifier bundles (fidelity_verifier/bundle/ or a training run's export)."""
from contextlib import contextmanager
import importlib.util
import json
import sys
from pathlib import Path
from threading import RLock

ENTRY_POINTS = ("ranking_model.py", "experiments_model.py", "pipeline.py", "verifier.py", "fidelity_verifier.py")
_IMPORT_LOCK = RLock()

def find_bundle(root):
    path = Path(root).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Fidelity artifact folder does not exist: {path}")
    def entrypoint(folder):
        # The ranking export ships experiments_model.py as a feature dependency.
        return next((folder/name for name in ENTRY_POINTS if (folder/name).is_file()), None)

    candidates = [(folder, entrypoint(folder)) for folder in (path,path/"verifier_bundle",path/"model")]
    matches = [(folder,entry) for folder,entry in candidates if entry is not None]
    if len(matches) != 1:
        raise ValueError(f"Copy the complete verifier_bundle/ or model/ export to {path}. Found {len(matches)} candidate folders.")
    return matches[0]

@contextmanager
def export_imports(folder):
    # ranking_model imports the sibling experiments_model by its unqualified name.
    # Scope that import so different fitted exports can coexist in a process.
    names = ("experiments_model","evidence","pipeline","verifier","fidelity_verifier")
    with _IMPORT_LOCK:
        prior = {name:sys.modules.pop(name) for name in names if name in sys.modules}
        sys.path.insert(0,str(folder))
        try:
            yield
        finally:
            sys.path.remove(str(folder))
            for name in names:
                sys.modules.pop(name,None)
            sys.modules.update(prior)

class FidelityBundle:
    @classmethod
    def load(cls,path,device=None):
        folder,entry=find_bundle(path)
        spec=importlib.util.spec_from_file_location("_tutor_exported_fidelity",entry)
        module=importlib.util.module_from_spec(spec)
        try:
            with export_imports(folder):
                spec.loader.exec_module(module)
                external=module.FidelityVerifier.load(folder,device=device)
        except (ImportError, FileNotFoundError) as exc:
            raise RuntimeError(f"Cannot load {entry.name} from {folder}: {exc}. Install its requirements.txt and copy all files.") from exc
        return cls(folder,external)

    def __init__(self,folder,external):
        self.folder=folder
        self.external=external

    def predict(self,problem,student,extraction):
        result=self.external.predict(problem,student,extraction)
        if "decision_score" in result:
            return {**result,"decision_score":float(result["decision_score"])}
        return {"label":result["label"],"decision_score":float(result["scores"]["FAITHFUL"]),
                "threshold":None}

def read_metrics(path):
    """Summarize notebook metric exports while keeping dataset/run identities separate."""
    path=Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Results path does not exist: {path}")
    if path.is_file():
        paths=[path]
    else:
        paths=sorted(p for p in path.rglob("*.json") if p.name in (
            "test_metrics.json","metrics.json","verifier_metrics.json","processbench_metrics.json","initial_results.json","reported_metrics.json"))
    reports=[]
    for f in paths:
        record=json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(record,dict):
            raise ValueError(f"Expected a metric object in {f}")
        reports.append({"path":str(f.relative_to(path)) if path.is_dir() else f.name,"metrics":record})
    return reports
