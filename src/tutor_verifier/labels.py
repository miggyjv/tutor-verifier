"""Hand labels: data/labels/*.jsonl, one line per (case, claim). See rubric section 6."""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional
from .data import ROOT

LABELS = ROOT / "data" / "labels"
STATUSES = {"correct", "incorrect", "follows_from_error", "unresolved"}


@dataclass
class Label:
    case_id: str
    claim_id: str
    status: str
    labeler: str
    note: str = ""
    error_type: Optional[str] = None  # for synthetic cases: the injected type

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"bad status {self.status!r} for {self.case_id}/{self.claim_id}")


def read(path: Path) -> list[Label]:
    return [Label(**json.loads(l)) for l in path.read_text().splitlines() if l.strip()]


def read_all(folder: Path = LABELS) -> list[Label]:
    out: list[Label] = []
    for p in sorted(folder.glob("*.jsonl")):
        out += read(p)
    return out


def write(path: Path, labels: Iterable[Label]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(asdict(l)) for l in labels) + "\n")


def agreement(a: list[Label], b: list[Label]) -> dict:
    """Per-status agreement between two labelers on the claims both labeled."""
    ka = {(l.case_id, l.claim_id): l.status for l in a}
    kb = {(l.case_id, l.claim_id): l.status for l in b}
    both = sorted(set(ka) & set(kb))
    agree = sum(ka[k] == kb[k] for k in both)
    per = {}
    for s in sorted(STATUSES):
        ks = [k for k in both if ka[k] == s or kb[k] == s]
        per[s] = {"n": len(ks), "agree": sum(ka[k] == kb[k] for k in ks)}
    return {"n": len(both), "agree": agree, "rate": agree / len(both) if both else None, "per_status": per}
