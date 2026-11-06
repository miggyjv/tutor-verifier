"""Loading and shaping TutorMoments-Preview records for the verifier.

Vocabulary used across the project:
- context: list of {turn_number, role, text} items preceding a cut. Whiteboard enrichments
  appear inside it as bracketed text, e.g. "[PROBLEM_CHANGE: ...] The whiteboard shows ...".
- burst: a maximal run of consecutive TUTOR lines in a replay. One burst is one tutor message
  and is the unit the verifier checks. (The dataset stores each sentence group as its own
  line, so "3 tutor turns" in the paper is really 3 bursts.)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
REPO = "allenai/tutormoments-preview"

ENRICHMENT_RE = re.compile(r"^\[(PROBLEM_CHANGE|SCREEN_UPDATE|SCREEN_INTERACTION|PAUSE)[^\]]*\]")
PROBLEM_RE = re.compile(r"^\[PROBLEM_CHANGE[^\]]*\]")
NUMBER_WORDS = r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|half|third|quarter|fourth|fifth|eighth|tenth"
MATH_RE = re.compile(rf"\d|\b(?:{NUMBER_WORDS})s?\b", re.IGNORECASE)


def _fetch(filename: str) -> Path:
    return Path(hf_hub_download(REPO, filename, repo_type="dataset", cache_dir=str(CACHE)))


def load_jsonl(subset: str) -> list[dict]:
    with open(_fetch(f"{subset}.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_schema(subset: str) -> dict:
    with open(_fetch(f"{subset}.schema.json")) as f:
        return json.load(f)


def moment_id_for(replay: dict) -> str:
    return "balanced_520:" + replay["scenario_id"]


def is_enrichment(text: str) -> bool:
    return bool(ENRICHMENT_RE.match(text))


def is_problem_marker(text: str) -> bool:
    return bool(PROBLEM_RE.match(text))


def has_math(text: str) -> bool:
    """Cheap filter: does this line mention a digit or a number word?"""
    return bool(MATH_RE.search(text))


@dataclass
class Burst:
    turn_numbers: list[int]
    text: str  # lines joined with newlines
    index: int  # 0 = first tutor burst of the replay


def tutor_bursts(generated_turns: list[dict]) -> list[Burst]:
    bursts: list[Burst] = []
    cur: list[dict] = []
    for t in generated_turns:
        if t["role"].upper() == "TUTOR":
            cur.append(t)
        elif cur:
            bursts.append(_mk(cur, len(bursts)))
            cur = []
    if cur:
        bursts.append(_mk(cur, len(bursts)))
    return bursts


def _mk(lines: list[dict], idx: int) -> Burst:
    return Burst([l["turn_number"] for l in lines], "\n".join(l["text"] for l in lines), idx)


@dataclass
class Case:
    """One verifier input: context + one tutor burst, plus bookkeeping."""
    case_id: str
    moment_id: str
    tutor_model: str
    prompt_mode: str
    burst_index: int
    context: list[dict]
    prior_generated: list[dict]  # generated turns before this burst (synthetic student etc.)
    burst: Burst
    source: str = "benchmark"  # or "human"
    meta: dict = field(default_factory=dict)

    def full_context(self) -> list[dict]:
        return self.context + self.prior_generated


def build_cases(replays: list[dict], moments: list[dict], first_burst_only: bool = True) -> list[Case]:
    by_id = {m["id"]: m for m in moments}
    cases: list[Case] = []
    for r in replays:
        m = by_id[moment_id_for(r)]
        gt = r["exchange"]["generated_turns"]
        bursts = tutor_bursts(gt)
        for b in bursts:
            if first_burst_only and b.index > 0:
                break
            first_tn = b.turn_numbers[0]
            prior = [t for t in gt if t["turn_number"] < first_tn]
            cases.append(Case(
                case_id=f"{r['cell']}__{r['scenario_id'][:8]}__b{b.index}",
                moment_id=m["id"], tutor_model=r["tutor_model"], prompt_mode=r["prompt_mode"],
                burst_index=b.index, context=m["context"], prior_generated=prior, burst=b,
            ))
    return cases


def latest_problem_marker(context: list[dict]) -> tuple[int | None, str | None]:
    """(items from the cut, text) of the most recent PROBLEM_CHANGE item, or (None, None)."""
    for dist, item in enumerate(reversed(context)):
        if is_problem_marker(item["text"]):
            return dist, item["text"]
    return None, None
