"""What every experiment shares: test sets, one-paragraph turns, scoring, a resumable cache, and the budget ledger.

Scoring (by tutoring action, as in the reported results)
  correct action    CONFIRM on a valid solution, or CORRECT on the labelled first wrong step
  wrong correction  CORRECT on a valid solution, or on another step
  clarify           CLARIFY
  missed            CONFIRM on a solution with a mistake
A CORRECT counts as on the labelled step only when at least half of the pointed-at student span lies inside it.
Intervals are 95% bootstrap intervals resampling whole problems.

Budget: every model call an experiment makes is added to outputs/ledger.json. A run that would push the total
past TV_BUDGET_USD (default 20) refuses to start, and stops submitting work once the ledger reaches the budget.
"""
from __future__ import annotations
import hashlib, json, os, random, threading, time
from pathlib import Path

from dotenv import load_dotenv

from data import loaders as S

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")                          # OPENROUTER_API_KEY, TV_BUDGET_USD, TV_OPUS_MODEL
OUTPUTS = ROOT / "experiments" / "outputs"          # gitignored: per-turn rows (ids only, but keep them local)
RESULTS = ROOT / "experiments" / "results"          # committed: aggregate metrics
SEED = 224
MR_TEST_TURNS = 400
SPLITS = ("test", "pb_held", "mr_test", "calibrate", "pb_dev", "mr_reserve", "tune")
GOOD, BAD_CORRECTION = ("confirm_valid", "correct_right_step"), ("correct_wrong_step", "false_correct_valid")


# ---------------------------------------------------------------------------------------------------- test sets

def load_split(split: str) -> list[dict]:
    """StepVerify tune/calibrate/test; ProcessBench GSM8K halved by problem (pb_dev, pb_held); MR-GSM8K problems
    in neither (mr_test, about 400 turns, and mr_reserve)."""
    if split.startswith("hard_"):
        from data import hard
        return hard.load(split)
    if split in ("mr_test", "mr_reserve"):
        items = S.load_items("mr_gsm8k")
        keys = sorted({it["problem_key"] for it in items})
        random.Random(SEED).shuffle(keys)
        size, test = {}, set()
        for it in items:
            size[it["problem_key"]] = size.get(it["problem_key"], 0) + 1
        for k in keys:
            if sum(size[x] for x in test) >= MR_TEST_TURNS:
                break
            test.add(k)
        return [it for it in items if (it["problem_key"] in test) == (split == "mr_test")]
    if split in ("pb_dev", "pb_held"):
        items = S.load_items("processbench")
        keys = sorted({it["problem_key"] for it in items})
        random.Random(SEED).shuffle(keys)
        dev = set(keys[: len(keys) // 2])
        return [it for it in items if (it["problem_key"] in dev) == (split == "pb_dev")]
    return S.load_items(split)


def as_turn(it: dict) -> dict:
    """The dataset's steps joined into ONE paragraph (so the parser must find the boundaries), with each gold
    step's character span."""
    steps = [s.strip() for s in it["steps"]]
    student = " ".join(steps)
    spans, c = [], 0
    for s in steps:
        a = student.index(s, c)
        spans.append((a, a + len(s)))
        c = a + len(s)
    return {**it, "student": student, "gold_spans": spans}


def teacher_sets() -> dict:
    """StepVerify: every step any teacher picked for the same wrong solution. {item id: [0-based steps]}."""
    if not S.RAW.exists():
        print("data/raw/stepverify.json is missing: skipping the any-teacher rates (python -m data.download)")
        return {}
    raw = json.loads(S.RAW.read_text())
    groups = {}
    for i, r in enumerate(raw):
        k = (S.norm(r["problem"]), tuple(S.norm(x) for x in r["student_incorrect_solution"]))
        groups.setdefault(k, []).append((i, r["incorrect_index"]))
    return {f"sv{i:04d}-wrong": sorted({g for _, g in m}) for m in groups.values() for i, _ in m}


# ---------------------------------------------------------------------------------------------------- scoring

def hit(span, gold_spans, gold) -> bool:
    if not span or gold is None or gold >= len(gold_spans):
        return False
    a, b = span
    ga, gb = gold_spans[gold]
    ov = max(0, min(b, gb) - max(a, ga))
    return ov > 0 and ov / max(b - a, 1) >= 0.5


def outcome(row: dict, golds=None) -> str:
    wrong, a = row["gold_first_error"] is not None, row["action"]
    if a == "CONFIRM":
        return "false_confirm_wrong" if wrong else "confirm_valid"
    if a == "CORRECT":
        if not wrong:
            return "false_correct_valid"
        return "correct_right_step" if any(hit(row["student_step"], row["gold_spans"], g)
                                           for g in (golds or [row["gold_first_error"]])) else "correct_wrong_step"
    if a == "CLARIFY":
        return "clarify_wrong" if wrong else "clarify_valid"
    return "unresolved"


def interval(labels, groups, wanted, B=2000, seed=0):
    by = {}
    for lab, g in zip(labels, groups):
        by.setdefault(g, []).append(lab in wanted)
    keys, rng, out = sorted(by), random.Random(seed), []
    for _ in range(B):
        pick = [by[rng.choice(keys)] for _ in keys]
        out.append(sum(map(sum, pick)) / sum(map(len, pick)))
    out.sort()
    return [round(out[int(.025 * B)], 4), round(out[int(.975 * B)], 4)]


def summarize(rows: list[dict], any_teacher: dict | None = None) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    labs = [outcome(r) for r in rows]
    groups = [r.get("problem_key", r["id"]) for r in rows]
    share = lambda L, wanted: round(sum(l in wanted for l in L) / n, 4)
    m = {"n": n, "valid": sum(r["gold_first_error"] is None for r in rows),
         "correct_action": share(labs, GOOD), "correct_action_ci95": interval(labs, groups, GOOD),
         "wrong_corrections": share(labs, BAD_CORRECTION),
         "wrong_corrections_ci95": interval(labs, groups, BAD_CORRECTION),
         "valid_corrected": labs.count("false_correct_valid"),
         "clarify": share(labs, ("clarify_valid", "clarify_wrong")), "missed": share(labs, ("false_confirm_wrong",)),
         "unresolved": share(labs, ("unresolved",)),
         "cost_per_turn_usd": round(sum(r.get("cost_usd", 0.0) for r in rows) / n, 6),
         "total_cost_usd": round(sum(r.get("cost_usd", 0.0) for r in rows), 4)}
    lat = sorted(r.get("latency_s", 0.0) for r in rows)
    m["median_latency_s"], m["p90_latency_s"] = round(lat[n // 2], 2), round(lat[int(.9 * n)], 2)
    if any_teacher:
        at = [outcome(r, any_teacher.get(r["id"])) for r in rows]
        m["correct_action_any_teacher"] = share(at, GOOD)
        m["wrong_corrections_any_teacher"] = share(at, BAD_CORRECTION)
    m["labels"] = {k: labs.count(k) for k in sorted(set(labs))}
    return m


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired successes."""
    from math import comb
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    k, n = min(only_a, only_b), only_a + only_b
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"only_first": only_a, "only_second": only_b, "p": p}


# ---------------------------------------------------------------------------------------------------- files

def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class JsonlCache:
    """A dict persisted as JSON lines: resumable, thread-safe, append-only."""

    def __init__(self, path: Path):
        self.path, self.lock, self.data = Path(path), threading.Lock(), {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self.data[row["key"]] = row["value"]
                except (ValueError, KeyError):
                    continue

    def get(self, key):
        return self.data.get(key)

    def __contains__(self, key):
        return key in self.data

    def put(self, key, value):
        with self.lock:
            self.data[key] = value
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False, default=str) + "\n")


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- budget

class Budget:
    """Running total of what experiments have spent, kept in outputs/ledger.json."""

    def __init__(self, limit: float | None = None, path: Path = OUTPUTS / "ledger.json"):
        self.limit = float(limit if limit is not None else os.environ.get("TV_BUDGET_USD", 20))
        self.path, self.lock = path, threading.Lock()
        self.state = json.loads(path.read_text()) if path.exists() else {"spent_usd": 0.0, "runs": []}

    @property
    def spent(self) -> float:
        return self.state["spent_usd"]

    def remaining(self) -> float:
        return self.limit - self.spent

    def check(self, estimate: float, what: str, force: bool = False):
        print(f"{what}: estimated ${estimate:.2f}; spent so far ${self.spent:.2f} of ${self.limit:.2f}")
        if self.spent + estimate > self.limit and not force:
            raise SystemExit(f"Refusing: this would exceed the ${self.limit:.0f} budget. Raise TV_BUDGET_USD, "
                             f"run a smaller --limit, or pass --force.")

    def add(self, usd: float):
        if not usd:
            return
        with self.lock:
            self.state["spent_usd"] = round(self.state["spent_usd"] + float(usd), 6)
            self._save()

    def exhausted(self) -> bool:
        return self.spent >= self.limit

    def record_run(self, what: str, usd: float):
        with self.lock:
            self.state["runs"].append({"what": what, "usd": round(usd, 4), "at": time.strftime("%Y-%m-%d %H:%M")})
            self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.path)
