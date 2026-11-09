"""Sample the problem bank (docs/dataset.md section 1) and write data/problems/problems.jsonl.

  .venv/bin/python scripts/build_problems.py [--n-per-subject 50] [--seed 224]

MATH:   prealgebra + algebra, test split, levels 3-5, no [asy] figures, exactly one \\boxed answer.
U-MATH: differential_calc + integral_calc, has_image == False.
Deterministic given the seed; re-running overwrites the file with the same content.
"""
from __future__ import annotations
import argparse, random, sys
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tutor_verifier.problems import Problem, extract_boxed, save_problems, PROBLEMS_PATH  # noqa: E402

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
MATH_REPO, UMATH_REPO = "EleutherAI/hendrycks_math", "toloka/u-math"
MATH_SUBJECTS = ["prealgebra", "algebra"]
MATH_LEVELS = {"Level 3", "Level 4", "Level 5"}
UMATH_SUBJECTS = ["differential_calc", "integral_calc"]


def _dl(repo: str, filename: str) -> Path:
    return Path(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=str(CACHE)))


def math_problems(subject: str) -> list[Problem]:
    df = pd.read_parquet(_dl(MATH_REPO, f"{subject}/test-00000-of-00001.parquet"))
    out = []
    for i, r in df.iterrows():
        if r.level not in MATH_LEVELS or "[asy]" in r.problem or "[asy]" in r.solution:
            continue
        boxed = extract_boxed(r.solution)
        if len(boxed) != 1:
            continue
        out.append(Problem(id=f"math-{subject}-{i:04d}", source="MATH", source_id=f"{subject}/test/{i}",
                           subject=subject, level=r.level.split()[-1], problem=r.problem, answer=boxed[0],
                           reference_solution=r.solution))
    return out


def umath_problems(subject: str) -> list[Problem]:
    df = pd.read_parquet(_dl(UMATH_REPO, "data/test-00000-of-00001.parquet"))
    df = df[(df.subject == subject) & (df.has_image.astype(str) == "False")]
    return [Problem(id=f"umath-{r.uuid[:8]}", source="U-MATH", source_id=r.uuid, subject=subject, level=None,
                    problem=r.problem_statement, answer=r.golden_answer) for _, r in df.iterrows()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-subject", type=int, default=50)
    ap.add_argument("--seed", type=int, default=224)
    ap.add_argument("--out", type=Path, default=PROBLEMS_PATH)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    chosen: list[Problem] = []
    for subject in MATH_SUBJECTS + UMATH_SUBJECTS:
        pool = math_problems(subject) if subject in MATH_SUBJECTS else umath_problems(subject)
        pool.sort(key=lambda p: p.id)
        pick = rng.sample(pool, a.n_per_subject)
        chosen += sorted(pick, key=lambda p: p.id)
        print(f"{subject:18s} pool {len(pool):4d}  picked {len(pick)}")
    save_problems(chosen, a.out)
    print(f"wrote {len(chosen)} problems -> {a.out}")


if __name__ == "__main__":
    main()
