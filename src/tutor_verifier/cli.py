"""Local entry point for offline tests, artifact inspection, and live tutor turns."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys

from .answer_key_judge import verify
from .artifacts import FidelityBundle, find_bundle, read_metrics
from .controller import POLICIES, run_tutor
from .extraction import hosted_extract, validate
from .v3 import verify_v3
from .v4 import verify_v4


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return json.load(f)


def output(value):
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def demo_math(problem, answer_key, steps):
    # Deliberately limited scripted judge for the offline smoke turn.
    if "8 - 2 = 5" in " ".join(steps):
        n = next(i for i, step in enumerate(steps, 1) if "8 - 2 = 5" in step)
        return dict(
            verdict="HAS_ERROR",
            first_error_step=n,
            step_confirmed=True,
            confidence=1.0,
            votes=[n] * 5,
            number_check_step=n,
            cost_usd=0.0,
        )
    return dict(verdict="NOT_SURE", first_error_step=None, step_confirmed=False)


def demo():
    student = "I started with 8 pencils.\nI subtracted 2: 8 - 2 = 5."
    initial = {
        "steps": [
            {"source_quote": "I started with 8 pencils."},
            {
                "source_quote": "I subtracted 2: 8 - 2 = 5.",
                "text": "I subtracted 2: 8 - 2 = 6.",
            },
        ]
    }
    result = run_tutor(
        "I had 8 pencils and gave away 2. How many are left?",
        "8 - 2 = 6",
        student,
        math_verify=demo_math,
        initial_extraction=initial,
    )
    result["demo"] = "scripted offline math judge"
    return result


def live(args):
    from dotenv import load_dotenv

    load_dotenv()
    case = read_json(args.case)
    if not isinstance(case, dict) or any(
        not isinstance(case.get(key), str)
        for key in ("problem", "answer_key", "student")
    ):
        raise ValueError("Case JSON requires strings named problem, answer_key, and student.")

    math_model = args.math_model or os.getenv("TUTOR_MATH_MODEL", "qwen/qwen3.8-27b")
    parser_model = args.parser_model or os.getenv("TUTOR_PARSER_MODEL", "qwen/qwen3.5-9b")
    use_parser = (
        args.policy != "verbatim"
        and not args.no_parser
        and case.get("initial_extraction") is None
    )
    for model in [math_model] + ([parser_model] if use_parser else []):
        variable = "OPENROUTER_API_KEY" if "/" in model else "ANTHROPIC_API_KEY"
        if not os.getenv(variable):
            raise ValueError(f"Set {variable} in .env for model {model}. The demo runs offline.")

    bundle = (
        FidelityBundle.load(args.fidelity_bundle, args.device)
        if args.fidelity_bundle and args.policy != "verbatim"
        else None
    )
    extractor = (
        partial(hosted_extract, parser_model, allow_edits=args.policy == "verified-edits")
        if use_parser
        else None
    )
    if args.rule in ("v3", "v4"):   # v3: 3 readings, 2 more when unsettled. v4: starts with 1 (docs/math_verifier.md)
        math_verify = partial(verify_v4 if args.rule == "v4" else verify_v3, model=math_model, variant="key",
                              tag=args.tag)
    else:
        math_verify = partial(verify, model=math_model, variant="key", votes=args.votes)
    return run_tutor(
        case["problem"],
        case["answer_key"],
        case["student"],
        math_verify=math_verify,
        extractor=extractor,
        fidelity=bundle,
        initial_extraction=case.get("initial_extraction"),
        policy=args.policy,
        min_fidelity_score=args.min_fidelity_score,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("demo", help="Run a complete offline smoke turn with a scripted math judge.")

    run = actions.add_parser("run", help="Run a live tutor turn from a JSON case.")
    run.add_argument("case", type=Path)
    run.add_argument("--policy", choices=POLICIES, default="guarded")
    run.add_argument("--fidelity-bundle", type=Path)
    run.add_argument("--min-fidelity-score", type=float)
    run.add_argument("--device", choices=["cpu", "cuda"])
    run.add_argument("--math-model")
    run.add_argument("--parser-model")
    run.add_argument("--no-parser", action="store_true")
    run.add_argument("--rule", choices=("v3", "v4", "v1"), default="v3",
                     help="v3: fewer Clarify turns (default). v4: v3 that stops after one reading when code agrees "
                          "with it. v1: the poster rule, five readings plus the number check.")
    run.add_argument("--tag", action="store_true",
                     help="v3 and v4: also run the model-backed code check that can label a correction as tested.")
    run.add_argument("--votes", type=int, choices=(1, 3, 5), default=5, help="v1 only")

    artifacts = actions.add_parser(
        "artifacts", help="Inspect a local fidelity bundle or saved aggregate metrics."
    )
    artifacts.add_argument("--fidelity-bundle", type=Path)
    artifacts.add_argument("--load-bundle", action="store_true", help="Load weights for a trusted local export.")
    artifacts.add_argument("--results", type=Path)
    artifacts.add_argument("--score-case", type=Path, help="Score a JSON case with initial_extraction locally.")

    replay = actions.add_parser(
        "replay", help="Compare source-first and fidelity-gated routes using cached benchmark votes."
    )
    replay.add_argument("--fidelity-predictions", type=Path, required=True)
    replay.add_argument("--math-predictions", type=Path, required=True)
    replay.add_argument("--annotation-csv", type=Path, help="Labeled CSV supplying the text for lean notebook exports.")
    replay.add_argument("--split", choices=("train", "dev", "test", "all"), default="test")

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = demo()
        elif args.command == "run":
            result = live(args)
        elif args.command == "replay":
            from .replay import replay_results

            result = replay_results(
                args.fidelity_predictions,
                args.math_predictions,
                args.split,
                annotation_csv=args.annotation_csv,
            )
        else:
            result = {}
            if args.fidelity_bundle:
                folder, entry = find_bundle(args.fidelity_bundle)
                result["bundle"] = {"folder": str(folder), "entry_point": entry.name}
                if args.load_bundle or args.score_case:
                    bundle = FidelityBundle.load(folder, device="cpu")
                    result["bundle"]["load_check"] = "passed"
                    if args.score_case:
                        case = read_json(args.score_case)
                        steps = validate(case["initial_extraction"], case["student"])
                        extraction = {"steps": [step.payload() for step in steps]}
                        result["bundle"]["prediction"] = bundle.predict(
                            case["problem"], case["student"], extraction
                        )
            if args.results:
                result["reports"] = read_metrics(args.results)
            if not result or ((args.load_bundle or args.score_case) and not args.fidelity_bundle):
                parser.error("Provide --fidelity-bundle or --results. Loading requires a bundle.")

        output(result)
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"tutor-verifier: {exc}", file=sys.stderr)
        return 2