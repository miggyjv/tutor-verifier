"""Exploration: what do verifier inputs look like, and how recoverable is the problem?

Prints 5 benchmark cases and 5 human segments, then dataset-wide stats:
- how often the first tutor burst mentions a number, per model
- how far back the latest PROBLEM_CHANGE marker is from the cut
- how often enrichment text sits in the last 20 context items
"""
import collections, random, statistics, sys, textwrap
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tutor_verifier.data import (load_jsonl, build_cases, has_math, is_enrichment,
                                 latest_problem_marker, tutor_bursts)

W = 110
def show(label, text, width=W):
    print(textwrap.fill(text.replace("\n", " / "), width=width, initial_indent=f"  {label}: ", subsequent_indent=" " * (len(label) + 4)))

if __name__ == "__main__":
    rng = random.Random(7)
    moments = load_jsonl("moments"); replays = load_jsonl("benchmark_520"); transcripts = load_jsonl("transcripts")
    plain = [r for r in replays if r["prompt_mode"] == "plain"]
    cases = build_cases(plain, moments, first_burst_only=True)

    print("=" * W); print("FIVE BENCHMARK CASES (plain prompt, first tutor burst)"); print("=" * W)
    for c in rng.sample([c for c in cases if has_math(c.burst.text)], 5):
        print(f"\n[{c.case_id}]  model={c.tutor_model}  context_items={len(c.context)}")
        dist, marker = latest_problem_marker(c.context)
        show("PROBLEM MARKER" + (f" ({dist} items back)" if dist is not None else ""), marker or "<none>")
        for item in c.context[-6:]:
            show(f"ctx {item['turn_number']} {item['role'][:3]}", item["text"][:300])
        show("TUTOR BURST", c.burst.text[:600])

    print("\n" + "=" * W); print("FIVE HUMAN SEGMENTS (real tutor turn containing a number, with 5 prior turns)"); print("=" * W)
    human_hits = []
    for t in transcripts:
        turns = t["turns"]
        for i, tr in enumerate(turns):
            if tr["role"].lower() == "tutor" and has_math(tr["text"]) and len(tr["text"]) > 40:
                human_hits.append((t["transcript_id"], i))
    for tid, i in rng.sample(human_hits, 5):
        t = next(x for x in transcripts if x["transcript_id"] == tid); turns = t["turns"]
        print(f"\n[{tid[:8]} turn {turns[i]['turn_number']}]")
        for tr in turns[max(0, i - 5):i]:
            show(f"ctx {tr['turn_number']} {tr['role'][:3]}", tr["text"][:200])
        show("HUMAN TUTOR", turns[i]["text"][:500])

    print("\n" + "=" * W); print("STATS"); print("=" * W)
    per_model = collections.defaultdict(lambda: [0, 0])
    for c in cases:
        per_model[c.tutor_model][1] += 1
        per_model[c.tutor_model][0] += has_math(c.burst.text)
    print("First tutor burst mentions a number (plain prompt):")
    for m, (k, n) in sorted(per_model.items()):
        print(f"  {m:32s} {k:4d}/{n}  ({100*k/n:.0f}%)")
    nb = [len(tutor_bursts(r["exchange"]["generated_turns"])) for r in plain]
    print(f"Tutor bursts per replay: median {statistics.median(nb)}, min {min(nb)}, max {max(nb)}")
    dists = [latest_problem_marker(m["context"])[0] for m in moments]
    none = sum(d is None for d in dists); have = [d for d in dists if d is not None]
    print(f"Moments with a PROBLEM_CHANGE marker anywhere in context: {len(have)}/{len(moments)}")
    if have:
        print(f"  items back from the cut: median {statistics.median(have)}, p75 {sorted(have)[int(.75*len(have))]}, max {max(have)}")
        print(f"  within last 50 items: {sum(d <= 50 for d in have)}/{len(have)}")
    recent_enrich = sum(any(is_enrichment(x["text"]) for x in m["context"][-20:]) for m in moments)
    print(f"Moments with any enrichment text in the last 20 items: {recent_enrich}/{len(moments)}")
    ctx_len = [len(m["context"]) for m in moments]
    print(f"Context length: median {statistics.median(ctx_len)}, max {max(ctx_len)}")
    print(f"Human tutor turns with a number and >40 chars: {len(human_hits)} across {len(transcripts)} transcripts")
