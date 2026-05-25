"""Run debates on every topic in `data/topics.txt`, with eval, and tabulate.

Usage:
    uv run python scripts/compare_variants.py                   # both variants (default)
    uv run python scripts/compare_variants.py --variant shared  # one variant only
    uv run python scripts/compare_variants.py --topics-file other_topics.txt

Each debate is run end-to-end (including LLM judges and LangSmith feedback
posting). Full per-debate results are appended to data/eval_results.jsonl
by `run_evals` — this script just orchestrates and prints a compact summary.
"""
from __future__ import annotations

import argparse
import time
import uuid
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from debate.evals.runner import EvalResult, run_evals
from debate.orchestration.runner import stream_debate

TOPICS_PATH = Path(__file__).resolve().parents[1] / "data" / "topics.txt"


def _run_one(topic: str, variant: str) -> EvalResult:
    root_run_id = uuid.uuid4()
    messages = []
    for msg in stream_debate(topic, variant=variant, run_id=root_run_id):
        messages.append(msg)
    return run_evals(
        topic=topic, variant=variant, messages=messages, root_run_id=root_run_id
    )


def _format_row(topic: str, variant: str, r: EvalResult, elapsed: float) -> str:
    if r.skipped:
        return f"  [skip]  {variant:9}  {topic[:55]:55}  (sampled out, {elapsed:.1f}s)"
    pc_adv = r.position_consistency["advocate"]["score"]
    pc_skp = r.position_consistency["skeptic"]["score"]
    div = r.argument_diversity["score"]
    bal = r.synthesis_balance["score"]
    flag = " !! " if r.is_candidate else "    "
    return (
        f"{flag}{variant:9}  {topic[:55]:55}  "
        f"adv={pc_adv:.2f}  skp={pc_skp:.2f}  div={div:.2f}  bal={bal:.2f}  "
        f"({elapsed:.1f}s)"
    )


def _print_summary(by_variant: dict[str, list[EvalResult]]) -> None:
    if not by_variant:
        return
    print()
    print("=" * 110)
    print("AVERAGES BY VARIANT")
    print("=" * 110)
    for variant, results in by_variant.items():
        results = [r for r in results if not r.skipped]
        if not results:
            continue
        n = len(results)
        avg_adv = sum(r.position_consistency["advocate"]["score"] for r in results) / n
        avg_skp = sum(r.position_consistency["skeptic"]["score"] for r in results) / n
        avg_div = sum(r.argument_diversity["score"] for r in results) / n
        avg_bal = sum(r.synthesis_balance["score"] for r in results) / n
        candidates = sum(1 for r in results if r.is_candidate)
        print(
            f"  {variant:9}  n={n}  "
            f"avg_adv={avg_adv:.2f}  avg_skp={avg_skp:.2f}  "
            f"avg_div={avg_div:.2f}  avg_bal={avg_bal:.2f}  "
            f"candidates={candidates}/{n}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=["isolated", "shared", "both"],
        default="both",
        help="Which delegation mode(s) to run (default: both).",
    )
    parser.add_argument(
        "--topics-file",
        type=Path,
        default=TOPICS_PATH,
        help="Path to a file with one topic per line.",
    )
    args = parser.parse_args()

    load_dotenv(override=True)

    topics = [
        line.strip()
        for line in args.topics_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    variants = ["isolated", "shared"] if args.variant == "both" else [args.variant]
    total = len(topics) * len(variants)

    print(
        f"Running {len(topics)} topic(s) × {len(variants)} variant(s) = {total} debate(s)\n"
    )

    by_variant: dict[str, list[EvalResult]] = defaultdict(list)
    for i, topic in enumerate(topics, start=1):
        for variant in variants:
            t0 = time.monotonic()
            try:
                result = _run_one(topic, variant)
                elapsed = time.monotonic() - t0
                by_variant[variant].append(result)
                print(_format_row(topic, variant, result, elapsed))
            except Exception as exc:
                elapsed = time.monotonic() - t0
                print(
                    f"  [ERR]   {variant:9}  {topic[:55]:55}  "
                    f"{type(exc).__name__}: {exc}  ({elapsed:.1f}s)"
                )

    _print_summary(by_variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
