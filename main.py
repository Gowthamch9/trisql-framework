"""
main.py — Run Phase 1 evaluation against Spider dev set

Usage:
    # Quick sanity check (first 20 examples only):
    python main.py --max-examples 20

    # Easy questions only (fastest to validate changes):
    python main.py --difficulty easy

    # Full dev set evaluation (1034 examples, ~$5–10 in API cost):
    python main.py

    # Save results and specify model:
    python main.py --output results/my_run.json --model claude-sonnet-4-20250514
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_spider
from src.pipeline import NaivePipeline
from src.evaluator import run_evaluation, print_report


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1 — Naive Text2SQL baseline evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--spider-root",
        default="data/spider",
        help="Root directory of Spider dataset (default: data/spider)",
    )
    parser.add_argument(
        "--split",
        default="dev",
        choices=["train", "dev"],
        help="Dataset split to evaluate (default: dev)",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Limit number of examples (useful for quick testing)",
    )
    parser.add_argument(
        "--difficulty",
        default=None,
        choices=["easy", "medium", "hard", "extra"],
        help="Filter by difficulty level",
    )
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-20250514",
        help="Claude model to use",
    )
    parser.add_argument(
        "--output",
        default="results/phase1_baseline.json",
        help="Path to save full results JSON",
    )
    parser.add_argument(
        "--schema-style",
        default="create_table",
        choices=["create_table", "markdown"],
        help="Schema format to include in prompt",
    )
    args = parser.parse_args()

    # Verify API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        print("  export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    # Load examples
    print(f"Loading Spider {args.split} set from {args.spider_root}...")
    examples = load_spider(
        args.spider_root,
        split=args.split,
        max_examples=args.max_examples,
    )

    if args.difficulty:
        before = len(examples)
        examples = [e for e in examples if e.difficulty == args.difficulty]
        print(f"Filtered to '{args.difficulty}': {len(examples)}/{before} examples")

    # Estimate cost (rough: ~800 prompt tokens avg for Spider)
    avg_prompt_tokens = 900
    cost_per_1k_input = 0.003   # claude-sonnet approximate
    cost_per_1k_output = 0.015
    est_cost = len(examples) * (avg_prompt_tokens * cost_per_1k_input / 1000 + 150 * cost_per_1k_output / 1000)
    print(f"Estimated API cost: ~${est_cost:.2f} ({len(examples)} examples)")
    print(f"Model: {args.model} | Schema style: {args.schema_style}")

    if len(examples) > 100:
        confirm = input("\nProceed? [y/N] ").strip().lower()
        if confirm != "y":
            print("Aborted.")
            sys.exit(0)

    # Build pipeline and run
    pipeline = NaivePipeline(
        model=args.model,
        schema_style=args.schema_style,
    )

    metrics = run_evaluation(
        pipeline=pipeline,
        examples=examples,
        output_path=args.output,
    )

    print_report(metrics, phase_name="Phase 1 — Naive Single-Prompt Baseline")


if __name__ == "__main__":
    main()
