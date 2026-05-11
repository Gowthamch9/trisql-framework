"""
run_eval.py — Phase 5: Full Spider benchmark evaluation

This is the final piece of our TriSQL framework.
It runs all 1034 Spider dev questions through our complete pipeline
and produces a research-quality report card.

How to run:

    # Quick test — first 20 questions only (5-10 minutes)
    python run_eval.py --max 20

    # One difficulty level only
    python run_eval.py --difficulty easy

    # Full evaluation — all 1034 questions (several hours on CPU)
    python run_eval.py

Results are saved to: results/spider_eval.json
"""

import os
import sys
import json
import argparse
import time
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_spider
from src.pipeline import NaivePipeline


# ------------------------------------------------------------------ #
# Difficulty labels — Spider uses these exact words                   #
# ------------------------------------------------------------------ #
DIFFICULTIES = ["easy", "medium", "hard", "extra"]


def run_evaluation(args):

    # ---------------------------------------------------------------- #
    # Step 1 — Load Spider questions                                   #
    # ---------------------------------------------------------------- #
    print("=" * 60)
    print("PHASE 5 — Spider Benchmark Evaluation")
    print("=" * 60)
    print(f"\nLoading Spider dev set from {args.spider_root}...")

    examples = load_spider(
        spider_root=args.spider_root,
        split="dev",
        max_examples=args.max,
    )

    # Filter by difficulty if requested
    if args.difficulty:
        before   = len(examples)
        examples = [e for e in examples if e.difficulty == args.difficulty]
        print(f"Filtered to '{args.difficulty}': {len(examples)} of {before} questions")

    print(f"Total questions to evaluate: {len(examples)}")
    print(f"Saving results to: {args.output}")
    print()

    # ---------------------------------------------------------------- #
    # Step 2 — Start the pipeline                                      #
    # ---------------------------------------------------------------- #
    print("Starting pipeline (make sure ollama serve is running)...")
    pipeline = NaivePipeline(
        use_schema_selector=True,
        use_structured_gen=True,
        use_refiner=True,
    )
    print("Pipeline ready!\n")

    # ---------------------------------------------------------------- #
    # Step 3 — Run each question                                       #
    # ---------------------------------------------------------------- #

    # Counters for scoring
    total      = 0
    correct    = 0
    executed   = 0
    by_diff    = defaultdict(lambda: {"total": 0, "correct": 0})

    # Store all results for the JSON file
    all_results = []
    failures    = []

    start_time = time.time()

    for i, example in enumerate(examples, 1):

        # Progress indicator — print every question
        print(f"\n[{i}/{len(examples)}] DB: {example.db_id} | "
              f"Difficulty: {example.difficulty}")
        print(f"Q: {example.question}")

        # Skip if database file is missing
        if not os.path.exists(example.db_path):
            print(f"  SKIP — database file not found: {example.db_path}")
            continue

        # Run the full pipeline
        result = pipeline.run(
            question=example.question,
            gold_sql=example.gold_sql,
            db_id=example.db_id,
            db_path=example.db_path,
        )

        # Update counters
        total  += 1
        if result.executed:
            executed += 1
        if result.execution_match:
            correct += 1
            by_diff[example.difficulty]["correct"] += 1

        by_diff[example.difficulty]["total"] += 1

        # Print result for this question
        status = "✓" if result.execution_match else "✗"
        print(f"  {status} | Complexity: {result.complexity.upper()} | "
              f"Attempts: {result.attempts} | "
              f"Latency: {result.latency_ms:.0f}ms")

        if not result.execution_match:
            print(f"  Predicted: {result.predicted_sql}")
            print(f"  Gold:      {result.gold_sql}")
            if result.error_message:
                print(f"  Error:     {result.error_message}")

        # Running score every 10 questions
        if i % 10 == 0:
            running_ex = correct / total if total > 0 else 0
            elapsed    = time.time() - start_time
            remaining  = (elapsed / i) * (len(examples) - i)
            print(f"\n  --- Running score: {correct}/{total} "
                  f"({running_ex:.1%} EX) | "
                  f"Est. remaining: {remaining/60:.0f} min ---\n")

        # Store result record
        record = {
            "question":      example.question,
            "db_id":         example.db_id,
            "difficulty":    example.difficulty,
            "gold_sql":      example.gold_sql,
            "predicted_sql": result.predicted_sql,
            "executed":      result.executed,
            "correct":       result.execution_match,
            "complexity":    result.complexity,
            "attempts":      result.attempts,
            "latency_ms":    round(result.latency_ms, 1),
            "error":         result.error_message,
        }
        all_results.append(record)

        # Keep track of failures for analysis
        if not result.execution_match:
            failures.append(record)

        # Save progress every 50 questions
        # This means if something crashes, you don't lose everything
        if i % 50 == 0:
            _save_results(args.output, all_results, correct, total,
                         executed, by_diff, failures)
            print(f"  Progress saved to {args.output}")

    # ---------------------------------------------------------------- #
    # Step 4 — Final save and report                                   #
    # ---------------------------------------------------------------- #
    _save_results(args.output, all_results, correct, total,
                 executed, by_diff, failures)

    _print_report(correct, total, executed, by_diff,
                 time.time() - start_time)


# ------------------------------------------------------------------ #
# Save results to JSON                                                 #
# ------------------------------------------------------------------ #

def _save_results(output_path, all_results, correct, total,
                  executed, by_diff, failures):
    """Saves full results to a JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    summary = {
        "timestamp":          datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total":              total,
        "correct":            correct,
        "executed":           executed,
        "execution_accuracy": round(correct / total, 4) if total > 0 else 0,
        "executability_rate": round(executed / total, 4) if total > 0 else 0,
        "by_difficulty": {
            diff: {
                "total":   info["total"],
                "correct": info["correct"],
                "ex":      round(info["correct"] / info["total"], 4)
                           if info["total"] > 0 else 0
            }
            for diff, info in by_diff.items()
        }
    }

    output = {
        "summary":    summary,
        "failures":   failures[:100],  # save first 100 failures for analysis
        "all_results": all_results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)


# ------------------------------------------------------------------ #
# Print final report card                                             #
# ------------------------------------------------------------------ #

def _print_report(correct, total, executed, by_diff, elapsed_s):
    """Prints a clean final report card."""

    ex_overall = correct / total if total > 0 else 0

    print("\n" + "=" * 60)
    print("  FINAL REPORT — TriSQL Framework on Spider Dev Set")
    print("=" * 60)

    print(f"\nOverall Execution Accuracy (EX):  {ex_overall:.1%}")
    print(f"Executability Rate:               {executed/total:.1%}")
    print(f"Total questions:                  {total}")
    print(f"Correct answers:                  {correct}")
    print(f"Total time:                       {elapsed_s/60:.1f} minutes")

    print("\nBreakdown by difficulty:")
    print(f"  {'Difficulty':<12} {'Total':>6} {'Correct':>8} {'EX':>8}")
    print(f"  {'-'*36}")

    for diff in DIFFICULTIES:
        info = by_diff.get(diff, {"total": 0, "correct": 0})
        if info["total"] > 0:
            ex = info["correct"] / info["total"]
            print(f"  {diff.capitalize():<12} {info['total']:>6} "
                  f"{info['correct']:>8} {ex:>8.1%}")

    print("\nWhat these numbers mean:")
    if ex_overall >= 0.60:
        print("  Excellent! Your framework is performing very well.")
    elif ex_overall >= 0.45:
        print("  Good result for a local CPU-based model.")
        print("  With a GPU or fine-tuned model this would be much higher.")
    elif ex_overall >= 0.30:
        print("  Reasonable for a first framework on local hardware.")
        print("  The architecture is sound — the LLM is the bottleneck.")
    else:
        print("  Lower than expected — check that ollama serve is running")
        print("  and that sqlcoder downloaded correctly.")

    print("\nResults saved — open results/spider_eval.json to see")
    print("every question, prediction, and failure detail.")
    print("=" * 60)


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 5 — Evaluate TriSQL framework on Spider benchmark"
    )
    parser.add_argument(
        "--spider-root",
        default="data/spider",
        help="Path to Spider dataset folder (default: data/spider)"
    )
    parser.add_argument(
        "--max",
        type=int,
        default=None,
        help="Max number of questions to run (default: all 1034)"
    )
    parser.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard", "extra"],
        default=None,
        help="Only run questions of this difficulty level"
    )
    parser.add_argument(
        "--output",
        default="results/spider_eval.json",
        help="Where to save results (default: results/spider_eval.json)"
    )

    args = parser.parse_args()
    run_evaluation(args)
