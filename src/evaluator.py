"""
evaluator.py — Execution accuracy evaluator

Runs the pipeline against Spider dev set examples and computes:
  - Overall Execution Accuracy (EX)
  - EX broken down by difficulty (easy / medium / hard / extra)
  - Executability rate (how often the SQL runs at all)
  - Average latency and token usage

This is your scoreboard. Every time you improve the pipeline,
run this and record your numbers.
"""

import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import List, Optional

from tabulate import tabulate
from tqdm import tqdm

from .data_loader import SpiderExample, load_spider
from .pipeline import NaivePipeline, PipelineResult


@dataclass
class EvalMetrics:
    total: int = 0
    executed: int = 0          # SQL ran without error
    correct: int = 0           # SQL returned correct result set
    by_difficulty: dict = field(default_factory=lambda: defaultdict(lambda: {"total": 0, "correct": 0}))
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    errors: List[dict] = field(default_factory=list)  # failed examples for inspection

    @property
    def execution_accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    @property
    def executability_rate(self) -> float:
        return self.executed / self.total if self.total > 0 else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total > 0 else 0.0

    @property
    def avg_prompt_tokens(self) -> float:
        return self.total_prompt_tokens / self.total if self.total > 0 else 0.0

    def difficulty_accuracy(self, diff: str) -> float:
        d = self.by_difficulty[diff]
        return d["correct"] / d["total"] if d["total"] > 0 else 0.0


def run_evaluation(
    pipeline: NaivePipeline,
    examples: List[SpiderExample],
    output_path: Optional[str] = None,
    max_errors_to_save: int = 50,
) -> EvalMetrics:
    """
    Evaluate the pipeline on a list of Spider examples.

    Args:
        pipeline:            the Text2SQL pipeline to evaluate
        examples:            list of SpiderExample objects
        output_path:         if set, saves full results JSON here
        max_errors_to_save:  cap on how many error examples to store in memory

    Returns:
        EvalMetrics object with all computed scores.
    """
    metrics = EvalMetrics()
    all_results: List[dict] = []

    print(f"\nRunning evaluation on {len(examples)} examples...")
    print(f"Model: {pipeline.model}\n")

    for ex in tqdm(examples, desc="Evaluating", unit="ex"):
        result: PipelineResult = pipeline.run(
            question=ex.question,
            gold_sql=ex.gold_sql,
            db_id=ex.db_id,
            db_path=ex.db_path,
        )

        # Accumulate metrics
        metrics.total += 1
        if result.executed:
            metrics.executed += 1
        if result.execution_match:
            metrics.correct += 1
            metrics.by_difficulty[ex.difficulty]["correct"] += 1
        metrics.by_difficulty[ex.difficulty]["total"] += 1

        metrics.total_latency_ms += result.latency_ms
        metrics.total_prompt_tokens += result.prompt_tokens
        metrics.total_completion_tokens += result.completion_tokens

        # Track errors for inspection
        if not result.execution_match and len(metrics.errors) < max_errors_to_save:
            metrics.errors.append({
                "question": ex.question,
                "db_id": ex.db_id,
                "difficulty": ex.difficulty,
                "gold_sql": ex.gold_sql,
                "predicted_sql": result.predicted_sql,
                "executed": result.executed,
                "error_message": result.error_message,
            })

        # Build full results record for JSON output
        all_results.append({
            "question": ex.question,
            "db_id": ex.db_id,
            "difficulty": ex.difficulty,
            "gold_sql": ex.gold_sql,
            "predicted_sql": result.predicted_sql,
            "executed": result.executed,
            "correct": result.execution_match,
            "error_message": result.error_message,
            "latency_ms": round(result.latency_ms, 1),
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        })

    # Save full results if requested
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "metrics": {
                        "execution_accuracy": round(metrics.execution_accuracy, 4),
                        "executability_rate": round(metrics.executability_rate, 4),
                        "avg_latency_ms": round(metrics.avg_latency_ms, 1),
                        "avg_prompt_tokens": round(metrics.avg_prompt_tokens, 1),
                    },
                    "results": all_results,
                },
                f,
                indent=2,
            )
        print(f"\nFull results saved → {output_path}")

    return metrics


def print_report(metrics: EvalMetrics, phase_name: str = "Phase 1 Baseline") -> None:
    """Print a clean, formatted evaluation report."""
    difficulties = ["easy", "medium", "hard", "extra"]

    print("\n" + "=" * 60)
    print(f"  EVALUATION REPORT — {phase_name}")
    print("=" * 60)

    # Overall metrics
    summary = [
        ["Execution Accuracy (EX)", f"{metrics.execution_accuracy:.1%}"],
        ["Executability Rate",      f"{metrics.executability_rate:.1%}"],
        ["Total examples",          str(metrics.total)],
        ["Correct",                 str(metrics.correct)],
        ["Avg latency",             f"{metrics.avg_latency_ms:.0f} ms"],
        ["Avg prompt tokens",       f"{metrics.avg_prompt_tokens:.0f}"],
    ]
    print(tabulate(summary, tablefmt="simple"))

    # By difficulty
    print("\nBreakdown by difficulty:")
    diff_rows = []
    for d in difficulties:
        info = metrics.by_difficulty[d]
        if info["total"] > 0:
            acc = info["correct"] / info["total"]
            diff_rows.append([d.capitalize(), info["total"], info["correct"], f"{acc:.1%}"])
    print(tabulate(diff_rows, headers=["Difficulty", "Total", "Correct", "EX"], tablefmt="simple"))

    # Show a few failures
    if metrics.errors:
        print(f"\nFirst 3 failures (of {len(metrics.errors)} recorded):")
        for i, err in enumerate(metrics.errors[:3]):
            print(f"\n  [{i+1}] {err['db_id']} | {err['difficulty']}")
            print(f"  Q: {err['question']}")
            print(f"  Gold:  {err['gold_sql']}")
            print(f"  Pred:  {err['predicted_sql']}")
            if err["error_message"]:
                print(f"  Error: {err['error_message']}")

    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Text2SQL pipeline on Spider dev set")
    parser.add_argument("--spider-root", default="data/spider", help="Path to Spider directory")
    parser.add_argument("--max-examples", type=int, default=None, help="Cap number of examples (for quick tests)")
    parser.add_argument("--difficulty", default=None, choices=["easy", "medium", "hard", "extra"], help="Filter by difficulty")
    parser.add_argument("--output", default="results/phase1_baseline.json", help="Save results to this JSON file")
    parser.add_argument("--model", default="claude-sonnet-4-20250514")
    args = parser.parse_args()

    examples = load_spider(args.spider_root, split="dev", max_examples=args.max_examples)
    if args.difficulty:
        examples = [e for e in examples if e.difficulty == args.difficulty]
        print(f"Filtered to {len(examples)} '{args.difficulty}' examples")

    pipeline = NaivePipeline(model=args.model)
    metrics = run_evaluation(pipeline, examples, output_path=args.output)
    print_report(metrics, phase_name="Phase 1 Naive Baseline")
