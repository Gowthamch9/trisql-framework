"""
data_loader.py — Spider dataset loader

Loads the Spider benchmark (train/dev/test splits) and provides
clean access to (question, gold_sql, db_id, db_path) tuples.

Download Spider from: https://yale-lily.github.io/spider
Expected layout after unzipping:
    data/spider/
        train_spider.json
        dev.json
        database/
            concert_singer/
                concert_singer.sqlite
            ...
"""

import json
import os
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SpiderExample:
    question: str
    gold_sql: str
    db_id: str
    db_path: str       # absolute path to the .sqlite file
    difficulty: str    # "easy" | "medium" | "hard" | "extra" (from Spider labels)
    question_toks: List[str] = None  # raw tokenization from Spider (optional)


def load_spider(
    spider_root: str,
    split: str = "dev",
    max_examples: Optional[int] = None,
) -> List[SpiderExample]:
    """
    Load Spider examples for the given split.

    Args:
        spider_root:  path to the spider/ directory (contains train_spider.json, dev.json)
        split:        "train" | "dev"
        max_examples: cap the number of examples (useful for quick testing)

    Returns:
        List of SpiderExample objects, one per question.
    """
    filename_map = {
        "train": "train_spider.json",
        "dev": "dev.json",
    }
    if split not in filename_map:
        raise ValueError(f"split must be one of {list(filename_map.keys())}, got '{split}'")

    json_path = os.path.join(spider_root, filename_map[split])
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"Spider {split} file not found at {json_path}\n"
            f"Download Spider from https://yale-lily.github.io/spider and unzip to {spider_root}"
        )

    db_root = os.path.join(spider_root, "database")

    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    examples = []
    for item in raw:
        db_id = item["db_id"]
        db_path = os.path.join(db_root, db_id, f"{db_id}.sqlite")

        # Spider dev set includes difficulty labels; train set may not always
        difficulty = item.get("query_toks_no_value", [])
        difficulty = item.get("difficulty", _estimate_difficulty(item["query"]))

        example = SpiderExample(
            question=item["question"],
            gold_sql=item["query"],
            db_id=db_id,
            db_path=db_path,
            difficulty=difficulty,
            question_toks=item.get("question_toks"),
        )
        examples.append(example)

        if max_examples and len(examples) >= max_examples:
            break

    return examples


def load_spider_by_difficulty(
    spider_root: str,
    split: str = "dev",
    difficulty: str = "easy",
) -> List[SpiderExample]:
    """Filter examples by difficulty level."""
    all_examples = load_spider(spider_root, split)
    return [e for e in all_examples if e.difficulty == difficulty]


def _estimate_difficulty(sql: str) -> str:
    """
    Rough heuristic difficulty estimate when Spider labels aren't available.
    Spider's official labelling is more nuanced, but this is good enough
    for quick local testing.
    """
    sql_upper = sql.upper()
    join_count = sql_upper.count("JOIN")
    has_subquery = "SELECT" in sql_upper[sql_upper.find("SELECT") + 6:]
    has_group = "GROUP BY" in sql_upper
    has_having = "HAVING" in sql_upper
    has_except_union = "EXCEPT" in sql_upper or "UNION" in sql_upper or "INTERSECT" in sql_upper

    # Count total SELECT occurrences to detect deeply nested subqueries
    select_count = sql_upper.count("SELECT")
    is_deeply_nested = select_count >= 3

    if has_except_union or is_deeply_nested or (has_subquery and join_count >= 2):
        return "extra"
    elif has_subquery or (join_count >= 2 and has_group):
        return "hard"
    elif join_count >= 1 or has_group or has_having:
        return "medium"
    else:
        return "easy"


def print_example(example: SpiderExample) -> None:
    """Pretty-print a single Spider example (useful for debugging)."""
    print(f"DB:         {example.db_id}")
    print(f"Difficulty: {example.difficulty}")
    print(f"Question:   {example.question}")
    print(f"Gold SQL:   {example.gold_sql}")
    print(f"DB Path:    {example.db_path}")


if __name__ == "__main__":
    # Smoke test
    examples = load_spider("data/spider", split="dev", max_examples=5)
    for ex in examples:
        print_example(ex)
        print("-" * 60)
    print(f"\nTotal dev examples loaded: {len(load_spider('data/spider', split='dev'))}")
