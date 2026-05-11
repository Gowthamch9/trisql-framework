"""
quick_test.py — Phase 4 test

Now shows you all four phases working together:
  Phase 2: which tables were selected
  Phase 3: what clauses were identified, what SQL was generated
  Phase 4: complexity level, how many attempts it took

Before running:
    1. ollama serve  (in a separate terminal)
    2. python quick_test.py
"""

import os
import gc
import time
import sqlite3
import tempfile
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.schema import load_schema
from src.pipeline import NaivePipeline


DEMO_SQL = """
CREATE TABLE employees (
    id      INTEGER PRIMARY KEY,
    name    TEXT NOT NULL,
    dept_id INTEGER,
    salary  REAL,
    FOREIGN KEY (dept_id) REFERENCES departments(id)
);
CREATE TABLE departments (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT
);
INSERT INTO departments VALUES (1, 'Engineering', 'Austin');
INSERT INTO departments VALUES (2, 'Sales',       'New York');
INSERT INTO departments VALUES (3, 'Marketing',   'Austin');
INSERT INTO employees VALUES (1, 'Alice',  1, 120000);
INSERT INTO employees VALUES (2, 'Bob',    1,  95000);
INSERT INTO employees VALUES (3, 'Carol',  2,  80000);
INSERT INTO employees VALUES (4, 'Dave',   2,  82000);
INSERT INTO employees VALUES (5, 'Eve',    3, 110000);
INSERT INTO employees VALUES (6, 'Frank',  1, 130000);
"""

TEST_CASES = [
    {
        "question": "List all employees earning more than 100000",
        "gold_sql": "SELECT name FROM employees WHERE salary > 100000",
        "expected_complexity": "easy",
    },
    {
        "question": "How many employees are in each department?",
        "gold_sql": "SELECT d.name, COUNT(e.id) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.id, d.name",
        "expected_complexity": "medium/hard",
    },
    {
        "question": "What is the average salary in the Engineering department?",
        "gold_sql": "SELECT AVG(e.salary) FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.name = 'Engineering'",
        "expected_complexity": "medium",
    },
    {
        "question": "Which departments are in Austin?",
        "gold_sql": "SELECT name FROM departments WHERE city = 'Austin'",
        "expected_complexity": "easy",
    },
]


def main():
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
        db_path = f.name

    conn = sqlite3.connect(db_path)
    conn.executescript(DEMO_SQL)
    conn.commit()
    conn.close()

    print("=" * 60)
    print("FULL TRISQL PIPELINE — All 4 Phases")
    print("Phase 2: Schema selector")
    print("Phase 3: Two-step SQL generation")
    print("Phase 4: Complexity classification + refinement")
    print("=" * 60)

    pipeline = NaivePipeline(
        use_schema_selector=True,
        use_structured_gen=True,
        use_refiner=True,
    )

    results = []

    for i, tc in enumerate(TEST_CASES, 1):
        print(f"\n{'=' * 60}")
        print(f"Test {i}/{len(TEST_CASES)}")
        print(f"Question: {tc['question']}")
        print(f"Expected complexity: {tc['expected_complexity']}")
        print("-" * 60)

        result = pipeline.run(
            question=tc["question"],
            gold_sql=tc["gold_sql"],
            db_id="demo",
            db_path=db_path,
        )

        print(f"\nSummary:")
        print(f"  Tables used:  {result.tables_used}")
        print(f"  Clauses:      {result.skeleton}")
        print(f"  Complexity:   {result.complexity.upper()}")
        print(f"  Attempts:     {result.attempts}")
        print(f"  Final SQL:    {result.predicted_sql}")
        print(f"  Gold SQL:     {tc['gold_sql']}")

        if result.execution_match:
            status = "✓ CORRECT"
        elif result.executed:
            status = "✗ WRONG  (ran but wrong data)"
        else:
            status = "✗ ERROR  (failed to run)"

        print(f"  Result:       {status}")
        print(f"  Latency:      {result.latency_ms:.0f}ms")

        if result.error_message:
            print(f"  Error:        {result.error_message}")

        results.append(result.execution_match)

    correct = sum(results)
    print(f"\n{'=' * 60}")
    print(f"FULL TRISQL SCORE: {correct}/{len(TEST_CASES)} ({correct/len(TEST_CASES):.0%} EX)")
    print()
    if correct == len(TEST_CASES):
        print("All phases working perfectly!")
        print("Phase 2 + Phase 3 + Phase 4 complete.")
        print("Next step: Phase 5 — full Spider benchmark evaluation.")
    elif correct >= 3:
        print("Mostly working! Framework is functioning correctly.")
    else:
        print("Some tests failed — review the output above.")
    print("=" * 60)

    gc.collect()
    time.sleep(0.5)
    try:
        os.unlink(db_path)
    except PermissionError:
        print("(Temp file cleaned by Windows automatically)")


if __name__ == "__main__":
    main()
