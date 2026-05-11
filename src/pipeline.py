"""
pipeline.py — Full TriSQL pipeline (Phases 1 through 4)

Complete flow:
  Question
    → Phase 2: schema_selector   (filter relevant tables)
    → Phase 3: sql_generator     (identify clauses → generate SQL)
    → Phase 4: complexity_refiner (classify → refine if needed)
    → evaluator                  (run and score)

Each phase builds on the previous one.
You can turn each phase ON or OFF independently for comparison.
"""

import re
import sqlite3
import time
import requests
from dataclasses import dataclass

from .schema import DatabaseSchema, load_schema
from .schema_selector import select_relevant_tables
from .sql_generator import StructuredSQLGenerator
from .complexity_refiner import ComplexityRefiner


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "sqlcoder"


@dataclass
class PipelineResult:
    question:        str
    db_id:           str
    predicted_sql:   str
    gold_sql:        str
    executed:        bool
    execution_match: bool
    error_message:   str   = ""
    latency_ms:      float = 0.0
    tables_used:     int   = 0
    skeleton:        str   = ""
    complexity:      str   = ""   # Phase 4: easy/medium/hard
    attempts:        int   = 1    # Phase 4: how many tries


class NaivePipeline:
    """
    Full TriSQL-style pipeline with all four phases.

    Parameters:
        use_schema_selector:  True = Phase 2 ON  (recommended)
        use_structured_gen:   True = Phase 3 ON  (recommended)
        use_refiner:          True = Phase 4 ON  (recommended)
    """

    def __init__(
        self,
        model:               str   = MODEL_NAME,
        use_schema_selector: bool  = True,
        use_structured_gen:  bool  = True,
        use_refiner:         bool  = True,   # Phase 4
        top_k:               int   = 4,
        threshold:           float = 0.25,
    ):
        self.model               = model
        self.use_schema_selector = use_schema_selector
        self.use_structured_gen  = use_structured_gen
        self.use_refiner         = use_refiner
        self.top_k               = top_k
        self.threshold           = threshold
        self.generator           = StructuredSQLGenerator(model=model)
        self.refiner             = ComplexityRefiner(model=model)
        self._check_ollama_running()

    def _check_ollama_running(self):
        try:
            requests.get("http://localhost:11434", timeout=3)
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "\n\nOllama is not running!\n"
                "Open a terminal and run: ollama serve\n"
                "Then try again.\n"
            )

    def run(
        self,
        question: str,
        gold_sql:  str,
        db_id:     str,
        db_path:   str,
    ) -> PipelineResult:

        t0 = time.perf_counter()

        # ---------------------------------------------------------- #
        # Phase 2 — filter schema to relevant tables only             #
        # ---------------------------------------------------------- #
        full_schema = load_schema(db_path, db_id=db_id)

        if self.use_schema_selector:
            print(f"\nScoring tables for: '{question}'")
            schema_to_use = select_relevant_tables(
                question=question,
                schema=full_schema,
                top_k=self.top_k,
                threshold=self.threshold,
            )
        else:
            schema_to_use = full_schema

        tables_used = len(schema_to_use.tables)
        schema_str  = schema_to_use.to_prompt_string(style="create_table")

        # ---------------------------------------------------------- #
        # Phase 3 — two-step SQL generation                           #
        # ---------------------------------------------------------- #
        try:
            if self.use_structured_gen:
                print("  Generating SQL (two-step)...")
                clause_hint, sql, syntax_error = self.generator.generate(
                    question=question,
                    schema_str=schema_str,
                )
            else:
                clause_hint  = ""
                sql          = self._single_shot(question, schema_str)
                syntax_error = ""

        except Exception as e:
            return PipelineResult(
                question=question, db_id=db_id,
                predicted_sql="", gold_sql=gold_sql,
                executed=False, execution_match=False,
                error_message=str(e),
                tables_used=tables_used,
            )

        # ---------------------------------------------------------- #
        # Phase 4 — complexity classification and refinement          #
        # ---------------------------------------------------------- #
        complexity = ""
        attempts   = 1

        if self.use_refiner and sql:
            print("  Running complexity refiner...")
            refined = self.refiner.refine(
                sql=sql,
                question=question,
                schema_str=schema_str,
                db_path=db_path,
            )
            sql        = refined.sql
            complexity = refined.complexity
            attempts   = refined.attempts

        latency_ms = (time.perf_counter() - t0) * 1000

        # ---------------------------------------------------------- #
        # Final evaluation — run SQL and compare to gold answer       #
        # ---------------------------------------------------------- #
        executed, match, error = _execute_and_compare(sql, gold_sql, db_path)

        return PipelineResult(
            question=question, db_id=db_id,
            predicted_sql=sql, gold_sql=gold_sql,
            executed=executed, execution_match=match,
            error_message=error,
            latency_ms=latency_ms,
            tables_used=tables_used,
            skeleton=clause_hint,
            complexity=complexity,
            attempts=attempts,
        )

    def _single_shot(self, question: str, schema_str: str) -> str:
        """Phase 1 fallback — single prompt, no two-step."""
        prompt = f"""### Task
Generate a SQL query to answer the following question:
`{question}`

### Instructions
- Use only SQLite syntax — use LIKE instead of ilike

### Database Schema
{schema_str}

### Answer
```sql
"""
        response = requests.post(
            OLLAMA_URL,
            json={
                "model":  self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "num_predict": 300,
                            "stop": ["```", "\n\n"]},
            },
            timeout=120,
        )
        raw = response.json()["response"].strip()
        return _fix_dialect(_extract_sql(raw))


# ------------------------------------------------------------------ #
# SQL helpers                                                          #
# ------------------------------------------------------------------ #

def _fix_dialect(sql: str) -> str:
    sql = re.sub(r'\bilike\b',                'LIKE', sql, flags=re.IGNORECASE)
    sql = re.sub(r'::[a-zA-Z]+',              '',     sql)
    sql = re.sub(r'\bNULLS\s+(LAST|FIRST)\b', '',     sql, flags=re.IGNORECASE)
    return sql.strip()


def _extract_sql(raw: str) -> str:
    code_block = re.search(
        r"```(?:sql)?\s*(.*?)(?:```|$)", raw, re.DOTALL | re.IGNORECASE
    )
    if code_block:
        return _clean(code_block.group(1))
    select_match = re.search(r"(SELECT\s+.+)", raw, re.IGNORECASE | re.DOTALL)
    if select_match:
        return _clean(select_match.group(1))
    return _clean(raw)


def _clean(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    return " ".join(sql.split())


def _run_sql(sql: str, db_path: str):
    try:
        conn   = sqlite3.connect(db_path, timeout=30)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows   = [tuple(r) for r in cursor.fetchall()]
        conn.close()
        return rows, ""
    except Exception as e:
        return None, str(e)


def _execute_and_compare(predicted_sql, gold_sql, db_path):
    pred_rows, pred_err = _run_sql(predicted_sql, db_path)
    if pred_rows is None:
        return False, False, pred_err

    gold_rows, gold_err = _run_sql(gold_sql, db_path)
    if gold_rows is None:
        return True, False, f"Gold SQL error: {gold_err}"

    def normalise(rows):
        return frozenset(
            tuple(v.lower() if isinstance(v, str) else v for v in row)
            for row in rows
        )

    return True, (normalise(pred_rows) == normalise(gold_rows)), ""
