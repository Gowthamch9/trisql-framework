"""
complexity_refiner.py — Phase 4: Complexity-aware SQL refinement

What this file does in plain English:
1. Looks at the SQL from Phase 3
2. Counts how complex it is (JOINs, subqueries, GROUP BY etc.)
3. Decides: easy / medium / hard
4. Applies the right level of care:
   - Easy  → trust it, return as is
   - Medium → run it, fix one error if it crashes
   - Hard   → run it, if it crashes tell SQLCoder exactly what
               went wrong and ask it to fix it (up to 2 retries)

The key innovation for Hard questions:
   Instead of guessing again blindly, we send the ERROR MESSAGE
   back to SQLCoder so it knows exactly what to fix.
"""

import re
import sqlite3
import requests
from dataclasses import dataclass


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "sqlcoder"


# ------------------------------------------------------------------ #
# Complexity levels                                                    #
# ------------------------------------------------------------------ #

EASY   = "easy"
MEDIUM = "medium"
HARD   = "hard"


# ------------------------------------------------------------------ #
# Result object                                                        #
# ------------------------------------------------------------------ #

@dataclass
class RefinedResult:
    sql:             str
    complexity:      str    # easy / medium / hard
    attempts:        int    # how many tries it took
    was_refined:     bool   # did we change the SQL at all?
    error_message:   str = ""


# ------------------------------------------------------------------ #
# Main refiner class                                                   #
# ------------------------------------------------------------------ #

class ComplexityRefiner:
    """
    Phase 4 — looks at the SQL from Phase 3 and decides
    how much extra care to apply before returning it.
    """

    def __init__(self, model: str = MODEL_NAME):
        self.model = model

    def refine(
        self,
        sql:        str,
        question:   str,
        schema_str: str,
        db_path:    str,
    ) -> RefinedResult:
        """
        Main entry point. Takes the SQL from Phase 3 and refines it.

        Args:
            sql:        the SQL produced by Phase 3
            question:   the original English question
            schema_str: the filtered schema from Phase 2
            db_path:    path to the real database file for testing

        Returns:
            RefinedResult with the best SQL we could produce
        """

        # Step 1 — classify complexity
        complexity = _classify(sql)
        print(f"  Complexity: {complexity.upper()}")

        # Step 2 — apply appropriate refinement
        if complexity == EASY:
            return self._handle_easy(sql)

        elif complexity == MEDIUM:
            return self._handle_medium(sql, question, schema_str, db_path)

        else:  # HARD
            return self._handle_hard(sql, question, schema_str, db_path)

    # ---------------------------------------------------------------- #
    # EASY handler — trust Phase 3, return as is                       #
    # ---------------------------------------------------------------- #

    def _handle_easy(self, sql: str) -> RefinedResult:
        """
        Easy questions need no extra work.
        Phase 3 almost always gets these right.
        """
        print("  Easy question — returning Phase 3 result directly")
        return RefinedResult(
            sql=sql,
            complexity=EASY,
            attempts=1,
            was_refined=False,
        )

    # ---------------------------------------------------------------- #
    # MEDIUM handler — run it, fix one error if needed                 #
    # ---------------------------------------------------------------- #

    def _handle_medium(
        self,
        sql:        str,
        question:   str,
        schema_str: str,
        db_path:    str,
    ) -> RefinedResult:
        """
        Medium questions get one validation attempt.
        If the SQL crashes, we do one quick fix and try again.
        """
        print("  Medium question — running and validating...")

        # Try running the original SQL
        rows, error = _run_sql(sql, db_path)

        if rows is not None:
            # SQL ran fine — return it
            print("  SQL executed successfully")
            return RefinedResult(
                sql=sql,
                complexity=MEDIUM,
                attempts=1,
                was_refined=False,
            )

        # SQL failed — try one fix
        print(f"  SQL failed: {error}")
        print("  Attempting one fix...")

        fixed_sql = self._ask_sqlcoder_to_fix(sql, question, schema_str, error)

        return RefinedResult(
            sql=fixed_sql,
            complexity=MEDIUM,
            attempts=2,
            was_refined=(fixed_sql != sql),
            error_message=error,
        )

    # ---------------------------------------------------------------- #
    # HARD handler — retry up to 2 times with error feedback           #
    # ---------------------------------------------------------------- #

    def _handle_hard(
        self,
        sql:        str,
        question:   str,
        schema_str: str,
        db_path:    str,
    ) -> RefinedResult:
        """
        Hard questions get up to 2 retry attempts.

        The key idea: each time the SQL fails, we send the ERROR
        MESSAGE back to SQLCoder so it knows exactly what broke.
        This is much better than guessing blindly.

        Example feedback we send:
            "Your SQL failed with: no such column: department_id
             The correct columns are: dept_id, id, name, salary
             Please rewrite the SQL fixing this specific error."
        """
        print("  Hard question — applying deep refinement...")

        current_sql = sql
        last_error  = ""

        for attempt in range(1, 3):  # up to 2 retries
            print(f"  Attempt {attempt}/2...")

            rows, error = _run_sql(current_sql, db_path)

            if rows is not None:
                # Success!
                print(f"  Success on attempt {attempt}")
                return RefinedResult(
                    sql=current_sql,
                    complexity=HARD,
                    attempts=attempt,
                    was_refined=(current_sql != sql),
                )

            # Failed — send error back to SQLCoder for fixing
            last_error  = error
            print(f"  Attempt {attempt} failed: {error}")

            if attempt < 2:
                print("  Sending error feedback to SQLCoder...")
                current_sql = self._ask_sqlcoder_to_fix(
                    current_sql, question, schema_str, error
                )

        # All attempts used — return best SQL we have
        print("  All attempts used — returning best SQL found")
        return RefinedResult(
            sql=current_sql,
            complexity=HARD,
            attempts=2,
            was_refined=(current_sql != sql),
            error_message=last_error,
        )

    # ---------------------------------------------------------------- #
    # Ask SQLCoder to fix a broken SQL with specific error feedback     #
    # ---------------------------------------------------------------- #

    def _ask_sqlcoder_to_fix(
        self,
        broken_sql:  str,
        question:    str,
        schema_str:  str,
        error:       str,
    ) -> str:
        """
        Sends the broken SQL AND the error message to SQLCoder
        and asks it to fix the specific problem.

        This is the most important part of Phase 4.
        SQLCoder sees exactly what went wrong and can fix it precisely
        instead of guessing what might be wrong.
        """
        prompt = f"""### Task
Fix the SQL query below. It has a specific error that needs to be corrected.

### Original Question
`{question}`

### Database Schema
{schema_str}

### Broken SQL
{broken_sql}

### Error message received
{error}

### Instructions
- Read the error message carefully — it tells you exactly what is wrong
- Fix ONLY the specific problem mentioned in the error
- Use only column names that exist in the schema above
- Use only SQLite syntax — use LIKE instead of ilike
- Do not add SQL comments

### Fixed SQL
```sql
"""

        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model":  self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": 300,
                        "stop": ["```", "\n\n", "###"],
                    }
                },
                timeout=120,
            )

            if response.status_code != 200:
                return broken_sql  # if Ollama fails, keep original

            raw       = response.json()["response"].strip()
            raw       = _clean_artifacts(raw)
            fixed_sql = _extract_sql(raw)
            fixed_sql = _fix_dialect(fixed_sql)

            # Sanity check — make sure it looks like real SQL
            if not re.search(r'\bSELECT\b', fixed_sql, re.IGNORECASE):
                return broken_sql

            print(f"  Fixed SQL: {fixed_sql}")
            return fixed_sql

        except Exception as e:
            print(f"  Fix attempt failed: {e}")
            return broken_sql


# ------------------------------------------------------------------ #
# Complexity classifier                                                #
# ------------------------------------------------------------------ #

def _classify(sql: str) -> str:
    """
    Reads the SQL from Phase 3 and decides: easy / medium / hard.

    Scoring system:
      Each JOIN found         → +1 point
      Subquery found          → +2 points
      GROUP BY found          → +1 point
      HAVING found            → +1 point
      UNION/EXCEPT/INTERSECT  → +2 points

    Total score:
      0     → EASY
      1-2   → MEDIUM
      3+    → HARD
    """
    sql_upper = sql.upper()
    score     = 0

    # Count JOINs — each one adds complexity
    join_count = len(re.findall(r'\bJOIN\b', sql_upper))
    score += join_count
    if join_count > 0:
        print(f"    +{join_count} JOIN(s) found")

    # Subquery = SELECT inside a SELECT
    select_count = len(re.findall(r'\bSELECT\b', sql_upper))
    if select_count > 1:
        score += 2
        print(f"    +2 subquery found")

    # GROUP BY
    if 'GROUP BY' in sql_upper:
        score += 1
        print(f"    +1 GROUP BY found")

    # HAVING (even harder than GROUP BY)
    if 'HAVING' in sql_upper:
        score += 1
        print(f"    +1 HAVING found")

    # UNION / EXCEPT / INTERSECT
    if any(w in sql_upper for w in ['UNION', 'EXCEPT', 'INTERSECT']):
        score += 2
        print(f"    +2 set operation found")

    print(f"    Complexity score: {score}")

    if score == 0:
        return EASY
    elif score <= 2:
        return MEDIUM
    else:
        return HARD


# ------------------------------------------------------------------ #
# SQL runner                                                           #
# ------------------------------------------------------------------ #

def _run_sql(sql: str, db_path: str):
    """
    Runs SQL against the real database.
    Returns (rows, None) if successful, (None, error_message) if failed.
    """
    if not sql or not sql.strip():
        return None, "SQL is empty"

    try:
        conn   = sqlite3.connect(db_path, timeout=30)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows   = [tuple(r) for r in cursor.fetchall()]
        conn.close()
        return rows, None
    except Exception as e:
        return None, str(e)


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _clean_artifacts(text: str) -> str:
    text  = re.sub(r'</?s>',      '', text)
    text  = re.sub(r'\[/?INST\]', '', text)
    lines = [l for l in text.split('\n')
             if l.strip() not in ('#', '##', '###', '')]
    return '\n'.join(lines).strip()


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


def _fix_dialect(sql: str) -> str:
    sql = re.sub(r'\bilike\b',                'LIKE', sql, flags=re.IGNORECASE)
    sql = re.sub(r'::[a-zA-Z]+',              '',     sql)
    sql = re.sub(r'\bNULLS\s+(LAST|FIRST)\b', '',     sql, flags=re.IGNORECASE)
    sql = re.sub(r'--[^\n]*',                 '',     sql)
    return sql.strip()


def _clean(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    return " ".join(sql.split())
