"""
sql_generator.py — Phase 3: Two-step SQL generation (v4)

Key improvements:
1. Smart clause enricher — automatically adds missing obvious clauses
   e.g. if question mentions 2 tables but SQLCoder forgot JOIN, we add it
2. Comment stripper — removes SQL comments like "-- Replace this with..."
   that SQLCoder sometimes adds at the end of queries
3. Better clause prompt with clearer examples
"""

import re
import sqlite3
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "sqlcoder"

SQL_KEYWORDS = [
    "SELECT", "FROM", "WHERE", "JOIN", "LEFT JOIN", "INNER JOIN",
    "GROUP BY", "ORDER BY", "HAVING", "COUNT", "SUM", "AVG", "MAX",
    "MIN", "DISTINCT", "LIMIT", "UNION", "EXCEPT", "INTERSECT",
    "IN", "EXISTS", "BETWEEN", "LIKE",
]


# ------------------------------------------------------------------ #
# Step 1 prompt                                                        #
# ------------------------------------------------------------------ #

def build_clause_prompt(question: str, schema_str: str) -> str:
    return f"""### Task
Analyze this question and list ALL the SQL clauses and operations needed.

### Question
`{question}`

### Database Schema
{schema_str}

### Examples of correct answers
- "How many orders per customer?" → SELECT, COUNT, FROM, JOIN, GROUP BY
- "What is the average salary in the Engineering department?" → SELECT, AVG, FROM, JOIN, WHERE
- "List products cheaper than 50 with category name" → SELECT, FROM, JOIN, WHERE
- "Which cities have more than 5 stores?" → SELECT, FROM, GROUP BY, HAVING, COUNT
- "What is the max salary?" → SELECT, MAX, FROM

### Instructions
- If the question filters by a value in another table, you NEED JOIN and WHERE
- If the question asks for aggregation per group, you NEED GROUP BY
- List ALL needed clauses separated by commas on one line only

### Required SQL clauses
"""


# ------------------------------------------------------------------ #
# Step 2 prompt                                                        #
# ------------------------------------------------------------------ #

def build_guided_sql_prompt(
    question: str,
    schema_str: str,
    clauses_hint: str,
) -> str:
    join_reminder = ""
    if "JOIN" in clauses_hint.upper():
        join_reminder = (
            "\n- IMPORTANT: Use JOIN to connect tables. "
            "Only use column names that actually exist in the schema above. "
            "Do not invent column names."
        )

    return f"""### Task
Generate a SQL query to answer the following question:
`{question}`

### Database Schema
{schema_str}

### Required SQL clauses
{clauses_hint}

### Instructions
- Use ONLY column names that exist in the schema above — do not invent columns
- Use only SQLite syntax — use LIKE instead of ilike
- Do not add SQL comments (no -- comments in the output){join_reminder}

### Answer
```sql
"""


# ------------------------------------------------------------------ #
# Main generator                                                       #
# ------------------------------------------------------------------ #

class StructuredSQLGenerator:

    def __init__(self, model: str = MODEL_NAME):
        self.model = model

    def generate(
        self,
        question: str,
        schema_str: str,
    ) -> tuple[str, str, str]:

        # Step 1 — identify clauses
        clause_raw  = self._call_ollama(build_clause_prompt(question, schema_str))
        clause_raw  = _clean_artifacts(clause_raw)
        clause_hint = _extract_clauses(clause_raw)

        # Smart enrichment — add clauses SQLCoder obviously missed
        clause_hint = _enrich_clauses(clause_hint, question, schema_str)

        print(f"  Clauses needed: {clause_hint}")

        if not clause_hint:
            clause_hint = "SELECT, FROM"

        # Step 2 — generate SQL
        sql_raw   = self._call_ollama(build_guided_sql_prompt(question, schema_str, clause_hint))
        sql_clean = _clean_artifacts(sql_raw)
        sql_clean = _strip_comments(sql_clean)
        final_sql = _extract_sql(sql_clean)
        final_sql = _fix_dialect(final_sql)

        print(f"  Final SQL: {final_sql}")

        # Step 3 — validate
        is_valid, error = _validate_syntax(final_sql)
        if not is_valid:
            print(f"  Syntax error: {error}")
            if not re.search(r'\bSELECT\b', final_sql, re.IGNORECASE):
                final_sql = "SELECT " + final_sql
                is_valid, error = _validate_syntax(final_sql)

        return clause_hint, final_sql, ("" if is_valid else error)

    def _call_ollama(self, prompt: str) -> str:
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
            raise RuntimeError(f"Ollama error: {response.text}")
        return response.json()["response"].strip()


# ------------------------------------------------------------------ #
# Smart clause enricher                                                #
# ------------------------------------------------------------------ #

def _enrich_clauses(clauses: str, question: str, schema_str: str) -> str:
    """
    Automatically adds clauses that SQLCoder obviously missed.

    This is the key fix for Test 2. SQLCoder said only "AVG" but
    the question clearly needs JOIN (to get the department name)
    and WHERE (to filter by Engineering).

    How it works:
    - Counts how many tables are in the schema
    - Checks if the question words suggest filtering or grouping
    - Adds missing clauses based on these signals
    """
    clauses_upper = clauses.upper()
    question_lower = question.lower()

    # Count how many tables the schema has
    table_count = len(re.findall(r'CREATE TABLE', schema_str, re.IGNORECASE))

    # Signal 1 — multiple tables but no JOIN mentioned
    # If we have 2+ tables and the question needs data from both,
    # a JOIN is almost certainly needed
    if table_count >= 2 and "JOIN" not in clauses_upper:
        # Check if question references concepts from different tables
        # e.g. "salary" (employees) + "Engineering" (departments)
        needs_join = any(word in question_lower for word in [
            "department", "category", "group", "team", "type",
            "class", "region", "location", "city", "country"
        ])
        if needs_join:
            clauses = clauses + ", JOIN"
            clauses_upper = clauses.upper()

    # Signal 2 — filter words but no WHERE mentioned
    if "WHERE" not in clauses_upper:
        filter_words = ["in the", "where", "with", "only", "that have",
                        "greater than", "less than", "more than", "above",
                        "below", "equal", "named", "called"]
        if any(w in question_lower for w in filter_words):
            clauses = clauses + ", WHERE"

    # Signal 3 — aggregation words but no GROUP BY
    if any(w in clauses_upper for w in ["COUNT", "SUM", "AVG", "MAX", "MIN"]):
        per_words = ["per", "each", "every", "by", "group"]
        if any(w in question_lower for w in per_words):
            if "GROUP BY" not in clauses_upper:
                clauses = clauses + ", GROUP BY"

    # Clean up — remove duplicates and tidy spacing
    parts = [c.strip() for c in clauses.split(",")]
    seen  = set()
    unique_parts = []
    for p in parts:
        if p.upper() not in seen and p.strip():
            seen.add(p.upper())
            unique_parts.append(p.upper())

    return ", ".join(unique_parts)


# ------------------------------------------------------------------ #
# Comment stripper                                                     #
# ------------------------------------------------------------------ #

def _strip_comments(sql: str) -> str:
    """
    Removes SQL comments that SQLCoder sometimes adds.

    Example of what we remove:
        SELECT AVG(salary) FROM employees -- Replace this with actual dept ID

    Becomes:
        SELECT AVG(salary) FROM employees
    """
    # Remove single line comments: -- anything after this
    sql = re.sub(r'--[^\n]*', '', sql)
    # Remove multi-line comments: /* ... */
    sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
    return sql.strip()


# ------------------------------------------------------------------ #
# Clause extractor                                                     #
# ------------------------------------------------------------------ #

def _extract_clauses(raw: str) -> str:
    """
    Extracts SQL keyword clauses from whatever SQLCoder returned.
    Handles both keyword lists and full SQL queries.
    """
    first_line = raw.strip().split('\n')[0].strip()

    # Looks like a keyword list — short, no dots
    if '.' not in first_line and len(first_line) < 100:
        has_keywords = any(
            kw in first_line.upper()
            for kw in ["SELECT", "COUNT", "AVG", "SUM", "JOIN", "WHERE", "GROUP"]
        )
        if has_keywords:
            return first_line.upper()

    # SQLCoder wrote full SQL — extract keywords from it
    found = []
    sql_upper = raw.upper()
    for keyword in SQL_KEYWORDS:
        if keyword in sql_upper:
            found.append(keyword)

    return ", ".join(found) if found else "SELECT, FROM"


# ------------------------------------------------------------------ #
# Artifact cleaner                                                     #
# ------------------------------------------------------------------ #

def _clean_artifacts(text: str) -> str:
    text  = re.sub(r'</?s>',      '', text)
    text  = re.sub(r'\[/?INST\]', '', text)
    lines = [l for l in text.split('\n') if l.strip() not in ('#','##','###','')]
    text  = '\n'.join(lines)
    text  = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    return text.strip()


# ------------------------------------------------------------------ #
# Syntax validator                                                     #
# ------------------------------------------------------------------ #

def _validate_syntax(sql: str) -> tuple[bool, str]:
    if not sql or len(sql.strip()) < 6:
        return False, "SQL is empty"
    if not re.search(r'\bSELECT\b', sql, re.IGNORECASE):
        return False, "No SELECT statement found"
    try:
        conn   = sqlite3.connect(":memory:")
        cursor = conn.cursor()
        cursor.execute(f"EXPLAIN {sql}")
        conn.close()
        return True, ""
    except sqlite3.OperationalError as e:
        error = str(e)
        if "no such table" in error or "no such column" in error:
            return True, ""
        return False, error
    except Exception as e:
        return False, str(e)


# ------------------------------------------------------------------ #
# SQL helpers                                                          #
# ------------------------------------------------------------------ #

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
    return sql.strip()


def _clean(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    return " ".join(sql.split())
