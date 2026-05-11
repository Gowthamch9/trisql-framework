"""
schema_selector.py — Phase 2: Smart schema filter

What this file does in plain English:
- Takes your English question
- Looks at every table in the database
- Scores how relevant each table is to the question
- Keeps only the tables that are actually needed
- Returns a smaller, cleaner schema to send to SQLCoder

Why this helps:
- Less noise means SQLCoder is less confused
- Smaller prompts are faster and cheaper
- Accuracy improves especially on hard questions
"""

from sentence_transformers import SentenceTransformer, util
from .schema import DatabaseSchema, Table

# ------------------------------------------------------------------ #
# Load the model once when this file is imported                      #
# The model downloads automatically the first time (~90MB)            #
# After that it loads from your computer instantly                    #
# ------------------------------------------------------------------ #

print("Loading sentence transformer model...")
MODEL = SentenceTransformer("all-MiniLM-L6-v2")
print("Model ready!")


# ------------------------------------------------------------------ #
# Main function — this is what pipeline.py will call                  #
# ------------------------------------------------------------------ #

def select_relevant_tables(
    question: str,
    schema: DatabaseSchema,
    top_k: int = 4,
    threshold: float = 0.25,
) -> DatabaseSchema:
    """
    Filters the database schema to keep only tables relevant
    to the given question.

    How it works:
    1. Convert the question into a list of numbers (embedding)
    2. Convert each table name + column names into numbers
    3. Score how similar each table is to the question
    4. Keep only the top scoring tables

    Args:
        question:   the English question from the user
        schema:     the full database schema with all tables
        top_k:      maximum number of tables to keep (default 4)
        threshold:  minimum similarity score to keep a table (default 0.25)
                    tables scoring below this are always removed

    Returns:
        A new DatabaseSchema with only the relevant tables inside
    """

    # Step 1 — convert the question into numbers
    question_embedding = MODEL.encode(question, convert_to_tensor=True)

    # Step 2 — score each table against the question
    scored_tables = []

    for table in schema.tables:

        # Build a text description of this table
        # We include table name AND column names so the model
        # understands what kind of data this table holds
        #
        # Example for employees table:
        #   "employees: id, name, dept_id, salary"
        col_names = ", ".join(col.name for col in table.columns)
        table_description = f"{table.name}: {col_names}"

        # Convert that description into numbers
        table_embedding = MODEL.encode(table_description, convert_to_tensor=True)

        # Measure similarity between question and table
        # Result is a number between 0.0 and 1.0
        score = util.cos_sim(question_embedding, table_embedding).item()

        scored_tables.append((table, score))
        print(f"  {table.name:<20} score: {score:.3f}")

    # Step 3 — sort by score, highest first
    scored_tables.sort(key=lambda x: x[1], reverse=True)

    # Step 4 — keep only relevant tables
    # A table is kept if:
    #   - it is in the top_k highest scoring tables
    #   - AND its score is above the threshold
    selected_tables = [
        table for table, score in scored_tables[:top_k]
        if score >= threshold
    ]

    # Safety check — always keep at least 1 table
    # Even if all scores are low, we need something to work with
    if len(selected_tables) == 0:
        print("  Warning: no tables passed the threshold. Keeping top 1.")
        selected_tables = [scored_tables[0][0]]

    # Step 5 — return a new schema with only the selected tables
    filtered_schema = DatabaseSchema(
        db_id=schema.db_id,
        tables=selected_tables,
    )

    print(f"\n  Selected {len(selected_tables)} of {len(schema.tables)} tables: "
          f"{[t.name for t in selected_tables]}")

    return filtered_schema


# ------------------------------------------------------------------ #
# Bonus helper — explains scoring for debugging                       #
# ------------------------------------------------------------------ #

def explain_scores(question: str, schema: DatabaseSchema) -> None:
    """
    Prints a detailed score breakdown for every table.
    Use this when you want to understand why certain tables
    were selected or rejected.

    Usage:
        from src.schema_selector import explain_scores
        explain_scores("how many customers in Texas?", schema)
    """
    print(f"\nQuestion: {question}")
    print("-" * 50)

    question_embedding = MODEL.encode(question, convert_to_tensor=True)

    rows = []
    for table in schema.tables:
        col_names = ", ".join(col.name for col in table.columns)
        table_description = f"{table.name}: {col_names}"
        table_embedding = MODEL.encode(table_description, convert_to_tensor=True)
        score = util.cos_sim(question_embedding, table_embedding).item()
        rows.append((table.name, score, col_names))

    rows.sort(key=lambda x: x[1], reverse=True)

    for name, score, cols in rows:
        bar_length = int(score * 30)
        bar = "█" * bar_length + "░" * (30 - bar_length)
        decision = "✓ KEEP" if score >= 0.25 else "✗ skip"
        print(f"  {name:<18} {bar} {score:.3f}  {decision}")
        print(f"  {'':18} columns: {cols[:60]}")
        print()
