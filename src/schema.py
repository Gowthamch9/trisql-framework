"""
schema.py — Database schema parser

Reads a SQLite database and returns a clean, prompt-ready
description of its tables, columns, types, and foreign keys.

Phase 1 role: feed the schema into the naive single-prompt baseline.
Phase 2 role: this same output becomes the input to the Schema Selector.
"""

import sqlite3
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Column:
    name: str
    dtype: str
    is_primary_key: bool = False
    is_foreign_key: bool = False
    references: Optional[str] = None  # "other_table.other_col"


@dataclass
class Table:
    name: str
    columns: List[Column] = field(default_factory=list)


@dataclass
class DatabaseSchema:
    db_id: str
    tables: List[Table] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Formatting helpers                                                   #
    # ------------------------------------------------------------------ #

    def to_prompt_string(self, style: str = "create_table") -> str:
        """
        Returns a string representation of the schema for use in prompts.

        style="create_table"  ->  CREATE TABLE style (most LLM-friendly)
        style="markdown"      ->  Markdown table list (compact, readable)
        """
        if style == "create_table":
            return self._to_create_table()
        elif style == "markdown":
            return self._to_markdown()
        else:
            raise ValueError(f"Unknown style: {style}")

    def _to_create_table(self) -> str:
        lines = []
        for table in self.tables:
            cols = []
            pk_cols = [c.name for c in table.columns if c.is_primary_key]
            for col in table.columns:
                col_def = f"    {col.name} {col.dtype}"
                if col.is_primary_key and len(pk_cols) == 1:
                    col_def += " PRIMARY KEY"
                cols.append(col_def)

            # Add foreign key constraints
            fk_lines = []
            for col in table.columns:
                if col.references:
                    ref_table, ref_col = col.references.split(".")
                    fk_lines.append(
                        f"    FOREIGN KEY ({col.name}) REFERENCES {ref_table}({ref_col})"
                    )

            all_defs = cols + fk_lines
            lines.append(
                f"CREATE TABLE {table.name} (\n"
                + ",\n".join(all_defs)
                + "\n);"
            )

        return "\n\n".join(lines)

    def _to_markdown(self) -> str:
        lines = []
        for table in self.tables:
            lines.append(f"**{table.name}**")
            col_descs = []
            for col in table.columns:
                flags = []
                if col.is_primary_key:
                    flags.append("PK")
                if col.is_foreign_key:
                    flags.append(f"FK→{col.references}")
                flag_str = f" ({', '.join(flags)})" if flags else ""
                col_descs.append(f"  - {col.name}: {col.dtype}{flag_str}")
            lines.extend(col_descs)
            lines.append("")
        return "\n".join(lines)

    def table_names(self) -> List[str]:
        return [t.name for t in self.tables]

    def column_names_for_table(self, table_name: str) -> List[str]:
        for t in self.tables:
            if t.name.lower() == table_name.lower():
                return [c.name for c in t.columns]
        return []


# ------------------------------------------------------------------ #
# Main loader                                                          #
# ------------------------------------------------------------------ #

def load_schema(db_path: str, db_id: str = "") -> DatabaseSchema:
    """
    Reads a SQLite database file and returns a DatabaseSchema object.

    Args:
        db_path: path to the .sqlite file
        db_id:   identifier name (e.g. "concert_singer")
    """
    schema = DatabaseSchema(db_id=db_id or db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Get all user-defined tables (excluding sqlite internal tables)
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )
    table_names = [row[0] for row in cursor.fetchall()]

    # Build a map of foreign keys for all tables first
    fk_map: dict[str, dict[str, str]] = {}
    for tname in table_names:
        cursor.execute(f"PRAGMA foreign_key_list('{tname}')")
        for fk_row in cursor.fetchall():
            # fk_row: (id, seq, table, from_col, to_col, ...)
            from_col = fk_row[3]
            to_table = fk_row[2]
            to_col = fk_row[4]
            fk_map.setdefault(tname, {})[from_col] = f"{to_table}.{to_col}"

    # Build each table
    for tname in table_names:
        table = Table(name=tname)
        cursor.execute(f"PRAGMA table_info('{tname}')")
        for col_row in cursor.fetchall():
            # col_row: (cid, name, type, notnull, dflt_value, pk)
            col_name = col_row[1]
            col_type = col_row[2] or "TEXT"
            is_pk = bool(col_row[5])

            ref = fk_map.get(tname, {}).get(col_name)
            is_fk = ref is not None

            table.columns.append(
                Column(
                    name=col_name,
                    dtype=col_type,
                    is_primary_key=is_pk,
                    is_foreign_key=is_fk,
                    references=ref,
                )
            )
        schema.tables.append(table)

    conn.close()
    return schema


if __name__ == "__main__":
    # Quick smoke test — point at any Spider .sqlite file
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/spider/database/concert_singer/concert_singer.sqlite"
    s = load_schema(path, db_id="concert_singer")
    print("=== CREATE TABLE style ===")
    print(s.to_prompt_string("create_table"))
    print("\n=== Markdown style ===")
    print(s.to_prompt_string("markdown"))
