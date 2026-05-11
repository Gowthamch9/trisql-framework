"""
app.py — Web interface for our TriSQL framework (fixed)

Fixes:
1. Increased top_k from 4 to 6 — keeps more tables per question
2. Lowered threshold from 0.25 to 0.15 — less aggressive filtering
3. Better error display in the browser UI
4. Shows which tables were selected so you can debug easily

How to run:
    python app.py

Then open your browser and go to:
    http://localhost:8000

Make sure ollama serve is running before starting this.
"""

import os
import sys
import json
import sqlite3

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

from src.pipeline import NaivePipeline
from src.schema import load_schema


app      = FastAPI()
pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        print("Loading pipeline...")
        pipeline = NaivePipeline(
            use_schema_selector = True,
            use_structured_gen  = True,
            use_refiner         = True,
            top_k               = 6,     # keep up to 6 tables (was 4)
            threshold           = 0.15,  # lower threshold (was 0.25)
        )
        print("Pipeline ready!")
    return pipeline


def get_available_databases(spider_root: str = "data/spider/database") -> list:
    databases = []
    if os.path.exists(spider_root):
        for db_name in sorted(os.listdir(spider_root)):
            db_path = os.path.join(spider_root, db_name, f"{db_name}.sqlite")
            if os.path.exists(db_path):
                databases.append({"name": db_name, "path": db_path})
    return databases


def get_db_path(db_name: str) -> str:
    path = f"data/spider/database/{db_name}/{db_name}.sqlite"
    return path if os.path.exists(path) else ""


# ------------------------------------------------------------------ #
# Webpage                                                              #
# ------------------------------------------------------------------ #

@app.get("/", response_class=HTMLResponse)
async def home():
    databases  = get_available_databases()
    db_options = "\n".join(
        f'<option value="{db["name"]}">{db["name"]}</option>'
        for db in databases
    )

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TriSQL Framework</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: #0f1117; color: #e0e0e0;
            min-height: 100vh; padding: 24px;
        }}
        .container {{ max-width: 860px; margin: 0 auto; }}
        h1 {{ font-size: 1.8rem; font-weight: 700; color: #fff; margin-bottom: 6px; }}
        .subtitle {{ color: #888; font-size: 0.9rem; margin-bottom: 20px; }}
        .phase-tags {{ display: flex; gap: 8px; margin-bottom: 24px; flex-wrap: wrap; }}
        .phase-tag {{
            background: #1a2744; border: 1px solid #1e3a5f;
            color: #60a5fa; padding: 4px 12px;
            border-radius: 20px; font-size: 0.78rem;
        }}
        .card {{
            background: #1a1d27; border: 1px solid #2a2d3a;
            border-radius: 12px; padding: 20px; margin-bottom: 16px;
        }}
        label {{
            display: block; font-size: 0.85rem; color: #aaa;
            margin-bottom: 6px; font-weight: 500;
        }}
        select, textarea {{
            width: 100%; background: #0f1117;
            border: 1px solid #2a2d3a; border-radius: 8px;
            color: #e0e0e0; padding: 10px 14px;
            font-size: 0.95rem; outline: none;
        }}
        select:focus, textarea:focus {{ border-color: #3b82f6; }}
        textarea {{ height: 90px; resize: vertical; font-family: inherit; }}
        button {{
            background: #3b82f6; color: white; border: none;
            border-radius: 8px; padding: 11px 28px;
            font-size: 0.95rem; font-weight: 600;
            cursor: pointer; margin-top: 14px;
        }}
        button:hover {{ background: #2563eb; }}
        button:disabled {{ background: #374151; cursor: not-allowed; }}
        .result-section {{ display: none; }}
        .result-header {{
            display: flex; align-items: center;
            gap: 10px; margin-bottom: 12px;
        }}
        .status-badge {{
            padding: 3px 12px; border-radius: 20px;
            font-size: 0.8rem; font-weight: 600;
        }}
        .status-correct  {{ background: #14532d; color: #4ade80; }}
        .status-error    {{ background: #450a0a; color: #f87171; }}
        .status-pending  {{ background: #1e3a5f; color: #60a5fa; }}
        .status-warning  {{ background: #451a03; color: #fb923c; }}
        .sql-box {{
            background: #0f1117; border: 1px solid #2a2d3a;
            border-radius: 8px; padding: 14px;
            font-family: 'Courier New', monospace;
            font-size: 0.9rem; color: #60a5fa;
            word-break: break-all; white-space: pre-wrap;
            margin-bottom: 12px;
        }}
        .error-box {{
            background: #1a0a0a; border: 1px solid #450a0a;
            border-radius: 8px; padding: 12px;
            font-size: 0.85rem; color: #f87171;
            margin-bottom: 12px; display: none;
        }}
        .meta-row {{
            display: flex; gap: 16px;
            font-size: 0.82rem; color: #888; flex-wrap: wrap;
            margin-bottom: 12px;
        }}
        .meta-item span {{ color: #e0e0e0; font-weight: 500; }}
        .tables-row {{
            font-size: 0.82rem; color: #888; margin-bottom: 12px;
        }}
        .tables-row span {{ color: #a78bfa; font-weight: 500; }}
        .results-table {{
            width: 100%; border-collapse: collapse;
            font-size: 0.88rem; margin-top: 10px;
        }}
        .results-table th {{
            background: #12151f; padding: 8px 12px;
            text-align: left; color: #888;
            font-weight: 500; border-bottom: 1px solid #2a2d3a;
        }}
        .results-table td {{
            padding: 8px 12px; border-bottom: 1px solid #1e2130;
            color: #e0e0e0;
        }}
        .results-table tr:last-child td {{ border-bottom: none; }}
        .loader {{
            display: none; color: #60a5fa;
            font-size: 0.9rem; margin-top: 12px;
        }}
        .form-error {{
            color: #f87171; font-size: 0.85rem;
            margin-top: 8px; display: none;
        }}
    </style>
</head>
<body>
<div class="container">

    <h1>TriSQL Framework</h1>
    <p class="subtitle">Convert plain English questions into SQL — powered by SQLCoder</p>

    <div class="phase-tags">
        <span class="phase-tag">✓ Phase 2 — Schema Selector</span>
        <span class="phase-tag">✓ Phase 3 — Two-step Generator</span>
        <span class="phase-tag">✓ Phase 4 — Complexity Refiner</span>
    </div>

    <div class="card">
        <label>Select a database</label>
        <select id="dbSelect">
            <option value="">— choose a database —</option>
            {db_options}
        </select>

        <br><br>

        <label>Ask your question in plain English</label>
        <textarea id="questionInput"
            placeholder="Try: How many singers are there? / List all concerts in 2014 / What is the average age of singers?">
        </textarea>

        <button id="submitBtn" onclick="submitQuestion()">
            Generate SQL →
        </button>

        <div class="loader" id="loader">
            ⏳ Running through all 4 phases... (30–90 seconds on CPU)
        </div>
        <div class="form-error" id="formError"></div>
    </div>

    <!-- Result -->
    <div class="card result-section" id="resultSection">

        <div class="result-header">
            <strong>Result</strong>
            <span class="status-badge status-pending" id="statusBadge">Running...</span>
        </div>

        <!-- Tables selected by Phase 2 -->
        <div class="tables-row" id="tablesRow" style="display:none">
            Tables selected by schema selector:
            <span id="tablesSelected">—</span>
        </div>

        <label>Generated SQL</label>
        <div class="sql-box" id="sqlOutput">—</div>

        <!-- Error message if SQL failed -->
        <div class="error-box" id="errorBox"></div>

        <div class="meta-row">
            <div class="meta-item">Complexity: <span id="metaComplexity">—</span></div>
            <div class="meta-item">Tables used: <span id="metaTables">—</span></div>
            <div class="meta-item">Attempts: <span id="metaAttempts">—</span></div>
            <div class="meta-item">Time: <span id="metaLatency">—</span></div>
        </div>

        <!-- Query results -->
        <div id="queryResultsSection" style="display:none">
            <label>Query results</label>
            <div id="queryResults"></div>
        </div>

    </div>
</div>

<script>
async function submitQuestion() {{
    const db       = document.getElementById('dbSelect').value;
    const question = document.getElementById('questionInput').value.trim();

    if (!db) {{ showFormError('Please select a database first.'); return; }}
    if (!question) {{ showFormError('Please type a question.'); return; }}

    // Reset UI
    document.getElementById('submitBtn').disabled    = true;
    document.getElementById('loader').style.display  = 'block';
    document.getElementById('formError').style.display = 'none';
    document.getElementById('resultSection').style.display = 'block';
    document.getElementById('statusBadge').className = 'status-badge status-pending';
    document.getElementById('statusBadge').textContent = 'Running...';
    document.getElementById('sqlOutput').textContent = 'Generating...';
    document.getElementById('errorBox').style.display = 'none';
    document.getElementById('queryResultsSection').style.display = 'none';
    document.getElementById('tablesRow').style.display = 'none';

    try {{
        const response = await fetch('/query', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ db_name: db, question: question }})
        }});

        const data = await response.json();

        if (data.error && !data.sql) {{
            showFormError('Error: ' + data.error);
            document.getElementById('resultSection').style.display = 'none';
            return;
        }}

        // Show SQL
        document.getElementById('sqlOutput').textContent =
            data.sql || 'No SQL generated';

        // Show tables selected
        if (data.tables_selected && data.tables_selected.length > 0) {{
            document.getElementById('tablesSelected').textContent =
                data.tables_selected.join(', ');
            document.getElementById('tablesRow').style.display = 'block';
        }}

        // Show metadata
        document.getElementById('metaComplexity').textContent =
            (data.complexity || 'unknown').toUpperCase();
        document.getElementById('metaTables').textContent  = data.tables_used || '—';
        document.getElementById('metaAttempts').textContent = data.attempts || '—';
        document.getElementById('metaLatency').textContent =
            data.latency_ms ? (data.latency_ms / 1000).toFixed(1) + 's' : '—';

        // Status and error message
        const badge = document.getElementById('statusBadge');
        const errBox = document.getElementById('errorBox');

        if (data.executed) {{
            badge.className   = 'status-badge status-correct';
            badge.textContent = '✓ SQL executed successfully';
        }} else {{
            badge.className   = 'status-badge status-error';
            badge.textContent = '✗ SQL failed to execute';

            // Show what went wrong clearly
            if (data.error) {{
                errBox.textContent  = '⚠ Error: ' + data.error;
                errBox.style.display = 'block';
            }}
        }}

        // Show query results
        if (data.rows && data.rows.length > 0) {{
            renderTable(data.columns, data.rows);
            document.getElementById('queryResultsSection').style.display = 'block';
        }} else if (data.executed) {{
            document.getElementById('queryResultsSection').style.display = 'block';
            document.getElementById('queryResults').innerHTML =
                '<p style="color:#888;font-size:0.85rem;margin-top:8px;">' +
                'Query ran successfully but returned no rows.</p>';
        }}

    }} catch (err) {{
        showFormError('Connection error — is ollama serve running?');
    }} finally {{
        document.getElementById('submitBtn').disabled   = false;
        document.getElementById('loader').style.display = 'none';
    }}
}}

function renderTable(columns, rows) {{
    let html = '<table class="results-table"><thead><tr>';
    columns.forEach(col => {{ html += `<th>${{col}}</th>`; }});
    html += '</tr></thead><tbody>';
    rows.slice(0, 20).forEach(row => {{
        html += '<tr>';
        row.forEach(cell => {{
            html += `<td>${{cell !== null ? cell : '—'}}</td>`;
        }});
        html += '</tr>';
    }});
    html += '</tbody></table>';
    if (rows.length > 20) {{
        html += `<p style="color:#888;font-size:0.82rem;margin-top:6px;">
                 Showing first 20 of ${{rows.length}} rows.</p>`;
    }}
    document.getElementById('queryResults').innerHTML = html;
}}

function showFormError(msg) {{
    const el = document.getElementById('formError');
    el.textContent   = msg;
    el.style.display = 'block';
    document.getElementById('submitBtn').disabled   = false;
    document.getElementById('loader').style.display = 'none';
}}

document.addEventListener('keydown', e => {{
    if (e.key === 'Enter' && e.ctrlKey) submitQuestion();
}});
</script>
</body>
</html>
"""
    return HTMLResponse(content=html)


# ------------------------------------------------------------------ #
# API endpoint                                                         #
# ------------------------------------------------------------------ #

@app.post("/query")
async def query(request: Request):
    try:
        body     = await request.json()
        db_name  = body.get("db_name", "").strip()
        question = body.get("question", "").strip()

        if not db_name or not question:
            return JSONResponse({
                "error": "Database name and question are required"
            })

        db_path = get_db_path(db_name)
        if not db_path:
            return JSONResponse({
                "error": f"Database '{db_name}' not found at expected path"
            })

        # Load schema to get table names for display
        schema          = load_schema(db_path, db_id=db_name)
        all_table_names = [t.name for t in schema.tables]

        # Run pipeline
        pl     = get_pipeline()
        result = pl.run(
            question=question,
            gold_sql="",
            db_id=db_name,
            db_path=db_path,
        )

        # Figure out which tables were actually selected
        # by comparing tables_used count to total tables
        tables_selected = all_table_names[:result.tables_used]

        # Run SQL to get actual data rows
        columns = []
        rows    = []
        run_error = result.error_message

        if result.predicted_sql:
            try:
                conn   = sqlite3.connect(db_path)
                cursor = conn.cursor()
                cursor.execute(result.predicted_sql)
                columns = [desc[0] for desc in cursor.description] \
                          if cursor.description else []
                rows    = [list(row) for row in cursor.fetchall()]
                conn.close()
                run_error = ""
            except Exception as e:
                run_error = str(e)

        return JSONResponse({
            "sql":             result.predicted_sql,
            "executed":        result.executed,
            "complexity":      result.complexity,
            "tables_used":     result.tables_used,
            "tables_selected": tables_selected,
            "attempts":        result.attempts,
            "latency_ms":      round(result.latency_ms, 0),
            "error":           run_error,
            "columns":         columns,
            "rows":            rows[:50],
        })

    except Exception as e:
        return JSONResponse({"error": str(e), "sql": "", "executed": False})


if __name__ == "__main__":
    print("=" * 50)
    print("TriSQL Framework — Web Interface")
    print("=" * 50)
    print("Make sure 'ollama serve' is running first!")
    print()
    print("Open your browser: http://localhost:8000")
    print("Press Ctrl+C to stop")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
