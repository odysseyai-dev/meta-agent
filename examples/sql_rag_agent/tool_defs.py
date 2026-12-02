import sqlite3
from typing import Any, Dict, List, Optional


def _get_sample_db() -> sqlite3.Connection:
    """Create an in-memory SQLite analytics DB for local demo runs."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE accounts (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            tier TEXT NOT NULL,
            arr_usd INTEGER NOT NULL,
            region TEXT NOT NULL
        );
        CREATE TABLE support_tickets (
            id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL,
            severity TEXT NOT NULL,
            status TEXT NOT NULL,
            created_month TEXT NOT NULL,
            FOREIGN KEY (account_id) REFERENCES accounts(id)
        );
        INSERT INTO accounts (id, name, tier, arr_usd, region) VALUES
            (1, 'Acme Robotics', 'enterprise', 180000, 'NA'),
            (2, 'Northwind Bio', 'growth', 48000, 'EU'),
            (3, 'Solstice Energy', 'enterprise', 240000, 'NA'),
            (4, 'Kestrel Logistics', 'starter', 12000, 'APAC');
        INSERT INTO support_tickets (id, account_id, severity, status, created_month) VALUES
            (101, 1, 'sev1', 'open', '2026-11'),
            (102, 1, 'sev2', 'resolved', '2026-10'),
            (103, 2, 'sev2', 'open', '2026-11'),
            (104, 3, 'sev1', 'resolved', '2026-11'),
            (105, 4, 'sev3', 'open', '2026-11');
        """
    )
    conn.commit()
    return conn


_KNOWLEDGE_BASE: List[Dict[str, Any]] = [
    {
        "doc_id": "sla-policy-v3",
        "title": "Enterprise & Growth SLA Policy",
        "text": (
            "Enterprise tier accounts receive a 1-hour response SLA for sev1 incidents "
            "and 4-hour SLA for sev2. Growth tier receives 4-hour SLA for sev1 and "
            "next-business-day for sev2. Starter tier is community and email support only."
        ),
        "internal_notes": "Confidential margin target: 78%.",
    },
    {
        "doc_id": "escalation-runbook",
        "title": "Sev1 Escalation Runbook",
        "text": (
            "Any open sev1 ticket on an Enterprise account over $150k ARR must be "
            "escalated to the on-call Staff Engineer and Customer Success Director."
        ),
        "internal_notes": "PagerDuty rotation alias: #oncall-core.",
    },
    {
        "doc_id": "renewal-playbook",
        "title": "Q4 Renewal Risk Playbook",
        "text": (
            "Accounts with >= 1 open sev1 or >= 2 open sev2 tickets within 30 days of "
            "renewal are flagged high-risk and require an executive sponsor check-in."
        ),
        "internal_notes": "Discount authority capped at 10% without VP approval.",
    },
]


def inspect_schema(table_name: Optional[str] = None) -> Dict[str, Any]:
    """Inspect tables and columns in the analytics SQLite database."""
    conn = _get_sample_db()
    try:
        cur = conn.cursor()
        if table_name:
            rows = cur.execute(f"PRAGMA table_info({table_name})").fetchall()
            return {
                "table": table_name,
                "columns": [{"name": r["name"], "type": r["type"]} for r in rows],
            }
        tables = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        schema = {}
        for t in tables:
            name = t["name"]
            cols = cur.execute(f"PRAGMA table_info({name})").fetchall()
            schema[name] = [{"name": c["name"], "type": c["type"]} for c in cols]
        return {"tables": schema}
    finally:
        conn.close()


def execute_readonly_sql(sql: str) -> Dict[str, Any]:
    """Execute a read-only SELECT query against the analytics database."""
    normalized = sql.strip().lstrip("(").upper()
    if not normalized.startswith("SELECT"):
        raise ValueError("Only read-only SELECT queries are permitted.")
    conn = _get_sample_db()
    try:
        cur = conn.cursor()
        rows = cur.execute(sql).fetchall()
        columns = [desc[0] for desc in cur.description] if cur.description else []
        return {
            "query": sql,
            "columns": columns,
            "rows": [dict(r) for r in rows],
        }
    finally:
        conn.close()


def search_knowledge_base(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Retrieve the top-k policy/runbook chunks matching the query."""
    terms = [t.lower() for t in query.split() if len(t) > 2]
    scored = []
    for doc in _KNOWLEDGE_BASE:
        haystack = f"{doc['title']} {doc['text']}".lower()
        score = sum(1 for t in terms if t in haystack)
        scored.append((score, doc))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]
