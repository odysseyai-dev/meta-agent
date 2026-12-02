from typing import Any, Dict


def grounding_eval(state: Dict[str, Any], output: Any) -> Dict[str, Any]:
    """Verify the final answer cites SQL and/or doc sources when available."""
    if not isinstance(output, dict):
        return {"grounded": False, "score": 0.0}
    has_sql = bool(output.get("sql_citations"))
    has_docs = bool(output.get("doc_citations"))
    grounded = has_sql or has_docs
    return {"grounded": grounded, "score": 1.0 if grounded else 0.0}
