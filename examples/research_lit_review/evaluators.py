from typing import Any, Dict


def gap_quality_eval(state: Dict[str, Any], output: Any) -> Dict[str, Any]:
    """Evaluate whether identified research gaps cite supporting paper IDs."""
    if not isinstance(output, dict):
        return {"gap_grounding_rate": 0.0, "gap_count": 0}
    gaps = output.get("gaps") or []
    if not gaps:
        return {"gap_grounding_rate": 0.0, "gap_count": 0}
    grounded = sum(1 for g in gaps if isinstance(g, dict) and g.get("evidence_paper_ids"))
    return {
        "gap_grounding_rate": grounded / len(gaps),
        "gap_count": len(gaps),
    }
