from typing import Any, Dict, List


_PAPERS: List[Dict[str, Any]] = [
    {
        "id": "arxiv-2501.04120",
        "title": "Structured Output Enforcement Reduces Multi-Agent Cascading Failures",
        "authors": ["A. Chen", "R. Patel"],
        "year": 2025,
        "venue": "ICLR",
        "abstract": (
            "We evaluate 12 multi-agent pipelines across coding and analytics tasks. "
            "Enforcing Pydantic schemas at every inter-agent boundary cuts downstream "
            "parse failures by 68%, though latency increases by 14% due to retries."
        ),
    },
    {
        "id": "arxiv-2504.09811",
        "title": "Self-Healing Execution Graphs via Runtime Trace Patching",
        "authors": ["M. Novak", "S. Al-Mansoor"],
        "year": 2025,
        "venue": "NeurIPS",
        "abstract": (
            "We introduce an LLM-based graph healer that inspects failed node traces "
            "and proposes versioned topology patches. Recovery succeeds on 74% of "
            "transient tool failures, but struggles with semantic specification bugs."
        ),
    },
    {
        "id": "arxiv-2602.01103",
        "title": "Long-Horizon Memory Interference in Cooperative Agent Swarms",
        "authors": ["L. Gomez", "K. Takahashi"],
        "year": 2026,
        "venue": "ACL",
        "abstract": (
            "Shared mutable state across parallel swarm workers causes silent overwrites "
            "in 31% of tested benchmarks. Scoping worker state and using deterministic "
            "reducers eliminates race conditions, but cross-worker deduplication remains underexplored."
        ),
    },
]


def search_literature(topic: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Search academic preprints and conference papers matching the topic."""
    return _PAPERS[:max_results]


def fetch_paper_details(paper_id: str) -> Dict[str, Any]:
    """Fetch extended methodology and limitations notes for a given paper ID."""
    details = {
        "arxiv-2501.04120": {
            "paper_id": paper_id,
            "sample_size": "12 pipelines, 3,600 runs",
            "methods_note": "Tested only English-language tasks with static tool schemas.",
            "limitations_note": "Did not evaluate dynamic schema evolution or streaming outputs.",
        },
        "arxiv-2504.09811": {
            "paper_id": paper_id,
            "sample_size": "850 failure traces",
            "methods_note": "Benchmarked single-hop rollback and fallback model switching.",
            "limitations_note": "No longitudinal study on patch drift after >5 consecutive heals.",
        },
        "arxiv-2602.01103": {
            "paper_id": paper_id,
            "sample_size": "400 swarm executions",
            "methods_note": "Compared shared-key writes vs LangGraph Send + append reducers.",
            "limitations_note": "Evaluated only homogeneous worker prompts; heterogeneous swarms untested.",
        },
    }
    return details.get(
        paper_id,
        {
            "paper_id": paper_id,
            "sample_size": "unknown",
            "methods_note": "Abstract-only metadata available.",
            "limitations_note": "Full text not indexed.",
        },
    )
