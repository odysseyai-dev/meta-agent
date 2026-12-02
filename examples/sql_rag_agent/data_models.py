from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class QueryRoute(BaseModel):
    mode: Literal["sql_only", "rag_only", "hybrid", "unclear"]
    rationale: str
    rewritten_sql_intent: Optional[str] = None
    rewritten_rag_intent: Optional[str] = None


class SchemaInspectInput(BaseModel):
    table_name: Optional[str] = Field(
        default=None,
        description="Optional table name to inspect; omit to list all tables.",
    )


class SqlQueryInput(BaseModel):
    sql: str = Field(description="Read-only SELECT SQL query to execute.")


class SqlResult(BaseModel):
    query: str
    columns: List[str] = Field(default_factory=list)
    rows: List[Dict[str, Any]] = Field(default_factory=list)
    summary: str


class RagSearchInput(BaseModel):
    query: str = Field(description="Semantic search query for the knowledge base.")
    top_k: int = Field(default=3, ge=1, le=10)


class RagResult(BaseModel):
    chunks: List[Dict[str, Any]] = Field(default_factory=list)
    summary: str


class CitedAnswer(BaseModel):
    answer: str
    sql_citations: List[str] = Field(default_factory=list)
    doc_citations: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
