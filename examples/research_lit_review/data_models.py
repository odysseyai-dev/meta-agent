from typing import List
from pydantic import BaseModel, Field


class PaperRecord(BaseModel):
    id: str
    title: str
    authors: List[str] = Field(default_factory=list)
    year: int
    venue: str
    abstract: str


class PaperExtraction(BaseModel):
    paper_id: str
    title: str
    methodology: str
    key_findings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    relevance_score: int = Field(ge=0, le=100)


class ResearchGap(BaseModel):
    title: str
    evidence_paper_ids: List[str] = Field(default_factory=list)
    rationale: str
    proposed_hypothesis: str


class GapReport(BaseModel):
    research_question: str
    themes: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    gaps: List[ResearchGap] = Field(default_factory=list)
    recommended_next_study: str


class LitSearchInput(BaseModel):
    topic: str
    max_results: int = Field(default=5, ge=1, le=20)


class FetchFullTextInput(BaseModel):
    paper_id: str
