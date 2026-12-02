from typing import List, Optional
from pydantic import BaseModel, Field


class LeadProfile(BaseModel):
    id: str
    company: str
    domain: str
    contact_name: str
    contact_title: str
    email: str
    industry: str
    internal_crm_notes: Optional[str] = None


class OutreachDraft(BaseModel):
    lead_id: str
    company: str
    contact_email: str
    fit_score: int = Field(ge=0, le=100)
    personalization_hooks: List[str] = Field(default_factory=list)
    subject: str
    body: str


class SentReceipt(BaseModel):
    lead_id: str
    status: str
    dry_run: bool
    message_id: str


class FetchLeadsInput(BaseModel):
    campaign_brief: str
    max_leads: int = Field(default=5, ge=1, le=25)


class CompanyEnrichInput(BaseModel):
    company: str
    domain: str


class SendOutreachInput(BaseModel):
    lead_id: str
    to_email: str
    subject: str
    body: str
    dry_run: bool = True
