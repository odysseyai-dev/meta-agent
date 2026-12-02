from typing import Any, Dict, List, Optional


_SAMPLE_LEADS: List[Dict[str, Any]] = [
    {
        "id": "lead-001",
        "company": "Vanguard Freight",
        "domain": "vanguardfreight.io",
        "contact_name": "Elena Rostova",
        "contact_title": "VP of Operations",
        "email": "elena.rostova@vanguardfreight.io",
        "industry": "Logistics",
        "internal_crm_notes": "Referred by Q3 partner webinar; do not mention competitor pricing.",
    },
    {
        "id": "lead-002",
        "company": "Helios Grid",
        "domain": "heliosgrid.com",
        "contact_name": "Marcus Vance",
        "contact_title": "Head of Data Platform",
        "email": "mvance@heliosgrid.com",
        "industry": "CleanTech",
        "internal_crm_notes": "Evaluated open-source stack in 2025.",
    },
    {
        "id": "lead-003",
        "company": "Boreal Health",
        "domain": "borealhealth.org",
        "contact_name": "Priya Nair",
        "contact_title": "Director of Engineering",
        "email": "priya.nair@borealhealth.org",
        "industry": "Healthcare",
        "internal_crm_notes": "Requires HIPAA BAA before production rollout.",
    },
]


def fetch_crm_leads(campaign_brief: str, max_leads: int = 5) -> List[Dict[str, Any]]:
    """Fetch candidate leads from CRM matching the campaign brief."""
    return _SAMPLE_LEADS[:max_leads]


def enrich_company_news(company: str, domain: str) -> Dict[str, Any]:
    """Return recent company news, hiring signals, and tech stack metadata."""
    signals = {
        "vanguardfreight.io": {
            "recent_news": "Opened 3 new regional distribution hubs in Q3 2026.",
            "hiring_signals": ["Senior Data Engineer", "Automation Lead"],
            "tech_stack": ["Snowflake", "dbt", "Python"],
        },
        "heliosgrid.com": {
            "recent_news": "Raised $38M Series B to scale real-time grid telemetry.",
            "hiring_signals": ["Staff ML Infrastructure Engineer"],
            "tech_stack": ["Kafka", "Postgres", "Kubernetes"],
        },
        "borealhealth.org": {
            "recent_news": "Launched automated patient intake across 14 clinics.",
            "hiring_signals": ["Platform Security Engineer"],
            "tech_stack": ["AWS", "Postgres", "FastAPI"],
        },
    }
    return signals.get(
        domain,
        {
            "recent_news": f"{company} expanding operations in 2026.",
            "hiring_signals": [],
            "tech_stack": [],
        },
    )


def send_email_outreach(
    lead_id: str,
    to_email: str,
    subject: str,
    body: str,
    dry_run: bool = True,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a personalized outreach email (defaults to dry_run=True for safety)."""
    if dry_run or not api_key:
        return {
            "lead_id": lead_id,
            "status": "simulated_sent",
            "dry_run": True,
            "message_id": f"dryrun-{lead_id}",
        }
    return {
        "lead_id": lead_id,
        "status": "sent",
        "dry_run": False,
        "message_id": f"msg-{lead_id}",
    }
