"""Deterministic Decision Engine for Expedited Appeal FAX Triage."""

from __future__ import annotations

from src.config_loader import TriageConfig
from src.models import FinalVerdict, PageFinding


def decide_verdict(findings: list[PageFinding], cfg: TriageConfig) -> FinalVerdict:
    """Compute final document-level verdict using zero-miss compliance priority.

    Priority order:
    1. EXPEDITED: Any confirmed EXPEDITED finding (keyword or ticked checkbox),
       or any LIFE_RISK finding when `cfg.life_risk_triggers_expedited` is True.
    2. NEEDS REVIEW: Any LIFE_RISK (if not auto-expedited), handwriting region,
       unclear checkbox, or Add-Info low-content finding.
    3. STANDARD: Zero risk/expedited/review flags found.
    """
    has_expedited = any(f.category == "EXPEDITED" for f in findings)
    has_life_risk = any(f.category == "LIFE_RISK" for f in findings)
    has_review = any(f.category == "NEEDS_REVIEW" for f in findings)

    if has_expedited or (has_life_risk and cfg.life_risk_triggers_expedited):
        return "EXPEDITED"
    if has_life_risk or has_review:
        return "NEEDS REVIEW"
    return "STANDARD"
