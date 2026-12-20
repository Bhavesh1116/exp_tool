"""Internal HIPAA Safe-Harbor-Aligned PHI Masker.

Masks member/patient/provider identifiers in extracted text before keyword matching,
UI summaries, PDF annotation popups, or diagnostics see any text. Nothing is persisted to disk.
"""

from __future__ import annotations

import re


# Safe clinical/appeal/service terms that must never be masked if a label appears nearby
_SAFE_CLINICAL_TERMS = (
    "expedit",
    "urgent",
    "standard",
    "appeal",
    "72 hour",
    "24 hour",
    "48 hour",
    "death",
    "life",
    "new york",
    "state of ny",
    "court",
    "federal",
    "statim",
    "emergency",
    "medicaid",
    "medicare",
    "harp",
    "completecare",
    "inpatient",
    "outpatient",
    "rehabilitation",
    "behavioral",
    "therapy",
    "social day care",
    "cdpas",
)

# Label-guided PHI patterns (strip values following member/patient/account labels)
_LABELED_PHI_PATTERN = re.compile(
    r"""(?ix)
    \b(
        member\s*(?:name|id|\#|no\.?|number) |
        patient\s*(?:name|id|\#|no\.?|number) |
        subscriber\s*(?:name|id|\#|no\.?|number) |
        enrollee\s*(?:name|id) |
        beneficiary\s*(?:name|id) |
        medicare\s*(?:id|\#|no\.?|number|mbi) |
        medicaid\s*(?:id|\#|no\.?) |
        policy\s*(?:id|\#|no\.?|number) |
        group\s*(?:id|\#|no\.?|number) |
        claim\s*(?:id|\#|no\.?|number) |
        account\s*(?:id|\#|no\.?|number) |
        acct\s*(?:id|\#|no\.?|number)? |
        auth(?:orization)?\s*(?:id|\#|no\.?|number) |
        provider\s*(?:name|id|npi) |
        attending\s*(?:physician|provider)? |
        referring\s*(?:physician|provider)? |
        attn |
        mrn |
        npi |
        hicn |
        mbi |
        ssn |
        social\s+security |
        dob |
        date\s+of\s+birth |
        birth\s*date |
        address |
        street |
        phone |
        telephone |
        tel |
        cell |
        fax\s*(?:no\.?|number|\#)? |
        email
    )\b
    \s*[:\-]?\s*
    ([^\r\n;,|]{2,45})
    """,
)

# Standalone direct identifier patterns (HIPAA Safe Harbor aligned)
_SSN_PATTERN = re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
_DOB_PATTERN = re.compile(
    r"(?i)\b(?:dob|birth)\s*[:\-]?\s*\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b"
)
_FULL_DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|(?:19|20)\d{2}[/\-]\d{1,2}[/\-]\d{1,2})\b"
)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ZIP_LINE_PATTERN = re.compile(r"(?i)\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
_STREET_PATTERN = re.compile(
    r"(?i)\b\d{1,5}\s+[A-Za-z0-9.'\-\s]{2,28}\s+(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Drive|Dr|Lane|Ln|Court|Ct|Way|Parkway|Pkwy)\.?\b"
)
_MBI_PATTERN = re.compile(r"\b[1-9][A-Z][0-9A-Z]\d-?[A-Z][0-9A-Z]\d-?[A-Z]{2}\d{2}\b")
_LONG_ID_PATTERN = re.compile(r"\b[A-Z]{1,3}\d{6,12}\b|\b\d{9,12}\b")


def mask_phi(text: str) -> str:
    """Return a copy of `text` with likely PHI identifiers replaced by `[PHI_MASKED]`."""
    if not text:
        return ""

    def _replace_labeled(match: re.Match[str]) -> str:
        label = match.group(1)
        value = match.group(2).strip()
        lowered_val = value.lower()
        if any(safe in lowered_val for safe in _SAFE_CLINICAL_TERMS):
            return f"{label}: {value}"
        return f"{label}: [PHI_MASKED]"

    masked = _LABELED_PHI_PATTERN.sub(_replace_labeled, text)
    masked = _SSN_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _DOB_PATTERN.sub("DOB: [PHI_MASKED]", masked)
    masked = _FULL_DATE_PATTERN.sub("[DATE_MASKED]", masked)
    masked = _PHONE_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _EMAIL_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _STREET_PATTERN.sub("[ADDRESS_MASKED]", masked)
    masked = _ZIP_LINE_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _MBI_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _LONG_ID_PATTERN.sub("[PHI_MASKED]", masked)
    return masked
