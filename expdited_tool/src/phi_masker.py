"""Internal PHI Masker.

Masks member/patient identifiers in extracted text before keyword matching,
UI summaries, or diagnostics see any text. Nothing is ever persisted to disk.
"""

from __future__ import annotations

import re


# Label-guided PHI patterns (strip values following member/patient labels)
_LABELED_PHI_PATTERN = re.compile(
    r"""(?ix)
    \b(
        member\s*(?:name|id|\#|no\.?|number) |
        patient\s*(?:name|id|\#|no\.?|number) |
        subscriber\s*(?:name|id|\#|no\.?) |
        enrollee\s*(?:name|id) |
        beneficiary\s*(?:name|id) |
        medicare\s*(?:id|\#|no\.?|number|mbi) |
        medicaid\s*(?:id|\#|no\.?) |
        policy\s*(?:id|\#|no\.?|number) |
        group\s*(?:id|\#|no\.?|number) |
        claim\s*(?:id|\#|no\.?|number) |
        mrn |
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

# Standalone direct identifier patterns
_SSN_PATTERN = re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
_DOB_PATTERN = re.compile(
    r"(?i)\b(?:dob|birth)\s*[:\-]?\s*\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b"
)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ZIP_LINE_PATTERN = re.compile(r"(?i)\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
_LONG_ID_PATTERN = re.compile(r"\b[A-Z]{1,3}\d{6,12}\b|\b\d{9,12}\b")


def mask_phi(text: str) -> str:
    """Return a copy of `text` with likely PHI identifiers replaced by `[PHI_MASKED]`."""
    if not text:
        return ""

    # Preserve appeal-type words if a line happens to combine labels, while masking values
    def _replace_labeled(match: re.Match[str]) -> str:
        label = match.group(1)
        value = match.group(2).strip()
        # Do not mask clinical/appeal phrases if label matched loosely before an appeal keyword
        lowered_val = value.lower()
        if any(
            safe in lowered_val
            for safe in (
                "expedit",
                "urgent",
                "standard",
                "appeal",
                "72 hour",
                "24 hour",
                "death",
                "life",
                "new york",
                "state of ny",
                "court",
                "federal",
                "statim",
                "emergency",
            )
        ):
            return f"{label}: {value}"
        return f"{label}: [PHI_MASKED]"

    masked = _LABELED_PHI_PATTERN.sub(_replace_labeled, text)
    masked = _SSN_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _DOB_PATTERN.sub("DOB: [PHI_MASKED]", masked)
    masked = _PHONE_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _EMAIL_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _ZIP_LINE_PATTERN.sub("[PHI_MASKED]", masked)
    masked = _LONG_ID_PATTERN.sub("[PHI_MASKED]", masked)
    return masked
