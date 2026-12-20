"""Add-Info / Low-Appeal-Content Detector.

Identifies faxes that contain very little text or lack appeal-related markers
(e.g., member-only "Add Info" cover sheets) so they are routed to NEEDS REVIEW
for SME verification rather than silently marked STANDARD.
"""

from __future__ import annotations

from src.config_loader import TriageConfig
from src.models import OCRLine, PageFinding


def detect_add_info_document(
    all_pages_lines: list[tuple[int, list[OCRLine]]],
    cfg: TriageConfig,
) -> list[PageFinding]:
    """Check document-wide appeal content richness across all pages."""
    total_words = 0
    matched_markers = 0

    for _, lines in all_pages_lines:
        for line in lines:
            lowered = line.masked_text.lower()
            words = [w for w in lowered.split() if len(w) >= 2]
            total_words += len(words)
            for marker in cfg.appeal_content_markers:
                if marker in lowered:
                    matched_markers += 1

    if total_words < cfg.min_appeal_words or matched_markers < cfg.min_appeal_markers:
        first_page = all_pages_lines[0][0] if all_pages_lines else 1
        return [
            PageFinding(
                page_num=first_page,
                category="NEEDS_REVIEW",
                detector="add_info",
                label="NEEDS REVIEW: Low / No Appeal Content (Possible Add Info)",
                masked_snippet=(
                    f"Only {total_words} readable words and {matched_markers} appeal markers found — route to SME."
                ),
                bbox=(30, 30, 950, 120),
                confidence=0.80,
            )
        ]
    return []
