"""Shared data models for the Expedited Appeal FAX Triage pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


TagCategory = Literal["EXPEDITED", "LIFE_RISK", "NEEDS_REVIEW"]
FinalVerdict = Literal["EXPEDITED", "NEEDS REVIEW", "STANDARD"]


@dataclass
class OCRWord:
    text: str
    conf: float
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in preprocessed image pixels
    block_num: int
    par_num: int
    line_num: int


@dataclass
class OCRLine:
    text: str
    masked_text: str
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in preprocessed image pixels
    avg_conf: float
    words: list[OCRWord] = field(default_factory=list)


@dataclass
class PageData:
    page_num: int  # 1-based page index
    raw_gray: object  # numpy.ndarray (uint8 grayscale at target DPI)
    cleaned_gray: object  # numpy.ndarray (uint8 denoised/deskewed grayscale)
    binary: object  # numpy.ndarray (uint8 binary ink=255 on 0 background)
    img_width: int
    img_height: int
    pdf_width: float
    pdf_height: float
    deskew_angle: float = 0.0
    lines: list[OCRLine] = field(default_factory=list)
    words: list[OCRWord] = field(default_factory=list)


@dataclass
class PageFinding:
    page_num: int
    category: TagCategory
    detector: str  # "keyword" | "checkbox" | "handwriting" | "add_info"
    label: str  # Short badge shown on the output PDF
    masked_snippet: str  # PHI-masked snippet for UI display
    bbox: tuple[int, int, int, int] | None = None
    confidence: float = 1.0


@dataclass
class DocumentResult:
    verdict: FinalVerdict
    total_pages: int
    findings: list[PageFinding] = field(default_factory=list)
    detected_plan: str | None = None
    processing_ms: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def flagged_pages(self) -> list[int]:
        return sorted({f.page_num for f in self.findings})
