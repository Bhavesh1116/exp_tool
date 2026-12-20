"""Unit tests for all detectors, decision engine, and PDF annotator (independent of Tesseract binary)."""

from __future__ import annotations

import io
import numpy as np
import cv2
from pypdf import PdfReader, PdfWriter

from src.config_loader import load_config
from src.decision_engine import decide_verdict
from src.detectors.add_info_detector import detect_add_info_document
from src.detectors.checkbox_detector import detect_checkboxes_on_page
from src.detectors.handwriting_detector import detect_handwriting_on_page
from src.detectors.keyword_detector import detect_keywords_on_page
from src.detectors.service_plan_detector import detect_service_matrix_findings
from src.models import OCRLine, OCRWord, PageData, PageFinding
from src.pdf_annotator import annotate_pdf


def test_keyword_detector_short_word_boundaries_and_fuzzy() -> None:
    cfg = load_config()
    lines = [
        OCRLine(
            text="Current claim status is pending review.",
            masked_text="Current claim status is pending review.",
            bbox=(50, 100, 600, 130),
            avg_conf=92.0,
        ),
        OCRLine(
            text="Please process as Exped1ted AppeaI within 72 hours.",
            masked_text="Please process as Exped1ted AppeaI within 72 hours.",
            bbox=(50, 160, 700, 190),
            avg_conf=88.0,
        ),
        OCRLine(
            text="This request is NOT expedited and follows standard review.",
            masked_text="This request is NOT expedited and follows standard review.",
            bbox=(50, 220, 700, 250),
            avg_conf=91.0,
        ),
        OCRLine(
            text="Delay may seriously jeopardize life or cause death.",
            masked_text="Delay may seriously jeopardize life or cause death.",
            bbox=(50, 280, 700, 310),
            avg_conf=90.0,
        ),
    ]

    findings = detect_keywords_on_page(1, lines, cfg)
    categories = [(f.category, f.bbox) for f in findings]

    # Line 1 ("status") must NOT false-match "stat"
    assert all(bbox != (50, 100, 600, 130) for _, bbox in categories)
    # Line 2 ("Exped1ted AppeaI" + "72 hours") must match EXPEDITED
    assert ("EXPEDITED", (50, 160, 700, 190)) in categories
    # Line 3 ("NOT expedited") must be suppressed by negation guard
    assert ("EXPEDITED", (50, 220, 700, 250)) not in categories
    # Line 4 ("seriously jeopardize" / "death") must match LIFE_RISK
    assert ("LIFE_RISK", (50, 280, 700, 310)) in categories


def test_checkbox_detector_checked_vs_unchecked() -> None:
    cfg = load_config()
    canvas = np.zeros((400, 900), dtype=np.uint8)

    # Box 1 (left): UNCHECKED Standard
    cv2.rectangle(canvas, (60, 100), (94, 134), 255, thickness=3)
    # Box 2 (right): CHECKED Expedited (bold X inside)
    cv2.rectangle(canvas, (360, 100), (394, 134), 255, thickness=3)
    cv2.line(canvas, (365, 105), (389, 129), 255, thickness=4)
    cv2.line(canvas, (389, 105), (365, 129), 255, thickness=4)

    lines = [
        OCRLine(
            text="Standard",
            masked_text="Standard",
            bbox=(115, 102, 240, 132),
            avg_conf=95.0,
            words=[OCRWord("Standard", 95.0, (115, 102, 240, 132), 1, 1, 1)],
        ),
        OCRLine(
            text="Expedited",
            masked_text="Expedited",
            bbox=(415, 102, 560, 132),
            avg_conf=95.0,
            words=[OCRWord("Expedited", 95.0, (415, 102, 560, 132), 1, 1, 2)],
        ),
    ]

    findings, unchecked, boxes = detect_checkboxes_on_page(1, canvas, lines, cfg)
    assert len(boxes) == 2
    assert len(findings) == 1
    assert findings[0].category == "EXPEDITED"
    assert findings[0].detector == "checkbox"
    assert len(unchecked) == 0


def test_handwriting_detector_catches_residual_ink_strokes() -> None:
    cfg = load_config()
    canvas = np.zeros((600, 900), dtype=np.uint8)
    # Draw irregular handwritten-like loops outside any OCR printed box
    pts = np.array(
        [[120, 320], [145, 295], [165, 335], [190, 298], [215, 332], [240, 300], [270, 328], [295, 295]],
        dtype=np.int32,
    )
    cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=4)
    cv2.polylines(canvas, [pts + np.array([0, 38])], isClosed=False, color=255, thickness=4)

    findings = detect_handwriting_on_page(1, canvas, words=[], cfg=cfg)
    assert len(findings) >= 1
    assert all(f.category == "NEEDS_REVIEW" and f.detector == "handwriting" for f in findings)


def test_add_info_detector_and_decision_priority() -> None:
    cfg = load_config()
    sparse_lines = [
        (1, [OCRLine("Member Name: [PHI_MASKED]", "Member Name: [PHI_MASKED]", (10, 10, 200, 40), 90.0)])
    ]
    add_findings = detect_add_info_document(sparse_lines, cfg)
    assert len(add_findings) == 1
    assert decide_verdict(add_findings, cfg) == "NEEDS REVIEW"

    exp_finding = PageFinding(1, "EXPEDITED", "keyword", "EXPEDITED: urgent", "Urgent review", (10, 50, 300, 80))
    assert decide_verdict(add_findings + [exp_finding], cfg) == "EXPEDITED"
    assert decide_verdict([], cfg) == "STANDARD"


def test_pdf_annotator_draws_page_and_line_tags() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    src_buf = io.BytesIO()
    writer.write(src_buf)
    src_bytes = src_buf.getvalue()

    pdata = PageData(
        page_num=1,
        raw_gray=np.zeros((100, 100), dtype=np.uint8),
        cleaned_gray=np.zeros((100, 100), dtype=np.uint8),
        binary=np.zeros((100, 100), dtype=np.uint8),
        img_width=1700,
        img_height=2200,
        pdf_width=612.0,
        pdf_height=792.0,
    )
    findings = [
        PageFinding(1, "EXPEDITED", "keyword", "EXPEDITED: 72 hours", "72 hours", (100, 200, 800, 250)),
        PageFinding(1, "LIFE_RISK", "keyword", "LIFE/DEATH RISK: death", "risk of death", (100, 300, 800, 350)),
    ]
    out_bytes = annotate_pdf(src_bytes, [pdata], findings, "EXPEDITED")

    out_reader = PdfReader(io.BytesIO(out_bytes))
    assert len(out_reader.pages) == 1
    annots = out_reader.pages[0].get("/Annots") or []
    assert len(annots) == 2
    assert out_reader.metadata is not None
    assert out_reader.metadata.get("/Producer") == "Expedited Appeal Triage (Offline Zero-Storage)"


def test_pdf_validation_and_expanded_phi_masking() -> None:
    import pytest
    from src.pdf_processor import validate_pdf_bytes
    from src.phi_masker import mask_phi

    with pytest.raises(ValueError, match="empty"):
        validate_pdf_bytes(b"")
    with pytest.raises(ValueError, match="header"):
        validate_pdf_bytes(b"NOT_A_PDF_FILE")
    with pytest.raises(ValueError, match="maximum allowed size"):
        validate_pdf_bytes(b"%PDF-1.4\n" + b"0" * 100, max_bytes=50)

    sample = (
        "Attn: John Doe | MBI: 1EG4TE5MK72 | Address: 123 Main Street | "
        "DOB: 04/12/1968 | Service Date: 10/14/2026 | "
        "Requesting EXPEDITED APPEAL within 72 hours."
    )
    masked = mask_phi(sample)
    assert "John Doe" not in masked
    assert "1EG4TE5MK72" not in masked
    assert "123 Main Street" not in masked
    assert "04/12/1968" not in masked
    assert "10/14/2026" not in masked
    assert "EXPEDITED APPEAL" in masked
    assert "72 hours" in masked


def test_ag_sop_keywords_and_ny_federal_court_rule() -> None:
    cfg = load_config()
    sop_samples = [
        "Need immediate attention for this member.",
        "This medication is badly needed right away.",
        "Provider marked order STATIM and imperative.",
        "Please process promptly and quickly.",
        "This is a court ordered coverage directive.",
        "Notice from State of New York Department of Health.",
        "Filing from United States District Court.",
    ]
    for i, text in enumerate(sop_samples, start=1):
        line = OCRLine(text=text, masked_text=text, bbox=(10, i * 40, 700, i * 40 + 28), avg_conf=95.0)
        findings = detect_keywords_on_page(1, [line], cfg)
        assert any(f.category == "EXPEDITED" for f in findings), f"Missed SOP phrase in: {text}"


def test_service_plan_matrix_rules() -> None:
    def _pages(text: str):
        return [(1, [OCRLine(text=text, masked_text=text, bbox=(10, 40, 700, 70), avg_conf=95.0)])]

    # 1. All-Yes service (Inpatient Rehabilitation) -> EXPEDITED even when plan is unknown
    f_all_yes, _ = detect_service_matrix_findings(_pages("Appeal for Inpatient Rehabilitation stay"))
    assert any(f.category == "EXPEDITED" and f.detector == "service_matrix" for f in f_all_yes)

    # 2. Outpatient Therapy: Medicare=No, Medicaid/HARP=Yes, Unknown=NEEDS_REVIEW
    f_medicare, _ = detect_service_matrix_findings(_pages("Denial of Outpatient Physical Therapy"), selected_plan="Medicare")
    assert f_medicare == []
    f_medicaid, _ = detect_service_matrix_findings(_pages("Denial of Outpatient Physical Therapy"), selected_plan="Medicaid/HARP")
    assert any(f.category == "EXPEDITED" for f in f_medicaid)
    f_unknown, _ = detect_service_matrix_findings(_pages("Denial of Outpatient Physical Therapy"), selected_plan=None)
    assert any(f.category == "NEEDS_REVIEW" for f in f_unknown)

    # 3. CDPAS Admin Termination exception -> All plans No (even for CompleteCare)
    f_cdpas_admin, _ = detect_service_matrix_findings(
        _pages("CDPAS administrative termination due to no physician order"),
        selected_plan="CompleteCare",
    )
    assert f_cdpas_admin == []

    # 4. Social Day Care: Increase on CompleteCare=Yes; Termination/Reduction=No
    f_sdc_inc, _ = detect_service_matrix_findings(
        _pages("Appeal for denial of increase in Social Day Care services"),
        selected_plan="CompleteCare",
    )
    assert any(f.category == "EXPEDITED" for f in f_sdc_inc)
    f_sdc_term, _ = detect_service_matrix_findings(
        _pages("Social Day Care termination of services"),
        selected_plan="CompleteCare",
    )
    assert f_sdc_term == []
