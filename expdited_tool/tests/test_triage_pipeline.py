"""Comprehensive zero-AI, zero-storage synthetic FAX PDF triage tests."""

from __future__ import annotations

import io
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader
import pytest
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from src.config_loader import load_config
from src.ocr_engine import resolve_tesseract_cmd
from src.phi_masker import mask_phi
from src.pipeline import process_fax_pdf


def _get_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _make_scanned_fax_pdf(
    pages_spec: list[dict],
    dpi: int = 200,
) -> bytes:
    """Create a realistic image-only (non-searchable) scanned FAX PDF in memory."""
    pdf_buf = io.BytesIO()
    pdf_canvas = canvas.Canvas(pdf_buf, pagesize=(612, 792))
    width_px, height_px = int(8.5 * dpi), int(11.0 * dpi)
    font_body = _get_font(28)
    font_title = _get_font(36)

    for spec in pages_spec:
        img = Image.new("L", (width_px, height_px), color=255)
        draw = ImageDraw.Draw(img)

        y = 110
        if spec.get("title"):
            draw.text((100, y), spec["title"], fill=0, font=font_title)
            y += 75

        for line in spec.get("lines", []):
            draw.text((100, y), line, fill=0, font=font_body)
            y += 48

        # Draw checkboxes: list of (x, y, label, checked_bool)
        for cb_x, cb_y, label, checked in spec.get("checkboxes", []):
            box_size = 34
            draw.rectangle(
                [cb_x, cb_y, cb_x + box_size, cb_y + box_size],
                outline=0,
                width=3,
            )
            if checked:
                # Draw bold X / checkmark inside box
                draw.line([cb_x + 5, cb_y + 5, cb_x + box_size - 5, cb_y + box_size - 5], fill=0, width=5)
                draw.line([cb_x + box_size - 5, cb_y + 5, cb_x + 5, cb_y + box_size - 5], fill=0, width=5)
            draw.text((cb_x + box_size + 18, cb_y + 1), label, fill=0, font=font_body)

        # Simulate messy handwritten strokes (no printed text)
        if spec.get("handwriting_box"):
            hx, hy = spec["handwriting_box"]
            # Draw irregular cursive-like loops
            pts = [
                (hx, hy + 25),
                (hx + 20, hy + 5),
                (hx + 35, hy + 38),
                (hx + 55, hy + 8),
                (hx + 75, hy + 35),
                (hx + 95, hy + 10),
                (hx + 120, hy + 32),
                (hx + 145, hy + 6),
                (hx + 170, hy + 30),
                (hx + 195, hy + 12),
                (hx + 220, hy + 28),
            ]
            draw.line(pts, fill=0, width=5)
            draw.line([(p[0], p[1] + 45) for p in pts], fill=0, width=5)

        arr = np.array(img)
        if spec.get("skew_deg"):
            h, w = arr.shape
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), spec["skew_deg"], 1.0)
            arr = cv2.warpAffine(arr, mat, (w, h), borderValue=255)

        if spec.get("add_noise"):
            rng = np.random.default_rng(42)
            noise_mask = rng.random(arr.shape) < 0.004
            arr[noise_mask] = 0

        pil_final = Image.fromarray(arr)
        buf = io.BytesIO()
        pil_final.save(buf, format="PNG")
        buf.seek(0)

        pdf_canvas.drawImage(ImageReader(buf), 0, 0, width=612, height=792)
        pdf_canvas.showPage()

    pdf_canvas.save()
    return pdf_buf.getvalue()


def test_phi_masker_strips_identifiers_and_keeps_appeal_terms() -> None:
    sample = (
        "Member Name: Jane Doe | DOB: 04/12/1968 | SSN: 123-45-6789 | "
        "Member ID: MBI99887766 | Phone: (555) 234-5678 | "
        "Requesting Expedited Appeal within 72 hours due to life threatening condition."
    )
    masked = mask_phi(sample)
    assert "Jane Doe" not in masked
    assert "04/12/1968" not in masked
    assert "123-45-6789" not in masked
    assert "MBI99887766" not in masked
    assert "234-5678" not in masked
    assert "Expedited Appeal" in masked
    assert "72 hours" in masked
    assert "life threatening" in masked


_TESS_AVAILABLE = resolve_tesseract_cmd() is not None


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_printed_expedited_appeal_detected_and_tagged() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "APPEAL REQUEST FORM",
                "lines": [
                    "Member Name: John Smith",
                    "Member ID: H123456789",
                    "Date of Service: 10/14/2026",
                    "Diagnosis: Acute chest pain requiring immediate cardiac intervention.",
                    "Provider is requesting an EXPEDITED APPEAL within 72 hours.",
                    "Clinical notes and denial letter attached for reconsideration.",
                ],
            }
        ]
    )
    cfg = load_config()
    result, tagged_pdf = process_fax_pdf(pdf_bytes, cfg)

    assert result.verdict == "EXPEDITED"
    assert result.total_pages == 1
    assert any(f.category == "EXPEDITED" and f.detector == "keyword" for f in result.findings)
    # Verify PHI never appears in finding snippets
    assert all("John Smith" not in f.masked_snippet for f in result.findings)
    assert all("H123456789" not in f.masked_snippet for f in result.findings)

    # Verify tagged PDF preserves exact page count and contains annotations
    out_reader = PdfReader(io.BytesIO(tagged_pdf))
    assert len(out_reader.pages) == 1
    annots = out_reader.pages[0].get("/Annots") or []
    assert len(annots) >= 1


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_standard_appeal_with_unchecked_expedited_option_not_false_positive() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "MEMBER APPEAL FORM",
                "lines": [
                    "Member Name: Alice Brown",
                    "Claim Number: 987654321",
                    "Please review this denial of prior authorization for physical therapy.",
                    "Provider submits clinical documentation supporting medical necessity.",
                    "Routine reconsideration requested under standard 30 day timeframe.",
                ],
                "checkboxes": [
                    (110, 500, "Standard", True),
                    (360, 500, "Expedited", False),
                ],
            }
        ]
    )
    cfg = load_config()
    result, _ = process_fax_pdf(pdf_bytes, cfg)

    assert result.verdict == "STANDARD"
    assert not any(f.category == "EXPEDITED" for f in result.findings)


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_ticked_expedited_checkbox_triggers_expedited() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "COVERAGE DETERMINATION APPEAL",
                "lines": [
                    "Member Name: Robert Taylor",
                    "Claim ID: 4455667788",
                    "Request for reconsideration of denied outpatient procedure.",
                    "Clinical rationale and physician signature attached below.",
                ],
                "checkboxes": [
                    (110, 440, "Standard", False),
                    (360, 440, "Expedited", True),
                ],
            }
        ]
    )
    cfg = load_config()
    result, _ = process_fax_pdf(pdf_bytes, cfg)

    assert result.verdict == "EXPEDITED"
    assert any(f.category == "EXPEDITED" and f.detector == "checkbox" for f in result.findings)


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_life_death_risk_triggers_life_risk_and_expedited() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "PHYSICIAN CLINICAL STATEMENT",
                "lines": [
                    "Patient Name: Maria Garcia",
                    "Diagnosis: Severe respiratory failure and sepsis.",
                    "Delay in treatment will seriously jeopardize the life of the patient",
                    "and creates an immediate risk of death or organ failure.",
                    "Physician requests immediate coverage reconsideration.",
                ],
            }
        ]
    )
    cfg = load_config()
    result, _ = process_fax_pdf(pdf_bytes, cfg)

    assert result.verdict == "EXPEDITED"
    assert any(f.category == "LIFE_RISK" for f in result.findings)


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_handwritten_region_flagged_as_needs_review() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "APPEAL COVER SHEET",
                "lines": [
                    "Claim denial reconsideration for outpatient MRI service.",
                    "Medical necessity records and physician order attached.",
                    "Standard processing requested per clinic policy.",
                ],
                "handwriting_box": (140, 460),
            }
        ]
    )
    cfg = load_config()
    result, _ = process_fax_pdf(pdf_bytes, cfg)

    assert result.verdict in ("NEEDS REVIEW", "EXPEDITED")
    assert any(f.detector == "handwriting" and f.category == "NEEDS_REVIEW" for f in result.findings)


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_add_info_sparse_fax_flagged_as_needs_review() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "FAX COVER",
                "lines": [
                    "Member Name: David Miller",
                    "Member ID: XY1234567",
                    "Phone: 555-888-9999",
                    "See attached.",
                ],
            }
        ]
    )
    cfg = load_config()
    result, _ = process_fax_pdf(pdf_bytes, cfg)

    assert result.verdict == "NEEDS REVIEW"
    assert any(f.detector == "add_info" for f in result.findings)
    assert all("David Miller" not in f.masked_snippet for f in result.findings)


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_skewed_and_noisy_fax_still_catches_expedited() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "URGENT APPEAL",
                "lines": [
                    "Member Name: Susan Clark",
                    "Denial reconsideration for critical oncology medication.",
                    "Requesting expedited review within 24 hours.",
                ],
                "skew_deg": 2.8,
                "add_noise": True,
            }
        ]
    )
    cfg = load_config()
    result, _ = process_fax_pdf(pdf_bytes, cfg)

    assert result.verdict == "EXPEDITED"


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_ny_state_or_federal_court_document_marked_expedited() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "STATE OF NEW YORK DEPARTMENT OF HEALTH",
                "lines": [
                    "Member Name: Thomas Reed",
                    "Official correspondence regarding external appeal notice.",
                    "This medication is badly needed STATIM per physician.",
                    "Please respond promptly.",
                ],
            }
        ]
    )
    cfg = load_config()
    result, _ = process_fax_pdf(pdf_bytes, cfg)

    assert result.verdict == "EXPEDITED"
    assert any("NY/FED COURT" in f.label for f in result.findings)
    assert any("statim" in f.label.lower() or "badly needed" in f.label.lower() for f in result.findings)


@pytest.mark.skipif(not _TESS_AVAILABLE, reason="Local Tesseract OCR binary not installed")
def test_service_matrix_auto_detects_plan_from_scanned_fax() -> None:
    pdf_bytes = _make_scanned_fax_pdf(
        [
            {
                "title": "APPEAL RECONSIDERATION",
                "lines": [
                    "Member Name: Priya Patel",
                    "Plan: Medicaid/HARP",
                    "Requesting review of denial for Applied Behavioral Analysis services.",
                    "Clinical notes and authorization history attached.",
                ],
            }
        ]
    )
    cfg = load_config()
    result, _ = process_fax_pdf(pdf_bytes, cfg)

    assert result.detected_plan == "Medicaid/HARP"
    assert result.verdict == "EXPEDITED"
    assert any(f.detector == "service_matrix" and f.category == "EXPEDITED" for f in result.findings)
