"""Exact Page & Line PDF Annotator using pypdf + ReportLab (Permissive BSD, Zero-AI, In-Memory)."""

from __future__ import annotations

import io
import math

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.annotations import Rectangle as PdfRectAnnotation
from pypdf.generic import DictionaryObject, FloatObject, NameObject, TextStringObject
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

from src.models import FinalVerdict, PageData, PageFinding


_CATEGORY_COLORS: dict[str, tuple[float, float, float]] = {
    "EXPEDITED": (0.85, 0.10, 0.10),      # Red
    "LIFE_RISK": (0.52, 0.08, 0.65),      # Purple
    "NEEDS_REVIEW": (0.90, 0.45, 0.00),   # Orange
}

_VERDICT_COLORS: dict[str, tuple[float, float, float]] = {
    "EXPEDITED": (0.85, 0.10, 0.10),
    "NEEDS REVIEW": (0.90, 0.45, 0.00),
    "STANDARD": (0.12, 0.55, 0.24),
}


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "".join(f"{max(0, min(255, int(round(c * 255)))):02x}" for c in rgb)


def _unrotate_bbox(
    bbox: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    deskew_angle: float,
) -> tuple[float, float, float, float]:
    """Map a deskewed-image bbox back to the original unrotated image coordinates."""
    if abs(deskew_angle) < 0.3:
        return float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

    cx, cy = img_w / 2.0, img_h / 2.0
    # Forward deskew used +deskew_angle in cv2 (counter-clockwise in image coords);
    # inverse rotation uses -deskew_angle.
    rad = math.radians(deskew_angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    x0, y0, x1, y1 = bbox
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    mapped_x: list[float] = []
    mapped_y: list[float] = []
    for px, py in corners:
        dx = px - cx
        dy = py - cy
        nx = cx + dx * cos_a - dy * sin_a
        ny = cy + dx * sin_a + dy * cos_a
        mapped_x.append(max(0.0, min(float(img_w), nx)))
        mapped_y.append(max(0.0, min(float(img_h), ny)))

    return min(mapped_x), min(mapped_y), max(mapped_x), max(mapped_y)


def _pixel_bbox_to_top_down_pdf(
    bbox: tuple[int, int, int, int],
    page_data: PageData,
    page_w: float,
    page_h: float,
) -> tuple[float, float, float, float]:
    """Convert preprocessed pixel coordinates to top-down PDF point coordinates (x0, y0_top, x1, y1_bottom)."""
    ux0, uy0, ux1, uy1 = _unrotate_bbox(
        bbox,
        page_data.img_width,
        page_data.img_height,
        page_data.deskew_angle,
    )
    sx = page_w / float(max(1, page_data.img_width))
    sy = page_h / float(max(1, page_data.img_height))

    pad = 3.0
    rx0 = max(2.0, ux0 * sx - pad)
    ry0 = max(2.0, uy0 * sy - pad)
    rx1 = min(page_w - 2.0, ux1 * sx + pad)
    ry1 = min(page_h - 2.0, uy1 * sy + pad)
    return rx0, ry0, max(rx0 + 10.0, rx1), max(ry0 + 10.0, ry1)


def _build_page_overlay_pdf(
    page_w: float,
    page_h: float,
    is_first_page: bool,
    verdict: FinalVerdict,
    flagged_pages: list[int],
    page_findings: list[PageFinding],
    pdata: PageData | None,
) -> tuple[bytes | None, list[tuple[tuple[float, float, float, float], PageFinding, tuple[float, float, float]]]]:
    """Render vector color highlights into an in-memory overlay PDF (no final verdict stamp)."""
    annot_specs: list[tuple[tuple[float, float, float, float], PageFinding, tuple[float, float, float]]] = []
    draw_findings = pdata is not None and any(f.bbox is not None for f in page_findings)

    if not draw_findings:
        return None, annot_specs

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(page_w, page_h))

    # Draw exact color-only highlight boxes on flagged pages (no inline text labels)
    if pdata is not None:
        for finding in page_findings:
            if finding.bbox is None:
                continue
            color = _CATEGORY_COLORS.get(finding.category, (0.85, 0.1, 0.1))
            rx0, ry0_top, rx1, ry1_bottom = _pixel_bbox_to_top_down_pdf(
                finding.bbox, pdata, page_w, page_h
            )
            # Convert top-down coordinates to PDF bottom-up coordinates
            pdf_y0 = page_h - ry1_bottom
            pdf_y1 = page_h - ry0_top
            rect_w = rx1 - rx0
            rect_h = pdf_y1 - pdf_y0

            c.saveState()
            c.setStrokeColorRGB(color[0], color[1], color[2], alpha=1.0)
            c.setFillColorRGB(color[0], color[1], color[2], alpha=0.22)
            c.setLineWidth(1.6)
            c.rect(rx0, pdf_y0, rect_w, rect_h, stroke=1, fill=1)
            c.restoreState()

            annot_specs.append(((rx0, pdf_y0, rx1, pdf_y1), finding, color))

    c.showPage()
    c.save()
    return buf.getvalue(), annot_specs


def annotate_pdf(
    pdf_bytes: bytes,
    pages_data: list[PageData],
    findings: list[PageFinding],
    verdict: FinalVerdict,
) -> bytes:
    """Draw exact line/region tags directly onto the original PDF pages and return bytes."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    if reader.is_encrypted:
        raise ValueError("Encrypted or password-protected PDFs are not supported.")

    writer = PdfWriter()
    page_lookup = {p.page_num: p for p in pages_data}

    findings_by_page: dict[int, list[PageFinding]] = {}
    for f in findings:
        findings_by_page.setdefault(f.page_num, []).append(f)
    flagged_pages = sorted(findings_by_page.keys())

    for page_idx, src_page in enumerate(reader.pages):
        page = writer.add_page(src_page)
        if (page.rotation or 0) != 0:
            page.transfer_rotation_to_content()

        crop = page.cropbox
        x_off = float(crop.left)
        y_off = float(crop.bottom)
        page_w = float(crop.width)
        page_h = float(crop.height)

        page_num = page_idx + 1
        page_findings = findings_by_page.get(page_num, [])
        pdata = page_lookup.get(page_num)

        overlay_bytes, annot_specs = _build_page_overlay_pdf(
            page_w=page_w,
            page_h=page_h,
            is_first_page=(page_idx == 0),
            verdict=verdict,
            flagged_pages=flagged_pages,
            page_findings=page_findings,
            pdata=pdata,
        )

        if overlay_bytes is not None:
            overlay_reader = PdfReader(io.BytesIO(overlay_bytes))
            overlay_page = overlay_reader.pages[0]
            if x_off != 0.0 or y_off != 0.0:
                page.merge_transformed_page(
                    overlay_page,
                    Transformation().translate(tx=x_off, ty=y_off),
                )
            else:
                page.merge_page(overlay_page)

        # Add native PDF Square annotations (color-only, no text comments)
        for (ax0, ay0, ax1, ay1), _finding, color in annot_specs:
            annot = PdfRectAnnotation(
                rect=(x_off + ax0, y_off + ay0, x_off + ax1, y_off + ay1),
                border_color=_rgb_to_hex(color),
            )
            annot[NameObject("/BS")] = DictionaryObject(
                {NameObject("/W"): FloatObject(1.2)}
            )
            writer.add_annotation(page_number=page_idx, annotation=annot)

    # Write clean neutral metadata (strips any original scanner/patient document-info metadata)
    writer.add_metadata(
        {
            "/Producer": "Expedited Appeal Triage (Offline Zero-Storage)",
            "/Creator": "Expedited Appeal Triage",
        }
    )

    out_buf = io.BytesIO()
    writer.write(out_buf)
    return out_buf.getvalue()
