"""Exact Page & Line PDF Annotator using PyMuPDF (Zero-AI, In-Memory)."""

from __future__ import annotations

import math
import pymupdf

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


def _pixel_bbox_to_pdf_rect(
    bbox: tuple[int, int, int, int],
    page_data: PageData,
) -> pymupdf.Rect:
    """Convert preprocessed pixel coordinates to PDF page point coordinates."""
    ux0, uy0, ux1, uy1 = _unrotate_bbox(
        bbox,
        page_data.img_width,
        page_data.img_height,
        page_data.deskew_angle,
    )
    sx = page_data.pdf_width / float(max(1, page_data.img_width))
    sy = page_data.pdf_height / float(max(1, page_data.img_height))

    pad = 3.0
    rx0 = max(2.0, ux0 * sx - pad)
    ry0 = max(2.0, uy0 * sy - pad)
    rx1 = min(page_data.pdf_width - 2.0, ux1 * sx + pad)
    ry1 = min(page_data.pdf_height - 2.0, uy1 * sy + pad)
    return pymupdf.Rect(rx0, ry0, max(rx0 + 10.0, rx1), max(ry0 + 10.0, ry1))


def annotate_pdf(
    pdf_bytes: bytes,
    pages_data: list[PageData],
    findings: list[PageFinding],
    verdict: FinalVerdict,
) -> bytes:
    """Draw exact line/region tags directly onto the original PDF pages and return bytes."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page_lookup = {p.page_num: p for p in pages_data}

    try:
        findings_by_page: dict[int, list[PageFinding]] = {}
        for f in findings:
            findings_by_page.setdefault(f.page_num, []).append(f)

        # Draw subtle final-verdict stamp at top-right of Page 1 (no extra pages added)
        if len(doc) > 0:
            p1 = doc[0]
            v_color = _VERDICT_COLORS.get(verdict, (0.2, 0.2, 0.2))
            flagged = sorted(findings_by_page.keys())
            pages_txt = f" | Pages: {','.join(map(str, flagged))}" if flagged else ""
            stamp_text = f"TRIAGE: {verdict}{pages_txt}"
            badge_w = min(p1.rect.width - 20.0, max(175.0, len(stamp_text) * 5.3 + 16.0))
            badge_rect = pymupdf.Rect(
                max(10.0, p1.rect.width - badge_w - 10.0),
                8.0,
                p1.rect.width - 10.0,
                26.0,
            )
            shape = p1.new_shape()
            shape.draw_rect(badge_rect)
            shape.finish(color=v_color, fill=v_color, fill_opacity=0.92, width=1.0)
            shape.commit(overlay=True)
            p1.insert_textbox(
                pymupdf.Rect(badge_rect.x0 + 4, badge_rect.y0 + 3, badge_rect.x1 - 4, badge_rect.y1),
                stamp_text,
                fontsize=8.5,
                fontname="helv",
                color=(1, 1, 1),
                align=pymupdf.TEXT_ALIGN_CENTER,
                overlay=True,
            )

        # Draw exact line/region boxes and tags on every flagged page
        for page_num, page_findings in findings_by_page.items():
            if not (1 <= page_num <= len(doc)):
                continue
            page = doc[page_num - 1]
            pdata = page_lookup.get(page_num)
            if pdata is None:
                continue

            for idx, finding in enumerate(page_findings):
                if finding.bbox is None:
                    continue
                color = _CATEGORY_COLORS.get(finding.category, (0.85, 0.1, 0.1))
                rect = _pixel_bbox_to_pdf_rect(finding.bbox, pdata)

                # Highlight box around the exact line / checkbox / handwritten region
                shape = page.new_shape()
                shape.draw_rect(rect)
                shape.finish(
                    color=color,
                    fill=color,
                    fill_opacity=0.14,
                    width=1.6,
                )

                # Tag pill placed directly above (or below if near top edge) the line
                tag_text = finding.label[:58]
                tag_h = 13.0
                tag_w = min(page.rect.width - rect.x0 - 6.0, max(110.0, len(tag_text) * 4.5 + 12.0))
                if rect.y0 > tag_h + 6.0:
                    ty0 = rect.y0 - tag_h - 1.0
                    ty1 = rect.y0 - 1.0
                else:
                    ty0 = min(page.rect.height - tag_h - 2.0, rect.y1 + 1.0)
                    ty1 = ty0 + tag_h

                tag_rect = pymupdf.Rect(rect.x0, ty0, min(page.rect.width - 4.0, rect.x0 + tag_w), ty1)
                shape.draw_rect(tag_rect)
                shape.finish(color=color, fill=color, fill_opacity=0.92, width=0.5)
                shape.commit(overlay=True)

                page.insert_textbox(
                    pymupdf.Rect(tag_rect.x0 + 3, tag_rect.y0 + 1.5, tag_rect.x1 - 2, tag_rect.y1),
                    tag_text,
                    fontsize=7.2,
                    fontname="helv",
                    color=(1, 1, 1),
                    align=pymupdf.TEXT_ALIGN_LEFT,
                    overlay=True,
                )

                # Also add a native PDF sticky annotation for review auditability
                annot = page.add_rect_annot(rect)
                annot.set_colors(stroke=color)
                annot.set_border(width=1.2)
                annot.set_info(
                    title=finding.category,
                    content=f"{finding.label}\nSnippet: {finding.masked_snippet}",
                )
                annot.update()

        return doc.tobytes(garbage=3, deflate=True)
    finally:
        doc.close()
