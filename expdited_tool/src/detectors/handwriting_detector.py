"""Classical Computer Vision Handwriting Detector (Zero-AI).

Identifies likely handwritten notes/annotations on scanned fax pages using:
1. Residual ink clusters that sit outside printed OCR bounding boxes and outside
   horizontal/vertical table/form lines.
2. Spatial clusters of very low-confidence OCR tokens (typical when Tesseract
   attempts to read cursive or messy doctor handwriting).
"""

from __future__ import annotations

import cv2
import numpy as np

from src.config_loader import TriageConfig
from src.models import OCRWord, PageFinding


def _remove_form_lines(binary_ink: np.ndarray) -> np.ndarray:
    """Suppress long horizontal and vertical table borders/underlines."""
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (60, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 60))
    horiz = cv2.morphologyEx(binary_ink, cv2.MORPH_OPEN, h_kernel)
    vert = cv2.morphologyEx(binary_ink, cv2.MORPH_OPEN, v_kernel)
    lines_mask = cv2.bitwise_or(horiz, vert)
    lines_mask = cv2.dilate(lines_mask, np.ones((5, 5), np.uint8), iterations=1)
    return cv2.subtract(binary_ink, lines_mask)


def _merge_boxes(boxes: list[tuple[int, int, int, int]], pad: int = 25) -> list[tuple[int, int, int, int]]:
    """Merge nearby bounding boxes into clean regional highlights."""
    if not boxes:
        return []
    rects = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        merged: list[list[int]] = []
        while rects:
            cur = rects.pop(0)
            i = 0
            while i < len(rects):
                other = rects[i]
                if not (
                    cur[2] + pad < other[0]
                    or other[2] + pad < cur[0]
                    or cur[3] + pad < other[1]
                    or other[3] + pad < cur[1]
                ):
                    cur = [
                        min(cur[0], other[0]),
                        min(cur[1], other[1]),
                        max(cur[2], other[2]),
                        max(cur[3], other[3]),
                    ]
                    rects.pop(i)
                    changed = True
                else:
                    i += 1
            merged.append(cur)
        rects = merged
    return [(r[0], r[1], r[2], r[3]) for r in rects]


def detect_handwriting_on_page(
    page_num: int,
    binary_ink: np.ndarray,
    words: list[OCRWord],
    cfg: TriageConfig,
    ignore_boxes: list[tuple[int, int, int, int]] | None = None,
) -> list[PageFinding]:
    """Detect probable handwritten regions without AI/ML models."""
    hw_cfg = cfg.handwriting
    img_h, img_w = binary_ink.shape[:2]

    # Signal 1: Clusters of low-confidence OCR words (garbled handwriting read)
    low_conf_boxes: list[tuple[int, int, int, int]] = []
    for w in words:
        if 0 <= w.conf < hw_cfg.low_conf_threshold and len(w.text) >= 2:
            # Ignore pure punctuation
            if any(ch.isalnum() for ch in w.text):
                low_conf_boxes.append(w.bbox)

    # Signal 2: Residual ink outside confident printed OCR boxes, checkboxes, & table lines
    residual = _remove_form_lines(binary_ink)

    # Mask out detected checkboxes so ticked/unticked boxes don't trigger handwriting
    for bx0, by0, bx1, by1 in ignore_boxes or []:
        cv2.rectangle(
            residual,
            (max(0, bx0 - 8), max(0, by0 - 8)),
            (min(img_w, bx1 + 8), min(img_h, by1 + 8)),
            0,
            thickness=-1,
        )

    # Mask out confident printed words (plus small margin)
    for w in words:
        if w.conf >= hw_cfg.low_conf_threshold:
            x0, y0, x1, y1 = w.bbox
            cv2.rectangle(
                residual,
                (max(0, x0 - 6), max(0, y0 - 6)),
                (min(img_w, x1 + 6), min(img_h, y1 + 6)),
                0,
                thickness=-1,
            )

    # Ignore top/bottom fax header/footer strips (top 3% and bottom 3%)
    margin_y = int(img_h * 0.03)
    residual[:margin_y, :] = 0
    residual[img_h - margin_y :, :] = 0

    # Group nearby residual strokes
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 8))
    grouped = cv2.dilate(residual, dilate_kernel, iterations=1)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    candidate_regions: list[tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        x, y, w, h, area = (int(v) for v in stats[lbl])
        if area < hw_cfg.residual_ink_min_area * 3 or area > hw_cfg.residual_ink_max_area * 4:
            continue
        # Reject huge solid graphics/stamps or tiny specs
        if w < 35 or h < 18 or (w > img_w * 0.85 and h > img_h * 0.3):
            continue

        # Measure actual raw ink density inside box to reject empty border artifacts
        raw_patch = residual[y : y + h, x : x + w]
        ink_pixels = int(np.sum(raw_patch > 0))
        ink_ratio = ink_pixels / float(w * h)
        if 0.04 <= ink_ratio <= 0.65 and ink_pixels >= hw_cfg.residual_ink_min_area:
            candidate_regions.append((x, y, x + w, y + h))

    # Merge low-conf clusters that have >= min_low_conf_cluster_words near each other
    merged_low_conf = _merge_boxes(low_conf_boxes, pad=45)
    for box in merged_low_conf:
        contained = sum(
            1
            for lb in low_conf_boxes
            if lb[0] >= box[0] and lb[1] >= box[1] and lb[2] <= box[2] and lb[3] <= box[3]
        )
        if contained >= hw_cfg.min_low_conf_cluster_words:
            candidate_regions.append(box)

    final_regions = _merge_boxes(candidate_regions, pad=35)
    findings: list[PageFinding] = []
    for region in final_regions:
        rw = region[2] - region[0]
        rh = region[3] - region[1]
        if rw < 55 or rh < 24:
            continue
        findings.append(
            PageFinding(
                page_num=page_num,
                category="NEEDS_REVIEW",
                detector="handwriting",
                label="NEEDS REVIEW: Possible Handwriting",
                masked_snippet=f"Handwritten/low-clarity ink region detected on page {page_num}",
                bbox=region,
                confidence=0.72,
            )
        )

    return findings
