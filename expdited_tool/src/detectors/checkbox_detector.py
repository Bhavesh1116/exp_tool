"""OpenCV Checkbox Detector & Spatial OCR Label Pairing (Zero-AI)."""

from __future__ import annotations

import cv2
import numpy as np

from src.config_loader import TriageConfig
from src.models import OCRLine, OCRWord, PageFinding
from src.phi_masker import mask_phi


def _detect_checkbox_candidates(
    binary_ink: np.ndarray,
    cfg: TriageConfig,
) -> list[tuple[int, int, int, int]]:
    """Find square/near-square hollow or filled checkbox shapes via contours."""
    cb_cfg = cfg.checkbox
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(binary_ink, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not (cb_cfg.min_box_px <= w <= cb_cfg.max_box_px and cb_cfg.min_box_px <= h <= cb_cfg.max_box_px):
            continue

        aspect = w / float(h)
        if abs(1.0 - aspect) > cb_cfg.max_aspect_deviation:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.06 * peri, True)
        if not (4 <= len(approx) <= 8):
            continue

        roi = binary_ink[y : y + h, x : x + w]
        border_top = np.mean(roi[:3, :] > 0)
        border_bot = np.mean(roi[-3:, :] > 0)
        border_left = np.mean(roi[:, :3] > 0)
        border_right = np.mean(roi[:, -3:] > 0)
        if min(border_top, border_bot, border_left, border_right) < 0.35:
            continue

        boxes.append((x, y, x + w, y + h))

    # Deduplicate overlapping outer/inner border contours of the same box
    deduped: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        bx0, by0, bx1, by1 = box
        overlaps = False
        for dx0, dy0, dx1, dy1 in deduped:
            ix0 = max(bx0, dx0)
            iy0 = max(by0, dy0)
            ix1 = min(bx1, dx1)
            iy1 = min(by1, dy1)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                area = (bx1 - bx0) * (by1 - by0)
                if inter > 0.4 * area:
                    overlaps = True
                    break
        if not overlaps:
            deduped.append(box)

    return deduped


def _classify_checkbox_state(
    binary_ink: np.ndarray,
    box: tuple[int, int, int, int],
    cfg: TriageConfig,
) -> tuple[str, float]:
    """Return ('CHECKED'|'UNCHECKED'|'UNCLEAR', fill_ratio) from box interior."""
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    margin_x = max(3, int(w * 0.22))
    margin_y = max(3, int(h * 0.22))

    ix0 = x0 + margin_x
    iy0 = y0 + margin_y
    ix1 = x1 - margin_x
    iy1 = y1 - margin_y

    if ix1 <= ix0 or iy1 <= iy0:
        return "UNCLEAR", 0.0

    interior = binary_ink[iy0:iy1, ix0:ix1]
    fill_ratio = float(np.mean(interior > 0))

    top_ext_y0 = max(0, y0 - max(4, h // 4))
    top_strip = binary_ink[top_ext_y0:y0, x0 : min(binary_ink.shape[1], x1 + w // 3)]
    top_ink = float(np.mean(top_strip > 0)) if top_strip.size > 0 else 0.0

    cb_cfg = cfg.checkbox
    if fill_ratio >= cb_cfg.checked_fill_ratio_min or (fill_ratio >= 0.14 and top_ink >= 0.12):
        return "CHECKED", round(fill_ratio, 3)
    if fill_ratio <= cb_cfg.unchecked_fill_ratio_max:
        return "UNCHECKED", round(fill_ratio, 3)
    return "UNCLEAR", round(fill_ratio, 3)


def _overlaps_any_box(word: OCRWord, boxes: list[tuple[int, int, int, int]]) -> bool:
    """True when an OCR token is actually a misread checkbox glyph (e.g. '[_]' or 'X')."""
    wx0, wy0, wx1, wy1 = word.bbox
    w_area = max(1, (wx1 - wx0) * (wy1 - wy0))
    for bx0, by0, bx1, by1 in boxes:
        ix0, iy0 = max(wx0, bx0 - 4), max(wy0, by0 - 4)
        ix1, iy1 = min(wx1, bx1 + 4), min(wy1, by1 + 4)
        if ix1 > ix0 and iy1 > iy0:
            if ((ix1 - ix0) * (iy1 - iy0)) / float(w_area) > 0.45:
                return True
    return False


def _find_paired_label(
    box: tuple[int, int, int, int],
    all_boxes: list[tuple[int, int, int, int]],
    lines: list[OCRLine],
    cfg: TriageConfig,
) -> tuple[int, tuple[int, int, int, int], str, str] | None:
    """Pair a checkbox with the contiguous label phrase immediately to its right (or left).

    Uses word-level geometry so multi-column rows like `[ ] Standard   [X] Expedited`
    pair each checkbox cleanly with only its own label.
    """
    bx0, by0, bx1, by1 = box
    box_cy = (by0 + by1) / 2.0

    # Find nearest sibling checkbox to the right on the same row so we don't bleed into the next option
    next_right_box_x0 = float("inf")
    prev_left_box_x1 = -1.0
    for ob in all_boxes:
        if ob == box:
            continue
        oby_cy = (ob[1] + ob[3]) / 2.0
        if abs(oby_cy - box_cy) <= cfg.checkbox.max_vertical_distance_px:
            if ob[0] > bx1 and ob[0] < next_right_box_x0:
                next_right_box_x0 = float(ob[0])
            if ob[2] < bx0 and ob[2] > prev_left_box_x1:
                prev_left_box_x1 = float(ob[2])

    best_right: tuple[float, int, list[OCRWord], str] | None = None
    best_left: tuple[float, int, list[OCRWord], str] | None = None

    for line_idx, line in enumerate(lines):
        row_words = [
            w
            for w in line.words
            if abs(((w.bbox[1] + w.bbox[3]) / 2.0) - box_cy) <= cfg.checkbox.max_vertical_distance_px
            and not _overlaps_any_box(w, all_boxes)
        ]
        if not row_words:
            continue

        # Words to the right of this checkbox, before the next checkbox on the row
        right_words = sorted(
            [
                w
                for w in row_words
                if w.bbox[0] >= bx1 - 8
                and w.bbox[2] <= next_right_box_x0 + 8
                and (w.bbox[0] - bx1) <= cfg.checkbox.max_horizontal_distance_px
            ],
            key=lambda w: w.bbox[0],
        )
        if right_words:
            # Keep contiguous words belonging to this checkbox label (break on large column gap > 130px)
            phrase_words = [right_words[0]]
            for nxt in right_words[1:]:
                if nxt.bbox[0] - phrase_words[-1].bbox[2] > 130:
                    break
                phrase_words.append(nxt)
            dist = max(0, phrase_words[0].bbox[0] - bx1)
            if best_right is None or dist < best_right[0]:
                best_right = (dist, line_idx, phrase_words, line.masked_text)

        # Fallback: words immediately to the left (e.g. `Expedited [X]`)
        left_words = sorted(
            [
                w
                for w in row_words
                if w.bbox[2] <= bx0 + 8
                and w.bbox[0] >= prev_left_box_x1 - 8
                and (bx0 - w.bbox[2]) <= 240
            ],
            key=lambda w: w.bbox[0],
        )
        if left_words:
            phrase_words = [left_words[-1]]
            for prev_w in reversed(left_words[:-1]):
                if phrase_words[0].bbox[0] - prev_w.bbox[2] > 130:
                    break
                phrase_words.insert(0, prev_w)
            dist = max(0, bx0 - phrase_words[-1].bbox[2])
            if best_left is None or dist < best_left[0]:
                best_left = (dist, line_idx, phrase_words, line.masked_text)

    chosen = best_right or best_left
    if chosen is None:
        return None

    _, line_idx, pwords, full_line_masked = chosen
    local_text = mask_phi(" ".join(w.text for w in pwords)).lower()
    union_bbox = (
        min(box[0], min(w.bbox[0] for w in pwords)),
        min(box[1], min(w.bbox[1] for w in pwords)),
        max(box[2], max(w.bbox[2] for w in pwords)),
        max(box[3], max(w.bbox[3] for w in pwords)),
    )
    return line_idx, union_bbox, local_text, full_line_masked


def detect_checkboxes_on_page(
    page_num: int,
    binary_ink: np.ndarray,
    lines: list[OCRLine],
    cfg: TriageConfig,
) -> tuple[list[PageFinding], set[int], list[tuple[int, int, int, int]]]:
    """Detect checkboxes paired with expedited/urgent labels.

    Returns:
        findings: PageFindings for CHECKED or UNCLEAR expedited checkboxes
        unchecked_option_lines: line indices where expedited label sits next to a clear UNCHECKED box
        boxes: all detected checkbox bounding boxes on the page
    """
    findings: list[PageFinding] = []
    unchecked_option_lines: set[int] = set()
    checked_expedited_lines: set[int] = set()

    boxes = _detect_checkbox_candidates(binary_ink, cfg)
    for box in boxes:
        paired = _find_paired_label(box, boxes, lines, cfg)
        if not paired:
            continue
        line_idx, union_bbox, local_text, full_line_masked = paired

        is_exp_label = any(lbl in local_text for lbl in cfg.checkbox_expedited_labels)
        if not is_exp_label:
            continue

        state, fill_ratio = _classify_checkbox_state(binary_ink, box, cfg)

        if state == "CHECKED":
            checked_expedited_lines.add(line_idx)
            findings.append(
                PageFinding(
                    page_num=page_num,
                    category="EXPEDITED",
                    detector="checkbox",
                    label=f"EXPEDITED CHECKBOX TICKED (fill={int(fill_ratio * 100)}%)",
                    masked_snippet=f"[X] {local_text}",
                    bbox=union_bbox,
                    confidence=0.95,
                )
            )
        elif state == "UNCLEAR":
            findings.append(
                PageFinding(
                    page_num=page_num,
                    category="NEEDS_REVIEW",
                    detector="checkbox",
                    label=f"NEEDS REVIEW: Unclear Checkbox (fill={int(fill_ratio * 100)}%)",
                    masked_snippet=f"[?] {local_text}",
                    bbox=union_bbox,
                    confidence=0.65,
                )
            )
        else:
            if any(std in full_line_masked.lower() for std in cfg.checkbox_standard_labels) or len(local_text.split()) <= 6:
                unchecked_option_lines.add(line_idx)

    unchecked_option_lines -= checked_expedited_lines
    return findings, unchecked_option_lines, boxes
