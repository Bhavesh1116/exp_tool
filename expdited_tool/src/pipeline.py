"""End-to-end in-memory FAX PDF triage orchestrator (Zero-AI, Zero-Storage)."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import gc
import os
import time

import numpy as np

from src.config_loader import TriageConfig, load_config
from src.decision_engine import decide_verdict
from src.detectors.add_info_detector import detect_add_info_document
from src.detectors.checkbox_detector import detect_checkboxes_on_page
from src.detectors.handwriting_detector import detect_handwriting_on_page
from src.detectors.keyword_detector import detect_keywords_on_page
from src.detectors.service_plan_detector import detect_service_matrix_findings
from src.models import DocumentResult, OCRLine, PageData, PageFinding
from src.ocr_engine import configure_tesseract, extract_ocr_lines
from src.pdf_annotator import annotate_pdf
from src.pdf_processor import iter_pdf_pages


_EMPTY_IMG = np.empty((0, 0), dtype=np.uint8)


def _process_single_page(
    raw_page: dict,
    active_cfg: TriageConfig,
    tess_cmd: str,
    parallel_mode: bool,
) -> tuple[int, PageData, list[OCRLine], list[PageFinding]]:
    """Run OCR and page-level detectors for a single preprocessed page, then free raster arrays."""
    page_num = raw_page["page_num"]
    cleaned_gray = raw_page["cleaned_gray"]
    binary = raw_page["binary"]

    lines, words = extract_ocr_lines(
        cleaned_gray,
        configured_tesseract_cmd=active_cfg.tesseract_cmd,
        resolved_cmd=tess_cmd,
        single_thread=parallel_mode,
    )

    page_findings: list[PageFinding] = []
    cb_findings, unchecked_lines, detected_boxes = detect_checkboxes_on_page(
        page_num, binary, lines, active_cfg
    )
    page_findings.extend(cb_findings)

    kw_findings = detect_keywords_on_page(
        page_num, lines, active_cfg, unchecked_option_lines=unchecked_lines
    )
    page_findings.extend(kw_findings)

    hw_findings = detect_handwriting_on_page(
        page_num, binary, words, active_cfg, ignore_boxes=detected_boxes
    )
    page_findings.extend(hw_findings)

    # Drop large raster buffers immediately to keep 30+ page memory footprint minimal
    pdata = PageData(
        page_num=page_num,
        raw_gray=_EMPTY_IMG,
        cleaned_gray=_EMPTY_IMG,
        binary=_EMPTY_IMG,
        img_width=raw_page["img_width"],
        img_height=raw_page["img_height"],
        pdf_width=raw_page["pdf_width"],
        pdf_height=raw_page["pdf_height"],
        deskew_angle=raw_page["deskew_angle"],
        lines=lines,
        words=words,
    )
    raw_page.clear()
    return page_num, pdata, lines, page_findings


def process_fax_pdf(
    pdf_bytes: bytes,
    cfg: TriageConfig | None = None,
    selected_plan: str | None = None,
) -> tuple[DocumentResult, bytes]:
    """Process a scanned FAX PDF purely in memory and return (DocumentResult, tagged_pdf_bytes)."""
    t0 = time.perf_counter()
    active_cfg = cfg or load_config()
    tess_cmd = configure_tesseract(active_cfg.tesseract_cmd)

    pages_data: list[PageData] = []
    all_findings: list[PageFinding] = []
    all_pages_lines: list[tuple[int, list[OCRLine]]] = []
    total_pages = 0

    max_workers = min(max(1, os.cpu_count() or 4), 6)
    futures: list[Future[tuple[int, PageData, list[OCRLine], list[PageFinding]]]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for raw_page in iter_pdf_pages(pdf_bytes, dpi=active_cfg.dpi):
            total_pages = raw_page["total_pages"]
            parallel_mode = total_pages > 1 and max_workers > 1
            futures.append(
                pool.submit(_process_single_page, raw_page, active_cfg, tess_cmd, parallel_mode)
            )

        for fut in futures:
            page_num, pdata, lines, page_findings = fut.result()
            pages_data.append(pdata)
            all_pages_lines.append((page_num, lines))
            all_findings.extend(page_findings)

    # 4. Job-Aid Service Type x Member Plan Matrix check
    svc_findings, resolved_plan = detect_service_matrix_findings(
        all_pages_lines, selected_plan=selected_plan
    )
    all_findings.extend(svc_findings)

    # 5. Document-level Add-Info / Low-Appeal-Content detection
    add_info_findings = detect_add_info_document(all_pages_lines, active_cfg)
    all_findings.extend(add_info_findings)

    # 6. Final Verdict
    verdict = decide_verdict(all_findings, active_cfg)

    # 7. Annotate original PDF pages with exact line/region tags
    tagged_pdf_bytes = annotate_pdf(pdf_bytes, pages_data, all_findings, verdict)

    # Explicit zero-storage memory cleanup of raw raster arrays
    pages_data.clear()
    gc.collect()

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    result = DocumentResult(
        verdict=verdict,
        total_pages=total_pages,
        findings=all_findings,
        detected_plan=resolved_plan,
        processing_ms=elapsed_ms,
    )
    return result, tagged_pdf_bytes
