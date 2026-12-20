"""PDF rasterization and classical OpenCV FAX image preprocessing (Permissive OSS stack)."""

from __future__ import annotations

from typing import Iterator
import cv2
import numpy as np
import pypdfium2 as pdfium


MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB safety limit
MAX_PDF_PAGES = 200  # Prevent OOM / DoS from malformed huge PDFs


def _estimate_skew_angle(binary_ink: np.ndarray) -> float:
    """Estimate small skew angle (degrees) of scanned fax text lines via minAreaRect."""
    # Dilate horizontally to merge words into text lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    merged = cv2.dilate(binary_ink, kernel, iterations=1)
    coords = np.column_stack(np.where(merged > 0))
    if len(coords) < 200:
        return 0.0

    # Sample up to 25k points for speed on high-DPI pages
    if len(coords) > 25000:
        step = len(coords) // 25000
        coords = coords[::step]

    # Note: np.where returns (row=y, col=x); convert to (x, y) for minAreaRect
    pts = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    angle = rect[-1]
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    # Only correct realistic fax skew between 0.3 and 12 degrees
    if abs(angle) < 0.3 or abs(angle) > 12.0:
        return 0.0
    return float(angle)


def _rotate_image(image: np.ndarray, angle_deg: float, border_value: int = 255) -> np.ndarray:
    if abs(angle_deg) < 0.3:
        return image
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def preprocess_fax_page(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Clean fax speckles, normalize contrast, deskew, and produce binary ink mask.

    Returns:
        cleaned_gray: uint8 grayscale (dark text on white background)
        binary_ink: uint8 binary (white ink=255 on black=0 background)
        deskew_angle: applied rotation angle in degrees
    """
    # Light median blur removes single-pixel fax salt-and-pepper noise without hurting thin text
    denoised = cv2.medianBlur(gray, 3)

    # Contrast Limited Adaptive Histogram Equalization helps faded fax scans
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Initial adaptive binarization for skew estimation
    bin_init = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )

    angle = _estimate_skew_angle(bin_init)
    if abs(angle) >= 0.3:
        cleaned_gray = _rotate_image(enhanced, angle, border_value=255)
        binary_ink = cv2.adaptiveThreshold(
            cleaned_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            12,
        )
    else:
        cleaned_gray = enhanced
        binary_ink = bin_init

    # Remove tiny isolated 1-2px noise dots from binary mask using O(N) LUT indexing
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_ink, connectivity=8)
    if num_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        lut = (areas > 3).astype(np.uint8) * 255
        lut[0] = 0
        binary_ink = lut[labels]

    return cleaned_gray, binary_ink, angle


def validate_pdf_bytes(pdf_bytes: bytes, max_bytes: int = MAX_PDF_BYTES) -> None:
    """Validate basic PDF structure and size bounds before processing."""
    if not pdf_bytes:
        raise ValueError("Uploaded PDF is empty.")
    if len(pdf_bytes) > max_bytes:
        raise ValueError(
            f"PDF exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
        )
    header_slice = pdf_bytes[:1024]
    if b"%PDF-" not in header_slice:
        raise ValueError("Invalid file format: missing PDF header signature.")


def iter_pdf_pages(
    pdf_bytes: bytes,
    dpi: int = 300,
    max_pages: int = MAX_PDF_PAGES,
) -> Iterator[dict]:
    """Stream-render PDF pages from in-memory bytes via PDFium (zero disk persistence)."""
    validate_pdf_bytes(pdf_bytes)
    try:
        doc = pdfium.PdfDocument(pdf_bytes)
    except Exception as exc:
        raise ValueError("Unable to open PDF (file may be corrupted or encrypted).") from exc

    scale = dpi / 72.0

    try:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError("PDF contains zero pages.")
        if total_pages > max_pages:
            raise ValueError(
                f"PDF has {total_pages} pages, exceeding the safety limit of {max_pages} pages."
            )

        for idx in range(total_pages):
            page = doc[idx]
            bmp = None
            try:
                pdf_width, pdf_height = page.get_size()
                bmp = page.render(scale=scale, grayscale=True)
                arr = bmp.to_numpy()
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                raw_gray = np.ascontiguousarray(arr, dtype=np.uint8).copy()
            finally:
                if bmp is not None:
                    bmp.close()
                page.close()

            cleaned_gray, binary_ink, angle = preprocess_fax_page(raw_gray)
            yield {
                "page_num": idx + 1,
                "total_pages": total_pages,
                "raw_gray": raw_gray,
                "cleaned_gray": cleaned_gray,
                "binary": binary_ink,
                "img_width": int(raw_gray.shape[1]),
                "img_height": int(raw_gray.shape[0]),
                "pdf_width": float(pdf_width),
                "pdf_height": float(pdf_height),
                "deskew_angle": angle,
            }
    finally:
        doc.close()
