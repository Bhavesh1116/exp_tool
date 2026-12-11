"""Local offline Tesseract OCR engine wrapper."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from src.models import OCRLine, OCRWord
from src.phi_masker import mask_phi


_WINDOWS_TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
]


def resolve_tesseract_cmd(configured_path: str = "") -> str | None:
    """Locate local tesseract.exe binary without requiring network access."""
    if configured_path and Path(configured_path).is_file():
        return configured_path
    env_path = os.environ.get("TESSERACT_CMD", "").strip()
    if env_path and Path(env_path).is_file():
        return env_path
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    for candidate in _WINDOWS_TESSERACT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def configure_tesseract(configured_path: str = "") -> str:
    """Configure pytesseract binary path and raise a clear error if missing."""
    cmd = resolve_tesseract_cmd(configured_path)
    if not cmd:
        raise RuntimeError(
            "Tesseract OCR executable not found. Install Tesseract OCR locally "
            "(e.g., C:\\Program Files\\Tesseract-OCR\\tesseract.exe) or set "
            "settings.tesseract_cmd in config/dictionary.yaml."
        )
    pytesseract.pytesseract.tesseract_cmd = cmd
    return cmd


def extract_ocr_lines(
    cleaned_gray: np.ndarray,
    configured_tesseract_cmd: str = "",
) -> tuple[list[OCRLine], list[OCRWord]]:
    """Run local Tesseract OCR on a preprocessed grayscale page.

    Returns grouped OCRLine objects (each with PHI-masked text) and raw OCRWord objects.
    """
    configure_tesseract(configured_tesseract_cmd)

    # Slight border padding helps Tesseract near page edges
    padded = cv2.copyMakeBorder(
        cleaned_gray, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255
    )

    data = pytesseract.image_to_data(
        padded,
        lang="eng",
        config="--oem 1 --psm 6",
        output_type=Output.DICT,
    )

    words: list[OCRWord] = []
    grouped: dict[tuple[int, int, int], list[OCRWord]] = {}

    n = len(data["text"])
    for i in range(n):
        raw_txt = (data["text"][i] or "").strip()
        if not raw_txt:
            continue

        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0

        # Subtract the 10px border offset and clamp to valid image coordinates
        x = max(0, int(data["left"][i]) - 10)
        y = max(0, int(data["top"][i]) - 10)
        w = max(1, int(data["width"][i]))
        h = max(1, int(data["height"][i]))

        # Skip huge full-page noise artifacts reported as bogus words
        img_h, img_w = cleaned_gray.shape[:2]
        if w > img_w * 0.9 and h > img_h * 0.4:
            continue

        word = OCRWord(
            text=raw_txt,
            conf=conf,
            bbox=(x, y, x + w, y + h),
            block_num=int(data["block_num"][i]),
            par_num=int(data["par_num"][i]),
            line_num=int(data["line_num"][i]),
        )
        words.append(word)
        key = (word.block_num, word.par_num, word.line_num)
        grouped.setdefault(key, []).append(word)

    lines: list[OCRLine] = []
    for key in sorted(grouped.keys()):
        line_words = sorted(grouped[key], key=lambda item: item.bbox[0])
        line_text = " ".join(w.text for w in line_words)
        x0 = min(w.bbox[0] for w in line_words)
        y0 = min(w.bbox[1] for w in line_words)
        x1 = max(w.bbox[2] for w in line_words)
        y1 = max(w.bbox[3] for w in line_words)
        valid_confs = [w.conf for w in line_words if w.conf >= 0]
        avg_conf = sum(valid_confs) / len(valid_confs) if valid_confs else 0.0

        lines.append(
            OCRLine(
                text=line_text,
                masked_text=mask_phi(line_text),
                bbox=(x0, y0, x1, y1),
                avg_conf=avg_conf,
                words=line_words,
            )
        )

    return lines, words
