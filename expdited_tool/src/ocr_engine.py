"""Local offline Tesseract OCR engine wrapper (Zero Temp-Disk Memory Pipe)."""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np

from src.models import OCRLine, OCRWord
from src.phi_masker import mask_phi


_WINDOWS_TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
]

_OCR_TIMEOUT_SECONDS = 60


def resolve_tesseract_cmd(configured_path: str = "") -> str | None:
    """Locate local tesseract.exe binary without requiring network access."""
    if configured_path:
        p = Path(configured_path)
        if p.is_file():
            return str(p.resolve())
    env_path = os.environ.get("TESSERACT_CMD", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return str(p.resolve())
    on_path = shutil.which("tesseract")
    if on_path and Path(on_path).is_file():
        return str(Path(on_path).resolve())
    for candidate in _WINDOWS_TESSERACT_CANDIDATES:
        p = Path(candidate)
        if p.is_file():
            return str(p.resolve())
    return None


def configure_tesseract(configured_path: str = "") -> str:
    """Verify local Tesseract binary exists and return its resolved path."""
    cmd = resolve_tesseract_cmd(configured_path)
    if not cmd:
        raise RuntimeError(
            "Tesseract OCR executable not found. Install Tesseract OCR locally "
            "(e.g., C:\\Program Files\\Tesseract-OCR\\tesseract.exe) or set "
            "settings.tesseract_cmd in config/dictionary.yaml."
        )
    return cmd


def _run_tesseract_tsv_in_memory(
    cmd: str,
    image: np.ndarray,
    single_thread: bool = False,
) -> str:
    """Pipe fast-encoded PNG bytes to Tesseract via stdin/stdout (zero disk writes)."""
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Failed to encode page image in memory for OCR.")
    png_bytes = encoded.tobytes()

    env = None
    if single_thread:
        env = os.environ.copy()
        env["OMP_THREAD_LIMIT"] = "1"

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        [cmd, "stdin", "stdout", "-l", "eng", "--oem", "1", "--psm", "6", "tsv"],
        input=png_bytes,
        capture_output=True,
        shell=False,
        env=env,
        timeout=_OCR_TIMEOUT_SECONDS,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Tesseract OCR failed (exit {proc.returncode}): {err_msg[:200]}")
    return proc.stdout.decode("utf-8", errors="replace")


def extract_ocr_lines(
    cleaned_gray: np.ndarray,
    configured_tesseract_cmd: str = "",
    resolved_cmd: str | None = None,
    single_thread: bool = False,
) -> tuple[list[OCRLine], list[OCRWord]]:
    """Run local Tesseract OCR on a preprocessed grayscale page purely in memory.

    Returns grouped OCRLine objects (each with PHI-masked text) and raw OCRWord objects.
    """
    cmd = resolved_cmd or configure_tesseract(configured_tesseract_cmd)

    # Slight border padding helps Tesseract near page edges
    padded = cv2.copyMakeBorder(
        cleaned_gray, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255
    )

    tsv_text = _run_tesseract_tsv_in_memory(cmd, padded, single_thread=single_thread)
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t", quoting=csv.QUOTE_NONE)

    words: list[OCRWord] = []
    grouped: dict[tuple[int, int, int], list[OCRWord]] = {}
    img_h, img_w = cleaned_gray.shape[:2]

    for row in reader:
        raw_txt = (row.get("text") or "").strip()
        if not raw_txt:
            continue

        try:
            conf = float(row.get("conf", -1.0))
        except (ValueError, TypeError):
            conf = -1.0

        try:
            left = int(float(row.get("left", 0)))
            top = int(float(row.get("top", 0)))
            w = max(1, int(float(row.get("width", 1))))
            h = max(1, int(float(row.get("height", 1))))
            block_num = int(float(row.get("block_num", 0)))
            par_num = int(float(row.get("par_num", 0)))
            line_num = int(float(row.get("line_num", 0)))
        except (ValueError, TypeError):
            continue

        # Subtract the 10px border offset and clamp to valid image coordinates
        x = max(0, left - 10)
        y = max(0, top - 10)

        # Skip huge full-page noise artifacts reported as bogus words
        if w > img_w * 0.9 and h > img_h * 0.4:
            continue

        word = OCRWord(
            text=raw_txt,
            conf=conf,
            bbox=(x, y, x + w, y + h),
            block_num=block_num,
            par_num=par_num,
            line_num=line_num,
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
