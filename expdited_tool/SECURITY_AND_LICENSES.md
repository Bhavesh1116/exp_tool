# Security & Open-Source License Compliance Summary (US Healthcare Ready)

## 1. Zero-Persistence & PHI Security Controls
- **100% Offline & Zero Outbound Telemetry:** `.streamlit/config.toml` sets `gatherUsageStats = false`, binds strictly to `127.0.0.1`, enables XSRF protection, disables CORS, hides raw stack traces (`showErrorDetails = false`), and caps uploads at 50 MB.
- **Zero Temp-Disk OCR:** `src/ocr_engine.py` pipes PNG bytes directly to local `tesseract.exe` via `stdin`/`stdout` (`shell=False`, 60s timeout). No patient images or OCR output files are ever written to `%TEMP%` or disk.
- **In-Memory Processing & Explicit Cleanup:** Uploaded PDFs live only in Streamlit's in-memory `MemoryUploadedFileManager`. Clicking **Clear Session Memory** rotates the uploader key and invokes `gc.collect()` to release the buffer immediately.
- **HIPAA Safe-Harbor-Aligned Masking:** `src/phi_masker.py` masks names, member/subscriber/claim/MRN/NPI/MBI IDs, SSNs, dates, phone/fax numbers, emails, street addresses, and ZIP codes before rule summaries or PDF annotation popups are created.
- **PDF Metadata Stripping & DoS Guards:** `src/pdf_processor.py` validates PDF headers, enforces 50 MB / 200-page bounds, and `src/pdf_annotator.py` writes clean neutral metadata instead of copying original document `/Info` fields.

## 2. Direct Dependencies & Licenses (No AGPL / Proprietary Restrictions)
| Package | Purpose | License |
| :--- | :--- | :--- |
| `pypdfium2` | In-memory PDF page rendering (PDFium) | BSD-3-Clause / Apache-2.0 |
| `pypdf` | PDF merging, Square annotations, metadata stripping | BSD-3-Clause |
| `reportlab` | Vector highlight & badge rendering | BSD |
| `opencv-python` | Classical image denoising, deskew, checkbox/ink CV | Apache-2.0 |
| `rapidfuzz` | Deterministic OCR typo fuzzy matching | MIT |
| `streamlit` | Local web UI | Apache-2.0 |
| `PyYAML` | Rules & service matrix configuration | MIT |
| `pillow` | Image buffer handling | MIT-CMU |
| `numpy` | In-memory image array operations | BSD-3-Clause |
| `pytest` | Automated unit & pipeline test suite | MIT |
| Local `Tesseract-OCR` | Local CLI OCR binary (`tesseract.exe`) | Apache-2.0 |
