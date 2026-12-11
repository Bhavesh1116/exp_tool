"""Offline Streamlit UI for Expedited Appeal FAX Triage (Zero-AI, Zero-Storage)."""

from __future__ import annotations

import pymupdf
import streamlit as st

from src.config_loader import load_config
from src.detectors.service_plan_detector import load_service_matrix
from src.ocr_engine import resolve_tesseract_cmd
from src.pipeline import process_fax_pdf


st.set_page_config(
    page_title="Expedited Appeal FAX Triage",
    page_icon="📑",
    layout="wide",
)


def _render_pdf_previews(pdf_bytes: bytes, max_pages: int = 8) -> list[tuple[int, bytes]]:
    """Render annotated PDF pages to PNG bytes in memory for instant verification."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    previews: list[tuple[int, bytes]] = []
    try:
        for i in range(min(len(doc), max_pages)):
            pix = doc[i].get_pixmap(dpi=150, alpha=False)
            previews.append((i + 1, pix.tobytes("png")))
    finally:
        doc.close()
    return previews


def main() -> None:
    st.title("📑 Expedited Appeal FAX Triage Tool")
    st.caption(
        "100% Offline • Zero AI/LLM • Zero Data Storage • Internal PHI Masking • Exact Page & Line PDF Tagging"
    )

    cfg = load_config()
    matrix_cfg = load_service_matrix()
    tess_path = resolve_tesseract_cmd(cfg.tesseract_cmd)

    with st.sidebar:
        st.header("System Status & Rules")
        if tess_path:
            st.success("Tesseract OCR: Ready (Offline)")
        else:
            st.error("Tesseract OCR: Not Found")
            st.info(
                "Install Tesseract OCR locally on Windows and restart, or set "
                "`settings.tesseract_cmd` in `config/dictionary.yaml`."
            )

        life_as_exp = st.toggle(
            "Auto-escalate Life/Death Risk to EXPEDITED",
            value=cfg.life_risk_triggers_expedited,
            help="When enabled, any clinical life/death risk match marks the final verdict EXPEDITED.",
        )
        cfg.life_risk_triggers_expedited = life_as_exp

        fuzzy_thr = st.slider(
            "Fuzzy OCR Match Threshold",
            min_value=75,
            max_value=98,
            value=cfg.fuzzy_threshold,
            help="Lower catches more fax scan typos; higher reduces false alarms.",
        )
        cfg.fuzzy_threshold = fuzzy_thr

        st.divider()
        st.markdown("**Tag Color Legend**")
        st.markdown("🔴 **Red:** `EXPEDITED` (Keyword / Checked Box)")
        st.markdown("🟣 **Purple:** `LIFE / DEATH RISK`")
        st.markdown("🟠 **Orange:** `NEEDS REVIEW` (Handwriting / Unclear / Add Info)")
        st.divider()
        st.caption("Privacy Mode: Zero files saved to disk. All memory buffers clear on reset.")

    plan_options = ["Auto-Detect from PDF / Unknown"] + matrix_cfg.plans
    plan_choice = st.selectbox(
        "Member Plan / LOB (Job Aid Service Matrix)",
        options=plan_options,
        index=0,
        help="Select the member's plan if known, or leave on Auto-Detect to detect from the fax.",
    )
    selected_plan = None if plan_choice.startswith("Auto-Detect") else plan_choice

    uploaded = st.file_uploader(
        "Drop scanned FAX PDF here",
        type=["pdf"],
        accept_multiple_files=False,
        help="Processed completely in-memory on this machine. No data is stored or sent anywhere.",
    )

    if not uploaded:
        st.info("Upload a scanned FAX PDF above to run instant Expedited vs Standard triage.")
        return

    if not tess_path:
        st.error("Cannot scan PDF until local Tesseract OCR is installed.")
        return

    pdf_bytes = uploaded.getvalue()
    with st.spinner("Scanning FAX pages (Preprocessing → OCR → PHI Masking → Detectors → Tagging)..."):
        result, tagged_pdf = process_fax_pdf(pdf_bytes, cfg, selected_plan=selected_plan)

    plan_badge = result.detected_plan or "Unknown (Conservative Review)"
    # Final Verdict Banner
    if result.verdict == "EXPEDITED":
        st.error(
            f"### 🔴 FINAL DECISION: EXPEDITED  ({result.total_pages} pages • Plan: {plan_badge} • {result.processing_ms} ms)"
        )
    elif result.verdict == "NEEDS REVIEW":
        st.warning(
            f"### 🟠 FINAL DECISION: NEEDS REVIEW  ({result.total_pages} pages • Plan: {plan_badge} • {result.processing_ms} ms)"
        )
    else:
        st.success(
            f"### 🟢 FINAL DECISION: STANDARD  ({result.total_pages} pages • Plan: {plan_badge} • {result.processing_ms} ms)"
        )

    col_dl, col_clear = st.columns([2, 1])
    out_name = f"TAGGED_{uploaded.name}"
    with col_dl:
        st.download_button(
            label="⬇️ Download Tagged Output PDF",
            data=tagged_pdf,
            file_name=out_name,
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with col_clear:
        if st.button("🧹 Clear Session Memory", use_container_width=True):
            st.rerun()

    # PHI-Masked Findings Table
    st.subheader("Detected Triggers (PHI-Masked Summary)")
    if not result.findings:
        st.write("No expedited keywords, ticked expedited checkboxes, life-risk terms, or handwriting flags detected.")
    else:
        rows = [
            {
                "Page": f.page_num,
                "Category": f.category,
                "Detector": f.detector.upper(),
                "Tag": f.label,
                "Masked Case Context": f.masked_snippet,
                "Confidence": f"{int(f.confidence * 100)}%",
            }
            for f in result.findings
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    # Visual Page-by-Page Preview of Tagged PDF
    st.subheader("Tagged PDF Preview (Exact Line & Region Highlights)")
    flagged_set = set(result.flagged_pages)
    previews = _render_pdf_previews(tagged_pdf)
    for page_num, img_bytes in previews:
        badge = "⚠️ FLAGGED" if page_num in flagged_set else "Clean"
        with st.expander(f"Page {page_num} — {badge}", expanded=(page_num in flagged_set or page_num == 1)):
            st.image(img_bytes, use_container_width=True)

    if result.total_pages > len(previews):
        st.caption(f"Showing first {len(previews)} of {result.total_pages} pages. Download the tagged PDF for all pages.")


if __name__ == "__main__":
    main()
