"""Offline Streamlit UI for Expedited Appeal FAX Triage (Permissive OSS, Zero-Storage)."""

from __future__ import annotations

import gc
import io

import pypdfium2 as pdfium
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
    doc = pdfium.PdfDocument(pdf_bytes)
    previews: list[tuple[int, bytes]] = []
    scale = 150.0 / 72.0
    try:
        for i in range(min(len(doc), max_pages)):
            page = doc[i]
            bmp = None
            try:
                bmp = page.render(scale=scale, grayscale=False)
                pil_img = bmp.to_pil()
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                previews.append((i + 1, buf.getvalue()))
            finally:
                if bmp is not None:
                    bmp.close()
                page.close()
    finally:
        doc.close()
    return previews


def main() -> None:
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0

    st.title("📑 Expedited Appeal FAX Triage Tool")
    st.caption(
        "100% Offline • Zero AI/LLM • Zero Disk/Temp Storage • HIPAA-Aligned PHI Masking • Permissive OSS Stack"
    )

    cfg = load_config()
    matrix_cfg = load_service_matrix()
    tess_path = resolve_tesseract_cmd(cfg.tesseract_cmd)

    with st.sidebar:
        st.header("System Status & Rules")
        if tess_path:
            st.success("Tesseract OCR: Ready (In-Memory Pipe)")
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
        st.markdown("**Security & Compliance Posture**")
        st.caption(
            "• Zero Temp-Disk OCR (stdin/stdout pipe)\n"
            "• Zero Telemetry / Outbound Calls\n"
            "• PDF Metadata Stripped on Export\n"
            "• 50 MB / 200 Page Safety Guard\n"
            "• 100% Permissive OSS Licenses (No AGPL)"
        )

    tab_pdf, tab_lookup = st.tabs(["📄 FAX PDF Triage", "📋 Manual Matrix Lookup"])
    with tab_pdf:
        _render_pdf_triage_tab(cfg, matrix_cfg, tess_path)
    with tab_lookup:
        _render_manual_lookup_tab(matrix_cfg)


def _reset_manual_lookup() -> None:
    """Reset manual matrix search and dropdown selections to default."""
    st.session_state["manual_lookup_search"] = ""
    st.session_state["manual_lookup_service"] = "-- Select Service Type --"
    st.session_state["manual_lookup_plan"] = "-- Select Member Plan / LOB --"


def _render_manual_lookup_tab(matrix_cfg) -> None:
    """Instant manual Service Type x Member Plan lookup from config/service_matrix.yaml."""
    col_hdr, col_rst = st.columns([4, 1])
    with col_hdr:
        st.subheader("Manual Service × Plan Expedited Check")
    with col_rst:
        st.button("🔄 Reset", on_click=_reset_manual_lookup, use_container_width=True)

    st.caption("Search by service name or keyword (e.g. diapers, PCA, SNF, PT), then select Service Type and Member Plan.")

    if not matrix_cfg.services or not matrix_cfg.plans:
        st.warning("Service matrix is empty or could not be loaded.")
        return

    search_q = st.text_input(
        "🔍 Quick Search Service / Keyword",
        placeholder="Type e.g. diapers, PCA, private duty nursing, SNF, PT, ABA...",
        key="manual_lookup_search",
    ).strip().lower()

    filtered_services = [
        svc
        for svc in matrix_cfg.services
        if not search_q
        or search_q in svc.name.lower()
        or any(search_q in kw.lower() for kw in svc.keywords)
    ]

    if not filtered_services:
        st.warning(f"No service category matched '{search_q}'. Clear the search box or click Reset.")
        return

    service_by_name = {svc.name: svc for svc in filtered_services}
    service_options = ["-- Select Service Type --"] + list(service_by_name.keys())
    plan_options = ["-- Select Member Plan / LOB --"] + matrix_cfg.plans

    col_svc, col_plan = st.columns(2)
    with col_svc:
        selected_service_name = st.selectbox(
            "Service Type",
            options=service_options,
            index=0,
            key="manual_lookup_service",
        )
    with col_plan:
        selected_plan = st.selectbox(
            "Member Plan / LOB",
            options=plan_options,
            index=0,
            key="manual_lookup_plan",
        )

    if selected_service_name == "-- Select Service Type --" or selected_plan == "-- Select Member Plan / LOB --":
        st.info("Select both **Service Type** and **Member Plan / LOB** above to check if it is Expedited.")
        return

    svc = service_by_name[selected_service_name]
    is_expedited = svc.plans.get(selected_plan, False)

    if is_expedited:
        st.error(
            f"### 🔴 EXPEDITED\n"
            f"**{selected_service_name}** under **{selected_plan}** qualifies as **EXPEDITED**."
        )
    else:
        st.success(
            f"### 🟢 NOT EXPEDITED (STANDARD)\n"
            f"**{selected_service_name}** under **{selected_plan}** is **NOT Expedited**."
        )

    if svc.keywords:
        st.info(
            "**Services / Terms Included Under This Category:**  \n"
            + " • ".join(f"`{kw}`" for kw in svc.keywords)
        )

    st.markdown("**All Plans for Selected Service:**")
    plan_rows = [
        {
            "Member Plan / LOB": plan,
            "Result": "🔴 EXPEDITED" if svc.plans.get(plan, False) else "🟢 NOT EXPEDITED",
        }
        for plan in matrix_cfg.plans
    ]
    st.dataframe(plan_rows, use_container_width=True, hide_index=True)


def _render_pdf_triage_tab(cfg, matrix_cfg, tess_path: str | None) -> None:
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
        key=f"fax_pdf_uploader_{st.session_state['uploader_key']}",
        help="Processed completely in-memory on this machine (max 50 MB). No data is stored or sent anywhere.",
    )

    if not uploaded:
        st.info("Upload a scanned FAX PDF above to highlight keywords, checkboxes, and review items.")
        return

    if not tess_path:
        st.error("Cannot scan PDF until local Tesseract OCR is installed.")
        return

    pdf_bytes = uploaded.getvalue()
    try:
        with st.spinner("Scanning FAX pages (Preprocessing → In-Memory OCR → PHI Masking → Detectors → Tagging)..."):
            result, tagged_pdf = process_fax_pdf(pdf_bytes, cfg, selected_plan=selected_plan)
    except ValueError as exc:
        st.error(f"PDF validation error: {exc}")
        return
    except Exception:
        st.error("Unable to process this PDF. Please verify it is a valid, unencrypted PDF file.")
        return
    finally:
        del pdf_bytes

    plan_badge = result.detected_plan or "Unknown"
    flagged_str = ", ".join(map(str, result.flagged_pages)) if result.flagged_pages else "None"
    st.info(
        f"### 📄 Scan Complete — {result.total_pages} pages • Plan: {plan_badge} • Flagged Pages: {flagged_str} • {result.processing_ms} ms"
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
            st.session_state["uploader_key"] += 1
            gc.collect()
            st.rerun()

    # PHI-Masked Findings Table (Color-coded, no verdict tag text)
    st.subheader("Highlighted Locations (PHI-Masked Summary)")
    if not result.findings:
        st.write("No highlights detected on this document.")
    else:
        color_map = {
            "EXPEDITED": "🔴 Red",
            "LIFE_RISK": "🟣 Purple",
            "NEEDS_REVIEW": "🟠 Orange",
        }
        rows = [
            {
                "Page": f.page_num,
                "Highlight": color_map.get(f.category, "🟠 Orange"),
                "Source": f.detector.upper(),
                "Masked Case Context": f.masked_snippet,
                "Confidence": f"{int(f.confidence * 100)}%",
            }
            for f in result.findings
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    # Visual Page-by-Page Preview of Tagged PDF + Side Color Guideline
    col_preview, col_guide = st.columns([3.2, 1])

    with col_guide:
        st.subheader("Color Guideline")
        with st.container(border=True):
            st.markdown("🔴 **Red — EXPEDITED**\n\nExpedited keyword or checked expedited box detected.")
            st.divider()
            st.markdown("🟣 **Purple — LIFE / DEATH RISK**\n\nUrgent clinical life/death risk term detected.")
            st.divider()
            st.markdown("🟠 **Orange — NEEDS REVIEW**\n\nHandwriting, unclear text, or additional info requiring manual review.")
            st.divider()
            st.markdown("🟢 **Green — STANDARD**\n\nNo expedited or manual review triggers detected.")

    with col_preview:
        st.subheader("Tagged PDF Preview (Color Highlights)")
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
