"""Page 1 – Scan data (landing page)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import ALERT_THRESHOLD
from ui import common as c


def _how_it_works():
    cols = st.columns(3)
    steps = [
        ("1", "Upload a recording", "A CSV file of CAN-bus messages: the message <b>ID</b> and its 8 data bytes "
                                    "<b>DATA_0 … DATA_7</b>. No file? Use one of the samples."),
        ("2", "The model checks every message", "A machine-learning model trained on real attacks against a "
                                                "2019 Ford car scores each message and names the likely attack type."),
        ("3", "Review & export", "See an overview, inspect each alert with a plain-English reason, and download "
                                 "the results for your investigation."),
    ]
    for col, (n, title, text) in zip(cols, steps):
        col.markdown(f"<div class='step'><span class='num'>{n}</span><b>{title}</b><p>{text}</p></div>",
                     unsafe_allow_html=True)


def _format_help():
    with st.expander("📄 What should my file look like?"):
        st.markdown(
            "- A **CSV** file (comma-separated text) with a header row.\n"
            "- **Required columns:** `ID`, `DATA_0`, `DATA_1`, … `DATA_7` "
            "(spellings like `can_id`, `Data0` or `data 0` are recognised too).\n"
            "- `ID` is the CAN identifier (0–2047). Each `DATA_n` is one payload byte (0–255).\n"
            "- Values can be **decimal** (`291`, `255`) or **hexadecimal** (`123`, `FF`). The format is detected "
            "automatically – you can force it under *Advanced options*.\n"
            "- Extra columns are ignored. If your file has `label` / `specific_class` columns, they are **not** "
            "used for detection, only to show how well the detector did.\n"
            "- Rows with missing or out-of-range values are set aside and listed with the reason.")
        st.dataframe(pd.read_csv(c.DATA_SAMPLES / "template.csv"), hide_index=True, width="content")
        st.download_button("Download a template CSV", c.sample_bytes("template.csv"), "template.csv", "text/csv",
                           icon="⬇️")


def _show_result():
    scan = c.get_scan()
    if not scan:
        return
    st.divider()
    st.subheader("Result")
    c.scan_caption(scan)
    c.verdict_banner(scan["summary"])
    s = scan["summary"]
    k = st.columns(4)
    k[0].metric("Messages checked", f"{s['total']:,}", border=True)
    k[1].metric("Normal", f"{s['normal']:,}", border=True)
    k[2].metric("Suspicious", f"{s['suspicious']:,}", border=True)
    k[3].metric("Rows set aside", f"{len(scan['invalid']):,}", border=True,
                help="Rows that could not be checked because of missing or invalid values.")
    for w in scan["warnings"]:
        st.warning(w, icon="⚠️")
    if len(scan["invalid"]):
        with st.expander(f"Rows that could not be checked ({len(scan['invalid']):,})", expanded=True):
            st.dataframe(scan["invalid"].rename(columns={"row_ref": "Row #", "reason": "Why it was set aside"}),
                         hide_index=True, width="stretch", height=min(300, 38 + 35 * len(scan["invalid"])))
    st.markdown("**Next:**")
    n = st.columns(4)
    n[0].page_link(c.PAGES["overview"], label="Security overview", icon="📊")
    n[1].page_link(c.PAGES["alerts"], label="Review the alerts", icon="🚨")
    n[2].page_link(c.PAGES["export"], label="Download results", icon="⬇️")
    n[3].page_link(c.PAGES["performance"], label="How reliable is it?", icon="📈")


def render():
    st.markdown("<div class='hero'><h1>🛡️ Vehicle Cyberattack Detector</h1>"
                "<p>Check recorded in-vehicle (CAN bus) messages for Denial-of-Service and spoofing attacks.</p></div>",
                unsafe_allow_html=True)
    if not c.model_ready():
        st.error("The trained model was not found. Run `python run_pipeline.py` once to train it, then reload this page.")
        st.stop()

    _how_it_works()
    st.write("")
    c.boundary_note()

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("① Upload your recording")
        up = st.file_uploader("CSV file of CAN messages", type=["csv"],
                              help="Needs the columns ID and DATA_0 … DATA_7. Max 200 MB.")
        with st.expander("⚙️ Advanced options"):
            fmt = st.radio("Number format of the values", ["auto", "decimal", "hex"], horizontal=True,
                           format_func={"auto": "Detect automatically", "decimal": "Decimal (e.g. 255)",
                                        "hex": "Hexadecimal (e.g. FF)"}.get,
                           help="Hex values without letters (e.g. '10') look like decimals – choose 'Hexadecimal' "
                                "if your tool exports hex.")
            thr = st.slider("Alert threshold", 0.05, 0.95, ALERT_THRESHOLD, 0.05,
                            help="A message is flagged when its suspicious score is at or above this value. "
                                 "Lower = more alerts (fewer missed attacks, more false alarms). "
                                 f"The model was evaluated at {ALERT_THRESHOLD}.")
        if up is not None:
            data = up.getvalue()
            try:
                preview = c.read_csv_bytes(data).head(5)
                st.caption("Preview of the first rows:")
                st.dataframe(preview, hide_index=True, width="stretch")
            except Exception:  # noqa: BLE001
                st.caption("Preview not available – the scan will explain what is wrong.")
            if st.button("🔍 Scan this file", type="primary", width="stretch"):
                with st.spinner("Checking every message …"):
                    ok, msgs = c.run_scan(data, up.name, fmt, thr)
                if ok:
                    st.rerun()          # refresh the sidebar status as well
                for m in msgs:
                    st.error(m, icon="⛔")
        _format_help()

    with right:
        st.subheader("② …or try a sample")
        st.caption("Sample files are taken from the held-out test data – the model never saw them while learning.")
        for key, (fname, title, desc) in c.DEMOS.items():
            with st.container(border=True):
                st.markdown(f"**{title}**  \n<span class='muted'>{desc}</span>", unsafe_allow_html=True)
                b1, b2 = st.columns([1, 1])
                if b1.button("Scan this sample", key=f"demo_{key}", width="stretch"):
                    with st.spinner("Checking every message …"):
                        ok, msgs = c.run_scan(c.sample_bytes(fname), fname)
                    if ok:
                        st.rerun()      # refresh the sidebar status as well
                    for m in msgs:
                        st.error(m, icon="⛔")
                b2.download_button("Download", c.sample_bytes(fname), fname, "text/csv", key=f"dl_{key}",
                                   width="stretch")
        with st.container(border=True):
            st.markdown("**File with wrong columns**  \n<span class='muted'>Shows the error you get when the "
                        "required columns are missing.</span>", unsafe_allow_html=True)
            if st.button("Try it", key="demo_wrong", width="stretch"):
                ok, msgs = c.run_scan(c.sample_bytes("demo_wrong_columns.csv"), "demo_wrong_columns.csv")
                for m in msgs if not ok else []:
                    st.error(m, icon="⛔")

    _show_result()

