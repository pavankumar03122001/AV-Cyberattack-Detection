"""Shared helpers for every page of the Streamlit app."""
from __future__ import annotations

import io
import json
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import ALERT_THRESHOLD, DATA_SAMPLES, METRICS_PATH, MODEL_BUNDLE_PATH, EDA_PATH
from src.detector import Detector, summarize
from src.plot_style import CLASS_COLORS, INK, INK2, GRID, STATUS
from src.preprocessing import validate_and_clean

PAGES: dict = {}   # filled by app.py so pages can link to each other

DEMOS = {
    "mixed": ("demo_mixed_traffic_labelled.csv", "Mixed traffic – normal + 5 attack types",
              "8,200 held-out messages with short attack bursts injected. Contains the true labels, "
              "so you can also see how well the detector did."),
    "normal": ("demo_normal_only.csv", "Normal traffic only",
               "3,000 held-out normal messages. A good detector should stay quiet here."),
    "problems": ("demo_with_problems.csv", "File with data problems",
                 "30 messages, 6 of them broken on purpose – shows how invalid rows are explained."),
    "hex": ("demo_hex_format.csv", "Hexadecimal format",
            "300 messages written in hex (e.g. ID 123, byte FF) – the app detects the format automatically."),
}

CLASS_COLOR_BY_LABEL = {
    "Normal traffic": CLASS_COLORS["BENIGN"],
    "Denial of Service (DoS)": CLASS_COLORS["DoS"],
    "Spoofing – Gas pedal": CLASS_COLORS["GAS"],
    "Spoofing – Engine RPM": CLASS_COLORS["RPM"],
    "Spoofing – Vehicle speed": CLASS_COLORS["SPEED"],
    "Spoofing – Steering wheel": CLASS_COLORS["STEERING_WHEEL"],
    "Suspicious – type unclear": "#6a4ce2",
}
PRIORITY_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟡", "—": ""}


# ----------------------------------------------------------------------------
# Look & feel
# ----------------------------------------------------------------------------
def inject_css():
    st.markdown("""
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1250px;}
      .hero h1 {font-size: 2.0rem; margin-bottom: .2rem;}
      .hero p {color: #555; font-size: 1.05rem; margin-top: 0;}
      .step {border: 1px solid rgba(11,11,11,.10); border-radius: 12px; padding: 14px 16px; height: 100%;
             background: #ffffff;}
      .step .num {display:inline-block; width:28px; height:28px; border-radius:50%; background:#0E7C86;
                  color:white; text-align:center; line-height:28px; font-weight:700; margin-right:8px;}
      .step b {font-size: 1.02rem;}
      .step p {color:#555; margin:.4rem 0 0 0; font-size:.93rem;}
      .verdict {border-radius: 12px; padding: 16px 18px; margin: 6px 0 10px 0; font-size: 1.05rem;}
      .verdict.bad {background:#fdecec; border-left: 6px solid #dc3c3d;}
      .verdict.good {background:#e9f7ec; border-left: 6px solid #0aac23;}
      .muted {color:#666; font-size:.9rem;}
      .reason {background:#f6f8fb; border-radius:10px; padding:12px 14px; border:1px solid #e7e7e7;}
      div[data-testid="stMetric"] {background:#ffffff;}
    </style>
    """, unsafe_allow_html=True)


def plotly_layout(fig: go.Figure, height=340, legend=True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=13),
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)),
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#c2c2c2", tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#c2c2c2", tickfont=dict(color=INK2))
    return fig


# ----------------------------------------------------------------------------
# Cached resources
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the detection model …")
def load_detector() -> Detector:
    return Detector(MODEL_BUNDLE_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_eda() -> dict:
    return json.loads(EDA_PATH.read_text(encoding="utf-8")) if EDA_PATH.exists() else {}


@st.cache_data
def sample_bytes(name: str) -> bytes:
    return (DATA_SAMPLES / name).read_bytes()


def model_ready() -> bool:
    return MODEL_BUNDLE_PATH.exists() and METRICS_PATH.exists()


# ----------------------------------------------------------------------------
# Scanning
# ----------------------------------------------------------------------------
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Read every column as text so the validator can explain bad values itself."""
    return pd.read_csv(io.BytesIO(data), dtype=str, skipinitialspace=True)


def run_scan(data: bytes, file_name: str, number_format: str = "auto", threshold: float = ALERT_THRESHOLD):
    """Validate + score a file and store everything in the session. Returns (ok, message)."""
    try:
        raw = read_csv_bytes(data)
    except Exception as exc:  # noqa: BLE001 – show any parser error to the user in plain words
        st.session_state.pop("scan", None)
        return False, [f"The file could not be read as a CSV table ({type(exc).__name__}: {exc}). "
                       "Please upload a comma-separated text file with a header row."]

    v = validate_and_clean(raw, number_format=number_format)
    if not v.ok:
        st.session_state.pop("scan", None)
        return False, v.errors

    out = load_detector().predict(v.clean, threshold=threshold)
    st.session_state["scan"] = {
        "file_name": file_name, "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "results": out.results, "invalid": v.invalid, "warnings": v.warnings, "number_format": v.number_format,
        "has_labels": v.has_labels, "n_input_rows": v.n_input_rows, "seconds": out.seconds,
        "threshold": threshold, "summary": summarize(out.results),
    }
    return True, v.warnings


def get_scan():
    return st.session_state.get("scan")


def require_scan() -> dict | None:
    """Friendly empty state when a results page is opened before scanning."""
    scan = get_scan()
    if scan is None:
        st.info("**No data scanned yet.** Upload a recording (or pick a sample file) on the *Scan data* page first.",
                icon="ℹ️")
        if "scan" in PAGES:
            st.page_link(PAGES["scan"], label="Go to Scan data", icon="🛡️")
    return scan


def scan_caption(scan: dict):
    st.caption(f"File **{scan['file_name']}** · scanned {scan['scanned_at']} · "
               f"{scan['summary']['total']:,} messages checked · number format: {scan['number_format']} · "
               f"alert threshold {scan['threshold']:.2f}")


def verdict_banner(summary: dict):
    if summary["suspicious"]:
        st.markdown(
            f"<div class='verdict bad'>🚨 <b>{summary['suspicious']:,} suspicious message(s)</b> found out of "
            f"{summary['total']:,} ({summary['suspicious_share']*100:.2f} %). Review them on the "
            f"<b>Alert review</b> page.</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            f"<div class='verdict good'>✅ <b>No suspicious messages</b> among {summary['total']:,} checked. "
            "This means nothing matched known attack behaviour – it is not a guarantee that the recording is safe."
            "</div>", unsafe_allow_html=True)


def boundary_note():
    st.caption("🔒 Read-only decision support for security analysts and researchers. This tool never sends "
               "commands to a vehicle and never blocks messages. Every alert needs human review.")


def status_colors():
    return STATUS
