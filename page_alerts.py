"""Page 3 – Alert review."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import BYTE_COLS, CLASS_EXPLANATION
from ui import common as c

MAX_ROWS_SHOWN = 20_000


def _details(row: pd.Series):
    code = row["attack_type"]
    st.markdown(f"#### {c.PRIORITY_ICON.get(row['priority'], '')} Row {int(row['row_ref']):,} – "
                f"{row['attack_type_label']}")
    a, b, d = st.columns(3)
    a.metric("Suspicious score", f"{row['suspicious_score']:.2f}", border=True,
             help="0 = looks normal, 1 = looks like an attack. It is a model score, not a calibrated probability.")
    b.metric("Priority", row["priority"], border=True)
    d.metric("Attack-type confidence", "—" if pd.isna(row["type_confidence"]) else f"{row['type_confidence']:.2f}",
             border=True, help="Share of the attack-type model's vote that went to this type.")
    st.markdown(f"<div class='reason'><b>Why was it flagged?</b><br>{row['reason']}</div>", unsafe_allow_html=True)
    st.markdown(f"**About this attack type:** {CLASS_EXPLANATION.get(code, '')}")
    st.markdown("**The message itself**")
    msg = pd.DataFrame([[row["can_id_hex"], int(row["can_id"])] + [int(row[b]) for b in BYTE_COLS]],
                       columns=["ID (hex)", "ID (dec)"] + [f"Byte {i}" for i in range(8)])
    st.dataframe(msg, hide_index=True, width="stretch")
    st.caption(f"Payload in hex: `{row['payload_hex']}`")
    st.markdown("**Suggested next steps:** check which ECU normally sends this ID, look at the messages just before "
                "and after this row, and confirm with the vehicle's message specification before acting. "
                "Do not block traffic on a live vehicle based on this alert alone.")


def render():
    st.title("🚨 Alert review")
    scan = c.require_scan()
    if not scan:
        return
    c.scan_caption(scan)
    res = scan["results"]
    alerts = res[res.verdict == "Suspicious"]
    if alerts.empty:
        st.success("No alerts – every message was judged normal.", icon="✅")
        return

    st.markdown("Use the filters to narrow the list, then **click a row** to see why it was flagged.")
    f1, f2, f3, f4 = st.columns([2.2, 1.6, 1.6, 1.4])
    types = sorted(alerts.attack_type_label.unique())
    sel_types = f1.multiselect("Attack type", types, default=types)
    sel_prio = f2.multiselect("Priority", ["High", "Medium", "Low"], default=["High", "Medium", "Low"],
                              format_func=lambda p: f"{c.PRIORITY_ICON[p]} {p}")
    ids = sorted(alerts.can_id_hex.unique())
    sel_ids = f3.multiselect("CAN ID", ids, placeholder="All IDs")
    min_score = f4.slider("Minimum score", 0.0, 1.0, float(scan["threshold"]), 0.05)

    view = alerts[alerts.attack_type_label.isin(sel_types) & alerts.priority.isin(sel_prio)
                  & (alerts.suspicious_score >= min_score)]
    if sel_ids:
        view = view[view.can_id_hex.isin(sel_ids)]

    mode = st.segmented_control("View", ["Individual messages", "Grouped by identical message"],
                                default="Individual messages", required=True,
                                help="Attacks often repeat the same message thousands of times. The grouped view "
                                     "shows each distinct message once with how often it occurred.")
    st.caption(f"Showing {min(len(view), MAX_ROWS_SHOWN):,} of {len(view):,} matching alerts "
               f"({len(alerts):,} alerts in total).")
    if view.empty:
        st.info("No alerts match the filters.")
        return

    if mode == "Grouped by identical message":
        g = (view.groupby(["can_id_hex", "payload_hex", "attack_type_label"])
             .agg(count=("row_ref", "size"), first_row=("row_ref", "min"), last_row=("row_ref", "max"),
                  max_score=("suspicious_score", "max"), reason=("reason", "first"))
             .reset_index().sort_values("count", ascending=False))
        st.dataframe(g, hide_index=True, width="stretch", height=460, column_config={
            "can_id_hex": "CAN ID", "payload_hex": "Payload (hex)", "attack_type_label": "Likely attack type",
            "count": st.column_config.NumberColumn("Times seen", format="%d"),
            "first_row": st.column_config.NumberColumn("First row", format="%d"),
            "last_row": st.column_config.NumberColumn("Last row", format="%d"),
            "max_score": st.column_config.ProgressColumn("Highest score", min_value=0, max_value=1, format="%.2f"),
            "reason": st.column_config.TextColumn("Why flagged", width="large")})
        return

    shown = view.head(MAX_ROWS_SHOWN).copy()
    shown["prio"] = shown.priority.map(lambda p: f"{c.PRIORITY_ICON[p]} {p}")
    cols = ["row_ref", "prio", "attack_type_label", "suspicious_score", "can_id_hex", "payload_hex", "reason"]
    event = st.dataframe(
        shown[cols], hide_index=True, width="stretch", height=430, on_select="rerun",
        selection_mode="single-row", key="alert_table",
        column_config={
            "row_ref": st.column_config.NumberColumn("Row #", format="%d", help="Data-row number in your file"),
            "prio": "Priority", "attack_type_label": "Likely attack type",
            "suspicious_score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.2f"),
            "can_id_hex": "CAN ID", "payload_hex": "Payload (hex)",
            "reason": st.column_config.TextColumn("Why flagged", width="large")})

    sel = event.selection.rows if event and event.selection else []
    with st.container(border=True):
        if sel:
            _details(shown.iloc[sel[0]])
        else:
            st.markdown("👆 **Click a row** in the table to see the full explanation. Showing the first alert:")
            _details(shown.iloc[0])
