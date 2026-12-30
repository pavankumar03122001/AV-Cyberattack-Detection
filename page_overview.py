"""Page 2 – Security overview."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CLASS_DISPLAY, MULTICLASS_ORDER
from ui import common as c


def _type_order(labels):
    order = [CLASS_DISPLAY[k] for k in MULTICLASS_ORDER[1:]] + [CLASS_DISPLAY["UNCLASSIFIED"]]
    return [o for o in order if o in labels]


def render():
    st.title("📊 Security overview")
    scan = c.require_scan()
    if not scan:
        return
    c.scan_caption(scan)
    res, s = scan["results"], scan["summary"]
    c.verdict_banner(s)

    k = st.columns(5)
    k[0].metric("Messages checked", f"{s['total']:,}", border=True)
    k[1].metric("✅ Normal", f"{s['normal']:,}", border=True)
    k[2].metric("🚨 Suspicious", f"{s['suspicious']:,}", border=True)
    k[3].metric("Suspicious share", f"{s['suspicious_share']*100:.2f} %", border=True)
    k[4].metric("🔴 High-priority alerts", f"{s['by_priority'].get('High', 0):,}", border=True,
                help="Alerts with a suspicious score of 0.90 or more.")

    alerts = res[res.verdict == "Suspicious"]
    if alerts.empty:
        st.info("There are no alerts to chart. The model judged every message to be normal traffic.", icon="✅")
    else:
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("What kind of attacks?")
            st.caption("Number of suspicious messages per likely attack type.")
            counts = alerts["attack_type_label"].value_counts()
            order = _type_order(counts.index)[::-1]
            fig = go.Figure(go.Bar(
                y=order, x=[counts[o] for o in order], orientation="h",
                marker_color=[c.CLASS_COLOR_BY_LABEL.get(o, "#6a4ce2") for o in order],
                text=[f"{counts[o]:,}" for o in order], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:,} messages<extra></extra>"))
            fig.update_xaxes(title="Suspicious messages", range=[0, counts.max() * 1.18])
            st.plotly_chart(c.plotly_layout(fig, height=300, legend=False), width="stretch")
        with right:
            st.subheader("Which CAN IDs raised alerts?")
            st.caption("The 10 message identifiers with the most alerts (hex and decimal).")
            top = alerts.groupby(["can_id_hex", "can_id"]).size().sort_values(ascending=True).tail(10)
            names = [f"{h} ({d})" for h, d in top.index]
            fig = go.Figure(go.Bar(y=names, x=top.to_numpy(), orientation="h", marker_color="#257de0",
                                   text=[f"{v:,}" for v in top.to_numpy()], textposition="outside",
                                   cliponaxis=False, hovertemplate="ID %{y}: %{x:,} alerts<extra></extra>"))
            fig.update_xaxes(title="Suspicious messages", range=[0, top.max() * 1.18])
            st.plotly_chart(c.plotly_layout(fig, height=300, legend=False), width="stretch")

        st.subheader("Where in the recording do the alerts happen?")
        st.caption("The file is cut into equal slices in the order the messages were recorded. Each bar shows how "
                   "many messages in that slice were flagged, coloured by attack type. Bursts usually mean an "
                   "attack was running at that moment.")
        n_bins = int(min(80, max(10, len(res) // 50)))
        edges = np.linspace(res.row_ref.min(), res.row_ref.max() + 1, n_bins + 1)
        alerts_b = alerts.assign(bin=pd.cut(alerts.row_ref, edges, right=False, labels=False).astype(int))
        centers = (edges[:-1] + edges[1:]) / 2
        fig = go.Figure()
        for lab in _type_order(alerts_b.attack_type_label.unique()):
            cnt = alerts_b[alerts_b.attack_type_label == lab].groupby("bin").size().reindex(range(n_bins), fill_value=0)
            fig.add_bar(x=centers, y=cnt.to_numpy(), name=lab, marker_color=c.CLASS_COLOR_BY_LABEL.get(lab),
                        hovertemplate=f"{lab}<br>rows ≈ %{{x:,.0f}}<br>%{{y:,}} alerts<extra></extra>")
        fig.update_layout(barmode="stack", bargap=0.08)
        fig.update_xaxes(title="Position in the file (row number)")
        fig.update_yaxes(title="Suspicious messages")
        st.plotly_chart(c.plotly_layout(fig, height=320), width="stretch")

        p = st.columns(3)
        for col, name, rng in zip(p, ["High", "Medium", "Low"], ["score ≥ 0.90", "0.70 – 0.90", "0.50 – 0.70"]):
            col.metric(f"{c.PRIORITY_ICON[name]} {name} priority", f"{s['by_priority'].get(name, 0):,}",
                       help=f"Suspicious score {rng}", border=True)

    if s["new_patterns"]:
        st.info(f"**{s['new_patterns']:,} message(s)** have an exact ID + payload combination that never appeared in "
                "the training data. The model still scores them, but treat those scores with extra caution.",
                icon="🆕")

    if scan["has_labels"] and "true_specific_class" in res.columns:
        st.divider()
        st.subheader("How did the detector do on this file?")
        st.caption("Your file contains the true labels, so the predictions can be compared with them. "
                   "(The labels were not used to make the predictions.)")
        truth_attack = res.true_specific_class.str.upper() != "BENIGN"
        pred_attack = res.verdict == "Suspicious"
        tp = int((truth_attack & pred_attack).sum())
        fn = int((truth_attack & ~pred_attack).sum())
        fp = int((~truth_attack & pred_attack).sum())
        tn = int((~truth_attack & ~pred_attack).sum())
        type_ok = (res.loc[truth_attack & pred_attack, "attack_type"] ==
                   res.loc[truth_attack & pred_attack, "true_specific_class"]).mean() if tp else float("nan")
        m = st.columns(4)
        m[0].metric("Attacks caught", f"{tp:,} / {tp + fn:,}", border=True)
        m[1].metric("Attacks missed", f"{fn:,}", border=True)
        m[2].metric("False alarms", f"{fp:,} / {fp + tn:,}", border=True,
                    help="Normal messages that were flagged as suspicious.")
        m[3].metric("Attack type correct", "—" if np.isnan(type_ok) else f"{type_ok*100:.1f} %", border=True,
                    help="Among caught attacks: how often the predicted attack type matched the true one.")
