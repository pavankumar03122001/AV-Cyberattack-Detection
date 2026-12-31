"""Page 4 – Model performance & limitations (from the held-out evaluation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MULTICLASS_ORDER
from ui import common as c

SHORT = {"BENIGN": "Normal", "DoS": "DoS", "GAS": "Spoof: GAS", "RPM": "Spoof: RPM",
         "SPEED": "Spoof: SPEED", "STEERING_WHEEL": "Spoof: STEERING"}
SEQ = [[0, "#f4f8fe"], [0.2, "#cce3fd"], [0.4, "#9dc8f7"], [0.6, "#6aabf1"], [0.8, "#2370cd"], [1, "#0e3d7e"]]


def _cm_figure(cm, labels, height):
    cm = np.asarray(cm)
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    text = [[f"{v:,}<br>({p*100:.1f}%)" if v else "0" for v, p in zip(r1, r2)] for r1, r2 in zip(cm, rown)]
    fig = go.Figure(go.Heatmap(
        z=rown, x=labels, y=labels, colorscale=SEQ, zmin=0, zmax=1, showscale=False, text=text,
        texttemplate="%{text}", customdata=cm,
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{customdata:,} messages<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Actual")
    fig.update_xaxes(title="Predicted", side="bottom")
    return c.plotly_layout(fig, height=height, legend=False)


def render():
    st.title("📈 Model performance")
    m = c.load_metrics()
    tb = next(v for v in m["test"]["binary"].values() if v["selected"])
    tm = next(v for v in m["test"]["multiclass"].values() if v["selected"])
    b, mc = tb["test"], tm["test"]
    cm = np.asarray(b["confusion_matrix"])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    n_test = m["split"]["rows"]["test"]

    st.markdown(
        f"These results come from **{n_test:,} held-out messages** – the last 15 % of every recording, which the "
        f"model never saw while learning or while being tuned. On them the detector "
        f"**caught {tp:,} of {tp + fn:,} attack messages** and raised **{fp:,} false alarm(s)** on "
        f"{tn + fp:,} normal messages.")

    k = st.columns(5)
    k[0].metric("Precision", f"{b['precision']:.4f}", border=True,
                help="Of all messages flagged as suspicious, the share that really were attacks.")
    k[1].metric("Recall (detection rate)", f"{b['recall']:.4f}", border=True,
                help="Of all real attack messages, the share the detector flagged.")
    k[2].metric("F1-score", f"{b['f1']:.4f}", border=True, help="Balance of precision and recall (1 = perfect).")
    k[3].metric("False-positive rate", f"{b['false_positive_rate']*100:.4f} %", border=True,
                help="Share of normal messages wrongly flagged.")
    k[4].metric("Attack-type macro-F1", f"{mc['macro_f1']:.4f}", border=True,
                help="Average F1 over the 6 classes, each class counted equally.")
    lat = m["latency"]
    st.caption(f"Deployed models – detection: **{tb['label']}** ({', '.join(f'{k}={v}' for k, v in tb['params'].items())}); "
               f"attack type: **{tm['label']}** ({', '.join(f'{k}={v}' for k, v in tm['params'].items())}). "
               f"Speed: about {lat['microseconds_per_row_batch']:.1f} µs per message in a batch, "
               f"{lat['single_row_ms_median']:.1f} ms for a single message.")

    l, r = st.columns([2, 3], gap="large")
    with l:
        st.subheader("Normal vs attack")
        st.plotly_chart(_cm_figure(b["confusion_matrix"], ["Normal", "Attack"], 330), width="stretch")
        st.caption("Rows = the truth, columns = what the model said. Numbers on the diagonal are correct.")
    with r:
        st.subheader("Attack type")
        st.plotly_chart(_cm_figure(mc["confusion_matrix"], [SHORT[x] for x in MULTICLASS_ORDER], 420),
                        width="stretch")

    st.subheader("Per-class results (test set)")
    pc = pd.DataFrame(mc["per_class"]).T.rename(index=SHORT)
    pc["support"] = pc["support"].astype(int)
    st.dataframe(pc, width="stretch", column_config={
        "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
        "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
        "f1": st.column_config.NumberColumn("F1", format="%.4f"),
        "support": st.column_config.NumberColumn("Messages", format="%d")})

    st.subheader("Why the way of testing matters")
    st.caption("The same model settings, tested three different ways. Only the last row describes the deployed model.")
    rnd, tro = m.get("random_split_check"), m.get("train_only_check")
    if rnd and tro:
        # A static table wraps long text instead of cutting it off.
        st.table(pd.DataFrame([
            {"How it was tested": "Random 85/15 split (not used)", "Detection F1": f"{rnd['binary']['f1']:.4f}",
             "Attack-type macro-F1": f"{rnd['multiclass']['macro_f1']:.4f}",
             "Meaning": "Test rows are copies of training rows – this measures memory, not detection"},
            {"How it was tested": "Train first 70 % → test last 15 %", "Detection F1": f"{tro['binary']['test']['f1']:.4f}",
             "Attack-type macro-F1": f"{tro['multiclass']['test']['macro_f1']:.4f}",
             "Meaning": "The SPEED attack later moved to CAN ID 513 – still detected, but its type was missed"},
            {"How it was tested": "Deployed: train first 85 % → test last 15 %", "Detection F1": f"{b['f1']:.4f}",
             "Attack-type macro-F1": f"{mc['macro_f1']:.4f}", "Meaning": "Has seen the newer attack behaviour"},
        ]).set_index("How it was tested"))
        st.info("**Take-away:** trust the *alert* more than the *attack-type label*. A new form of an attack is still "
                "detected, but may be given the wrong type until the model is retrained.", icon="💡")

    st.subheader("Compared with simple baselines")
    st.caption("“Unseen” = only test messages whose exact ID + payload never occurred in training – the harder, "
               "more honest test of generalisation.")
    rows = []
    for role, v in m["test"]["binary"].items():
        vm = m["test"]["multiclass"][role]
        rows.append({"Model": v["label"] + (" ★" if v["selected"] else ""),
                     "Detection F1": v["test"]["f1"], "Detection F1 (unseen)": v["test_unseen"]["f1"],
                     "False-positive rate": v["test"]["false_positive_rate"],
                     "Attack-type macro-F1": vm["test"]["macro_f1"],
                     "Attack-type macro-F1 (unseen)": vm["test_unseen"]["macro_f1"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(k, format="%.4f") for k in rows[0] if k != "Model"})

    st.subheader("Known limitations – please read")
    eda = c.load_eda()
    st.warning(
        "- **The CAN ID is a strong shortcut.** In this dataset every attack used a CAN ID that normal traffic never "
        "uses, so even a model that only looks at the ID separates normal from attack almost perfectly. A real "
        "attacker who reuses a legitimate ID would be much harder to catch.\n"
        "- **Attacks change over time.** The RPM and SPEED attacks switch to CAN ID 513 late in their recordings. A "
        "model that has not seen this newer form still flags the messages but can name the wrong attack type.\n"
        "- **One car, one lab.** All data comes from one 2019 Ford with the car stationary. Other vehicles have "
        "different IDs and payloads; the model must be retrained and re-validated for them.\n"
        "- **Only known attack types.** DoS and four spoofing types. New kinds of attack may be missed or mislabelled.\n"
        "- **Message by message.** The model looks at one message at a time – it does not use timing or message "
        "frequency, which real intrusion-detection systems also rely on.\n"
        "- **Scores are not probabilities.** The suspicious score ranks messages; it is not a calibrated chance.\n"
        f"- **Heavy duplication.** {eda.get('n_rows', 0):,} rows contain only {eda.get('n_unique_patterns', 0):,} "
        "distinct messages, which is why near-perfect scores are possible and why we also report the 'unseen' results.",
        icon="⚠️")

    with st.expander("📘 What do these metrics mean?"):
        st.markdown(
            "- **Precision** – when the tool raises an alert, how often is it right?\n"
            "- **Recall / detection rate** – of all real attacks, how many did it catch?\n"
            "- **F1-score** – a single number combining precision and recall.\n"
            "- **False-positive rate** – how often normal traffic is wrongly flagged (false alarms).\n"
            "- **Macro-F1** – F1 averaged over classes so that rare attack types count as much as common ones.\n"
            "- **Confusion matrix** – a table of truth (rows) versus prediction (columns).\n"
            "- **Majority-class baseline** – a ‘model’ that always answers *normal*; anything useful must beat it.\n"
            "- **ID-only tree** – a deliberately limited model that only sees the CAN ID, used to measure the shortcut.")
