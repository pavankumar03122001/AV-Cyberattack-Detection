"""Page 5 – Export results."""
from __future__ import annotations

import streamlit as st

from src.config import BYTE_COLS
from ui import common as c

EXPORT_COLS = ["row_ref", "verdict", "priority", "suspicious_score", "attack_type", "attack_type_label",
               "type_confidence", "can_id", "can_id_hex", *BYTE_COLS, "payload_hex", "new_pattern", "reason"]


def summary_text(scan: dict) -> str:
    s, res = scan["summary"], scan["results"]
    alerts = res[res.verdict == "Suspicious"]
    lines = [
        "VEHICLE CYBERATTACK DETECTOR – ALERT SUMMARY",
        "=" * 46,
        f"File:             {scan['file_name']}",
        f"Scanned at:       {scan['scanned_at']}",
        f"Number format:    {scan['number_format']}",
        f"Alert threshold:  {scan['threshold']:.2f}",
        "",
        f"Rows in file:             {scan['n_input_rows']:,}",
        f"Rows set aside (invalid): {len(scan['invalid']):,}",
        f"Messages checked:         {s['total']:,}",
        f"Normal:                   {s['normal']:,}",
        f"Suspicious:               {s['suspicious']:,} ({s['suspicious_share']*100:.2f} %)",
        f"New (unseen) patterns:    {s['new_patterns']:,}",
        "",
        "Alerts by likely attack type:",
        *[f"  - {k}: {v:,}" for k, v in s["by_type"].items()],
        "",
        "Alerts by priority:",
        *[f"  - {k}: {s['by_priority'].get(k, 0):,}" for k in ("High", "Medium", "Low")],
        "",
        "CAN IDs with most alerts:",
        *[f"  - {k}: {v:,}" for k, v in s["top_ids"].items()],
        "",
    ]
    if len(alerts):
        g = (alerts.groupby(["can_id_hex", "payload_hex", "attack_type_label"]).agg(
            n=("row_ref", "size"), first=("row_ref", "min"), last=("row_ref", "max"))
             .reset_index().sort_values("n", ascending=False).head(15))
        lines.append("Most frequent suspicious messages (ID | payload | type | count | rows):")
        for _, r in g.iterrows():
            lines.append(f"  - {r.can_id_hex} | {r.payload_hex} | {r.attack_type_label} | {r.n:,} | "
                         f"{r['first']:,}–{r['last']:,}")
        lines.append("")
    lines += [
        "IMPORTANT",
        "This is a read-only decision-support prototype trained on the CICIoV2024 dataset (one 2019 Ford",
        "vehicle). Scores are model scores, not calibrated probabilities. Every alert requires human review;",
        "the tool must not be used to send commands to a vehicle or to block safety-critical messages.",
    ]
    return "\n".join(lines)


def render():
    st.title("⬇️ Export results")
    scan = c.require_scan()
    if not scan:
        return
    c.scan_caption(scan)
    res = scan["results"]
    alerts = res[res.verdict == "Suspicious"]
    stem = scan["file_name"].rsplit(".", 1)[0]
    cols = [x for x in EXPORT_COLS + [k for k in res.columns if k.startswith("true_")] if x in res.columns]

    a, b = st.columns(2, gap="large")
    with a:
        with st.container(border=True):
            st.markdown("**🗂️ All predictions** – one row per checked message with verdict, score, attack type and "
                        "reason.")
            st.download_button(f"Download all predictions ({len(res):,} rows)",
                               res[cols].to_csv(index=False).encode("utf-8"), f"{stem}_predictions.csv",
                               "text/csv", type="primary", icon="⬇️", width="stretch")
        with st.container(border=True):
            st.markdown("**🚨 Alerts only** – just the suspicious messages, highest score first.")
            st.download_button(f"Download alerts ({len(alerts):,} rows)",
                               alerts.sort_values("suspicious_score", ascending=False)[cols]
                               .to_csv(index=False).encode("utf-8"), f"{stem}_alerts.csv", "text/csv",
                               icon="⬇️", width="stretch", disabled=alerts.empty)
    with b:
        with st.container(border=True):
            st.markdown("**📝 Alert summary** – a short text report to attach to an investigation ticket.")
            txt = summary_text(scan)
            st.download_button("Download alert summary (.txt)", txt.encode("utf-8"), f"{stem}_alert_summary.txt",
                               "text/plain", icon="⬇️", width="stretch")
        with st.container(border=True):
            st.markdown("**⛔ Rows set aside** – rows that could not be checked, with the reason.")
            st.download_button(f"Download rows set aside ({len(scan['invalid']):,})",
                               scan["invalid"].to_csv(index=False).encode("utf-8"), f"{stem}_rows_set_aside.csv",
                               "text/csv", icon="⬇️", width="stretch", disabled=scan["invalid"].empty)

    st.subheader("Preview of the alert summary")
    st.code(txt, language=None)
    with st.expander("What is in the predictions file?"):
        st.markdown(
            "| Column | Meaning |\n|---|---|\n"
            "| `row_ref` | Data-row number in your original file (1 = first row after the header) |\n"
            "| `verdict` | *Normal* or *Suspicious* |\n"
            "| `priority` | High (score ≥ 0.90), Medium (≥ 0.70), Low (≥ threshold) |\n"
            "| `suspicious_score` | 0 = looks normal … 1 = looks like an attack (not a calibrated probability) |\n"
            "| `attack_type` / `attack_type_label` | Most likely attack type (only for suspicious rows) |\n"
            "| `type_confidence` | Share of the attack-type model's vote for that type |\n"
            "| `can_id`, `can_id_hex`, `DATA_0…7`, `payload_hex` | The message itself |\n"
            "| `new_pattern` | True if this exact message never appeared in the training data |\n"
            "| `reason` | Plain-English explanation of the verdict |\n"
            "| `true_*` | Your own label columns, if the file had them |")
