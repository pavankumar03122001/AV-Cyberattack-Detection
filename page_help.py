"""Page 6 – Help & glossary."""
from __future__ import annotations

import streamlit as st

from src.config import CLASS_DISPLAY, CLASS_EXPLANATION, MULTICLASS_ORDER
from ui import common as c


def render():
    st.title("❓ Help & glossary")

    st.subheader("Quick start")
    st.markdown(
        "1. Open **Scan data** and upload a CSV with the columns `ID, DATA_0 … DATA_7` – or click *Scan this sample*.\n"
        "2. Read the coloured result box. Red = suspicious messages were found, green = none were found.\n"
        "3. Open **Security overview** for charts, then **Alert review** to inspect individual alerts.\n"
        "4. Use **Export results** to download the predictions, the alerts and a short summary.\n"
        "5. Check **Model performance** to understand how reliable the detector is and where it can fail.")

    st.subheader("Glossary")
    terms = {
        "CAN bus": "The internal network that lets a car's electronic control units (ECUs) – engine, brakes, "
                   "steering, dashboard – talk to each other. Each message is short (up to 8 bytes).",
        "CAN ID (arbitration ID)": "A number at the start of every CAN message saying what the message is about "
                                   "and how important it is. Lower IDs win when two ECUs talk at once.",
        "Payload / data bytes": "The 8 values DATA_0 … DATA_7 (each 0–255) that carry the actual content, e.g. a "
                                "speed or RPM reading.",
        "Spoofing": "Sending fake messages that pretend to come from a real ECU, so other ECUs act on false values.",
        "Denial of Service (DoS)": "Flooding the bus with messages so legitimate ones are delayed or lost.",
        "Suspicious score": "A number from 0 to 1 produced by the detector. At or above the alert threshold "
                            "(default 0.50) a message is flagged. It ranks messages; it is not a calibrated probability.",
        "Priority": "High (score ≥ 0.90), Medium (≥ 0.70) or Low (≥ threshold) – helps decide what to look at first.",
        "New pattern": "A message whose exact ID + payload never appeared in the training data. Its score is less "
                       "certain.",
        "False alarm (false positive)": "A normal message flagged as suspicious.",
        "Missed attack (false negative)": "An attack message judged normal.",
    }
    for k, v in terms.items():
        st.markdown(f"**{k}** – {v}")

    st.subheader("Attack types the model knows")
    for code in MULTICLASS_ORDER:
        st.markdown(f"- **{CLASS_DISPLAY[code]}** – {CLASS_EXPLANATION[code]}")

    st.subheader("Frequently asked questions")
    faq = {
        "Can this tool stop an attack on my car?":
            "No. It is a read-only analysis tool for recorded data. It never connects to a vehicle, never sends "
            "commands and never blocks messages.",
        "My file was rejected – why?":
            "The file must be a CSV with a header row and the columns ID and DATA_0 … DATA_7. The error message "
            "lists exactly what is missing. Download the template on the Scan data page to compare.",
        "Some rows were 'set aside' – what does that mean?":
            "Those rows had a missing value, text instead of a number, a byte outside 0–255 or an ID outside "
            "0–2047. They are not guessed or repaired (that could hide an attack); they are listed with the reason.",
        "Why could a normal message be flagged?":
            "If it uses an ID or payload that the model only ever saw in attacks, or a combination that never "
            "appeared in training. Check the 'Why flagged' text and the surrounding messages.",
        "Will it work for my vehicle?":
            "Not reliably without retraining. It learned the messages of one 2019 Ford. Other models use other "
            "IDs and payload layouts.",
        "Is my data uploaded anywhere?":
            "No. When you run the app locally, files are processed in memory on your own computer.",
    }
    for q, a in faq.items():
        with st.expander(q):
            st.write(a)

    st.subheader("About the model and the data")
    m = c.load_metrics()
    b = m["bundle"]
    st.markdown(
        f"- **Data:** CICIoV2024, Canadian Institute for Cybersecurity, University of New Brunswick – CAN traffic "
        f"of a 2019 Ford with DoS and four spoofing attacks.\n"
        f"- **Detection model:** {b['binary_model']['name']}; **attack-type model:** {b['multi_model']['name']}.\n"
        f"- **Trained:** {b['trained_at']} with scikit-learn {b['versions']['scikit-learn']}.\n"
        f"- **Split:** chronological 70 / 15 / 15 blocks inside each recording; results on the last 15 %.\n"
        "- **Citation:** E. C. P. Neto et al., “CICIoV2024: Advancing realistic IDS approaches against DoS and "
        "spoofing attack in IoV CAN bus,” *Internet of Things*, 101209, 2024.")
    c.boundary_note()
