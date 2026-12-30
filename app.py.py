"""Main Streamlit entry point for the Vehicle Cyberattack Detector."""
import streamlit as st

from ui import common as common
from ui import page_alerts, page_export, page_help, page_overview, page_performance, page_scan

st.set_page_config(
    page_title="Vehicle Cyberattack Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
common.inject_css()

pages = {
    "scan": st.Page(page_scan.render, title="Scan data", icon="🛡️", default=True),
    "overview": st.Page(page_overview.render, title="Security overview", icon="📊"),
    "alerts": st.Page(page_alerts.render, title="Alert review", icon="🚨"),
    "export": st.Page(page_export.render, title="Export results", icon="⬇️"),
    "performance": st.Page(page_performance.render, title="Model performance", icon="📈"),
    "help": st.Page(page_help.render, title="Help & glossary", icon="❓"),
}
common.PAGES = pages

navigation = st.navigation(
    {
        "Analyse": [pages["scan"], pages["overview"], pages["alerts"], pages["export"]],
        "Understand": [pages["performance"], pages["help"]],
    },
    position="sidebar",
)
navigation.run()
