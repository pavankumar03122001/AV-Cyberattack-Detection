
"""Main Streamlit entry point for the Vehicle Cyberattack Detector."""

import streamlit as st

from ui import common as common
from ui import (
    page_alerts,
    page_export,
    page_help,
    page_overview,
    page_performance,
    page_scan,
)

st.set_page_config(
    page_title="Vehicle Cyberattack Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

common.inject_css()

# Define application pages with unique URL paths
pages = {
    "scan": st.Page(
        page_scan.render,
        title="Scan data",
        icon="🛡️",
        url_path="scan-data",
        default=True,
    ),
    "overview": st.Page(
        page_overview.render,
        title="Security overview",
        icon="📊",
        url_path="security-overview",
    ),
    "alerts": st.Page(
        page_alerts.render,
        title="Alert review",
        icon="🚨",
        url_path="alert-review",
    ),
    "export": st.Page(
        page_export.render,
        title="Export results",
        icon="⬇️",
        url_path="export-results",
    ),
    "performance": st.Page(
        page_performance.render,
        title="Model performance",
        icon="📈",
        url_path="model-performance",
    ),
    "help": st.Page(
        page_help.render,
        title="Help & glossary",
        icon="❓",
        url_path="help-glossary",
    ),
}

# Make page definitions available to shared UI components
common.PAGES = pages

# Configure sidebar navigation
navigation = st.navigation(
    {
        "Analyse": [
            pages["scan"],
            pages["overview"],
            pages["alerts"],
            pages["export"],
        ],
        "Understand": [
            pages["performance"],
            pages["help"],
        ],
    },
    position="sidebar",
)

# Run selected page
navigation.run()

