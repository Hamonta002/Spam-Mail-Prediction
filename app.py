"""SmartMail AI — Streamlit multipage entry point."""
from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

st.set_page_config(
    page_title="SmartMail AI — Spam & phishing detection",
    page_icon=":material/shield:",
    layout="wide",
)

analyze_page = st.Page(
    "app_pages/analyze.py",
    title="Analyze email",
    icon=":material/mark_email_read:",
    default=True,
)
batch_page = st.Page(
    "app_pages/batch.py",
    title="Batch scanner",
    icon=":material/stacks:",
)
lab_page = st.Page(
    "app_pages/model_lab.py",
    title="Model lab & benchmarks",
    icon=":material/analytics:",
)

nav = st.navigation([analyze_page, batch_page, lab_page])

with st.sidebar:
    st.markdown("### :material/shield: SmartMail AI")
    st.caption(
        "Calibrated spam & phishing detector with OOD abstention, "
        "link inspection, and model explanations."
    )
    st.badge("v2.0 · Calibrated ML", icon=":material/verified:", color="blue")
    st.caption("Never click links inside suspicious messages. All URL checks run statically offline.")

nav.run()
