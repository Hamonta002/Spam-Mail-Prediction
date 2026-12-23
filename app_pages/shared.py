"""Shared cached resource & data loaders for SmartMail AI Streamlit pages."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartmail.predictor import SmartMailPredictor

MODEL_PATH = REPO_ROOT / "artifacts" / "smartmail_model.joblib"
METRICS_PATH = REPO_ROOT / "artifacts" / "metrics.json"
AUDIT_PATH = REPO_ROOT / "artifacts" / "audit.json"


@st.cache_resource(show_spinner="Loading SmartMail AI model...")
def load_predictor() -> Optional[SmartMailPredictor]:
    if not MODEL_PATH.exists():
        return None
    return SmartMailPredictor.from_artifact(MODEL_PATH)


@st.cache_data(ttl="10m")
def load_metrics() -> Optional[Dict[str, Any]]:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl="10m")
def load_audit() -> Optional[Dict[str, Any]]:
    if not AUDIT_PATH.exists():
        return None
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
