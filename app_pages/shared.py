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
# Bump whenever SmartMailPredictor's interface changes so Streamlit Cloud invalidates stale cached instances.
PREDICTOR_CACHE_VERSION = "2.1.0"


@st.cache_resource(show_spinner="Loading SmartMail AI model...")
def _load_predictor_cached(cache_version: str) -> Optional[SmartMailPredictor]:  # noqa: ARG001
    if not MODEL_PATH.exists():
        return None
    return SmartMailPredictor.from_artifact(MODEL_PATH)


def load_predictor() -> Optional[SmartMailPredictor]:
    pred = _load_predictor_cached(PREDICTOR_CACHE_VERSION)
    if pred is not None and not hasattr(pred, "predict_parsed_email"):
        st.cache_resource.clear()
        pred = _load_predictor_cached(PREDICTOR_CACHE_VERSION)
    return pred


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
