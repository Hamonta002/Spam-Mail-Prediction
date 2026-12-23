"""Lightweight engineered email, phishing, URL, and obfuscation meta-features.

Compatible with scikit-learn Pipelines and FeatureUnion. Returns scaled numeric
signals in roughly [0, 1] range so linear models (LogisticRegression, LinearSVC)
remain well-conditioned alongside TF-IDF sparse vectors.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from smartmail.preprocessing import clean_and_validate_email
from smartmail.url_analyzer import analyze_urls

_URGENCY_RE = re.compile(
    r"\b(?:urgent|immediately|action required|final warning|final notice|suspended|"
    r"locked|deactivat\w*|expires?\s+today|within\s+\d+\s+hours?|last\s+chance|"
    r"account\s+(?:at\s+risk|compromised|limited|disabled)|act\s+now)\b",
    re.IGNORECASE,
)
_CREDENTIAL_RE = re.compile(
    r"\b(?:verify\s+(?:your\s+)?(?:account|identity|email|password|login)|"
    r"confirm\s+(?:your\s+)?(?:account|details|identity|payment)|"
    r"update\s+(?:your\s+)?(?:billing|payment|account|password)|"
    r"reset\s+(?:your\s+)?password|sign\s+in|log\s+in|otp|one[\-\s]?time\s+code|"
    r"social\s+security|ssn|bank\s+account|credit\s+card|pin\s+number|cvv|kyc)\b",
    re.IGNORECASE,
)
_REWARD_RE = re.compile(
    r"\b(?:congratulations|you\s+(?:have\s+)?won|claim\s+(?:your\s+)?prize|"
    r"free\s+(?:money|gift|cash|trial|iphone|bonus)|winner|lottery|jackpot|"
    r"gift\s+card|guaranteed\s+income|work\s+from\s+home|wire\s+transfer|"
    r"million\s+dollars?|inheritance|crypto\s+(?:giveaway|bonus)|double\s+your)\b",
    re.IGNORECASE,
)

FEATURE_NAMES: List[str] = [
    "meta_log_char_len",
    "meta_upper_ratio",
    "meta_excl_density",
    "meta_dollar_density",
    "meta_digit_ratio",
    "meta_has_html",
    "meta_has_invisible",
    "meta_has_homoglyph",
    "meta_leet_count",
    "meta_obf_sep_or_spaced",
    "meta_url_count_norm",
    "meta_url_max_risk",
    "meta_url_has_ip",
    "meta_url_has_shortener",
    "meta_url_has_bad_tld",
    "meta_url_has_brand_spoof",
    "meta_url_has_punycode",
    "meta_url_has_mismatch",
    "meta_urgency_hits",
    "meta_credential_hits",
    "meta_reward_hits",
]


def extract_meta_vector(raw_text: str, cleaned=None) -> List[float]:
    """Extract a fixed-length numeric vector of security/structural cues."""
    if cleaned is None:
        cleaned = clean_and_validate_email(raw_text)
    raw = cleaned.combined_raw or ""
    plain = cleaned.plain_text or ""
    norm = cleaned.normalized_text or ""
    url_summary = analyze_urls(raw)

    n_chars = len(plain)
    letters = [c for c in plain if c.isalpha()]
    n_letters = len(letters)
    n_upper = sum(1 for c in letters if c.isupper())
    n_digits = sum(1 for c in plain if c.isdigit())
    n_excl = plain.count("!")
    n_dollar = plain.count("$") + plain.count("£") + plain.count("€")

    # Match urgency/credential/reward patterns on normalized text so de-leeted words trigger too.
    urgency_hits = min(3, len(_URGENCY_RE.findall(norm))) / 3.0
    cred_hits = min(3, len(_CREDENTIAL_RE.findall(norm))) / 3.0
    reward_hits = min(3, len(_REWARD_RE.findall(norm))) / 3.0

    # Mildly damp upper_ratio on very short text or single acronyms.
    upper_ratio = (n_upper / n_letters) if n_letters >= 10 else 0.0

    return [
        min(1.0, math.log1p(n_chars) / 9.0),
        min(1.0, upper_ratio),
        min(1.0, n_excl / 5.0),
        min(1.0, n_dollar / 3.0),
        min(1.0, n_digits / max(1, n_chars)),
        1.0 if cleaned.has_html else 0.0,
        1.0 if cleaned.invisible_char_count > 0 else 0.0,
        1.0 if cleaned.homoglyph_count > 0 else 0.0,
        min(1.0, len(cleaned.leet_replacements) / 3.0),
        1.0 if (cleaned.spaced_obfuscations or cleaned.separator_obfuscations) else 0.0,
        min(1.0, url_summary.url_count / 5.0),
        url_summary.max_risk_score / 100.0,
        1.0 if url_summary.has_ip_url else 0.0,
        1.0 if url_summary.has_shortener else 0.0,
        1.0 if url_summary.has_suspicious_tld else 0.0,
        1.0 if url_summary.has_brand_spoof else 0.0,
        1.0 if url_summary.has_punycode else 0.0,
        1.0 if url_summary.has_display_mismatch else 0.0,
        urgency_hits,
        cred_hits,
        reward_hits,
    ]


class EmailMetaFeatureExtractor(BaseEstimator, TransformerMixin):
    """Sklearn transformer converting raw email strings into engineered meta-features."""

    def fit(self, X: Iterable[str], y=None):  # noqa: ANN001
        self.n_features_in_ = len(FEATURE_NAMES)
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows = [extract_meta_vector(t if t is not None else "") for t in X]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:  # noqa: ANN001
        return np.asarray(FEATURE_NAMES, dtype=object)
