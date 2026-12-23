"""Human-readable suspicious indicators and linear feature-contribution explanations."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Dict, List, Tuple

import numpy as np

from smartmail.ood import OODReport
from smartmail.preprocessing import CleanedEmail
from smartmail.url_analyzer import URLAnalysisSummary

_URGENCY_PAT = re.compile(
    r"\b(?:urgent|immediately|action required|final warning|final notice|suspended|"
    r"locked|deactivat\w*|expires?\s+today|within\s+\d+\s+hours?|last\s+chance|"
    r"act\s+now|limited\s+time|account\s+(?:at\s+risk|compromised|limited|disabled))\b",
    re.IGNORECASE,
)
_CREDENTIAL_PAT = re.compile(
    r"\b(?:verify\s+(?:your\s+)?(?:account|identity|email|password|login)|"
    r"confirm\s+(?:your\s+)?(?:account|details|identity|payment)|"
    r"update\s+(?:your\s+)?(?:billing|payment|account|password)|"
    r"reset\s+(?:your\s+)?password|password|sign\s+in|log\s+in|otp|one[\-\s]?time\s+code|"
    r"social\s+security|ssn|bank\s+account|credit\s+card|pin\s+number|cvv|kyc|wire\s+transfer)\b",
    re.IGNORECASE,
)
_REWARD_PAT = re.compile(
    r"\b(?:congratulations|you\s+(?:have\s+)?won|claim\s+(?:your\s+)?(?:prize|reward|bonus)|"
    r"free\s+(?:money|gift|cash|trial|iphone|bonus|entry)|winner|lottery|jackpot|"
    r"gift\s+card|guaranteed\s+income|work\s+from\s+home|million\s+dollars?|inheritance|"
    r"crypto\s+(?:giveaway|bonus)|double\s+your|no\s+cost)\b",
    re.IGNORECASE,
)
_IMPERSONATION_PAT = re.compile(
    r"\b(?:dear\s+(?:valued\s+)?(?:customer|user|member|client|account\s+holder)|"
    r"security\s+team|billing\s+department|it\s+help\s?desk|fraud\s+department|"
    r"technical\s+support|irs|paypal|microsoft\s*365|amazon\s+prime|bank\s+of\s+america|"
    r"apple\s+id|netflix\s+billing)\b",
    re.IGNORECASE,
)


@dataclass
class Indicator:
    """One explainable risk or quality signal."""

    category: str
    severity: str  # "critical" | "high" | "medium" | "low" | "info"
    title: str
    detail: str
    evidence: List[str]

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class FeatureContribution:
    """Linear model contribution w_i * x_i for one token or meta-feature."""

    feature: str
    direction: str  # "spam" | "legitimate"
    contribution: float
    source: str  # "word" | "char" | "meta"

    def to_dict(self) -> Dict:
        return asdict(self)


def build_indicators(
    cleaned: CleanedEmail,
    url_summary: URLAnalysisSummary,
    ood_report: OODReport,
) -> List[Indicator]:
    """Assemble prioritized human-readable indicators for UI and API output."""
    indicators: List[Indicator] = []
    norm = cleaned.normalized_text
    plain = cleaned.plain_text

    # 1) OOD / Quality indicators.
    if ood_report.is_ood:
        sev = "info" if ood_report.is_too_short else "medium"
        indicators.append(
            Indicator(
                category="input_quality",
                severity=sev,
                title="Input flagged as out-of-distribution / uncertain",
                detail="; ".join(ood_report.reasons) if ood_report.reasons else "Insufficient or atypical linguistic patterns.",
                evidence=ood_report.flags[:5],
            )
        )

    # 2) URL / Phishing link indicators.
    if url_summary.has_display_mismatch:
        hits = [f.defanged for f in url_summary.findings if f.display_text_mismatch]
        indicators.append(
            Indicator(
                category="phishing_link",
                severity="critical",
                title="Deceptive link text mismatch",
                detail="HTML anchor text displays a different domain than the actual destination URL.",
                evidence=hits[:3],
            )
        )
    if url_summary.has_brand_spoof:
        hits = [f.defanged for f in url_summary.findings if "brand_impersonation" in f.flags]
        indicators.append(
            Indicator(
                category="phishing_link",
                severity="critical",
                title="Brand impersonation or lookalike domain",
                detail="One or more links resemble a known brand on an unofficial domain.",
                evidence=hits[:3],
            )
        )
    if url_summary.has_ip_url:
        hits = [f.defanged for f in url_summary.findings if "ip_address_host" in f.flags]
        indicators.append(
            Indicator(
                category="phishing_link",
                severity="high",
                title="Link uses raw IP address",
                detail="Legitimate organizations rarely ask users to sign in via bare IP addresses.",
                evidence=hits[:3],
            )
        )
    if url_summary.has_punycode:
        hits = [f.defanged for f in url_summary.findings if "punycode_or_homograph" in f.flags]
        indicators.append(
            Indicator(
                category="phishing_link",
                severity="high",
                title="Punycode / mixed-script domain",
                detail="Domain uses internationalized characters that can mimic trusted letters.",
                evidence=hits[:3],
            )
        )
    if url_summary.has_suspicious_tld:
        hits = [f.defanged for f in url_summary.findings if "suspicious_tld" in f.flags]
        indicators.append(
            Indicator(
                category="phishing_link",
                severity="medium",
                title="High-risk top-level domain",
                detail="One or more links use a TLD commonly abused in phishing campaigns.",
                evidence=hits[:3],
            )
        )
    if url_summary.has_shortener:
        hits = [f.defanged for f in url_summary.findings if "url_shortener" in f.flags]
        indicators.append(
            Indicator(
                category="phishing_link",
                severity="medium",
                title="Shortened URL obscures destination",
                detail="URL shorteners mask where a link actually redirects.",
                evidence=hits[:3],
            )
        )
    exec_hits = [f.defanged for f in url_summary.findings if "dangerous_file_extension" in f.flags]
    if exec_hits:
        indicators.append(
            Indicator(
                category="phishing_link",
                severity="critical",
                title="Link targets risky downloadable file",
                detail="URL ends in an executable, script, archive, or macro-enabled attachment format.",
                evidence=exec_hits[:3],
            )
        )

    # 3) Obfuscation tactics.
    if cleaned.leet_replacements:
        pairs = list(dict.fromkeys(f"{orig} → {dec}" for orig, dec in cleaned.leet_replacements))
        indicators.append(
            Indicator(
                category="obfuscation",
                severity="high",
                title="Leetspeak / character-substitution obfuscation",
                detail="Characters were substituted with digits or symbols to evade basic spam filters.",
                evidence=pairs[:6],
            )
        )
    if cleaned.homoglyph_count > 0:
        indicators.append(
            Indicator(
                category="obfuscation",
                severity="high",
                title="Mixed-script homoglyph characters",
                detail=f"Detected {cleaned.homoglyph_count} lookalike Cyrillic/Greek character(s) mixed into Latin words.",
                evidence=[f"{cleaned.homoglyph_count} homoglyph(s)"],
            )
        )
    if cleaned.invisible_char_count > 0:
        indicators.append(
            Indicator(
                category="obfuscation",
                severity="high",
                title="Hidden / zero-width Unicode characters",
                detail=f"Detected {cleaned.invisible_char_count} invisible formatting character(s) often used to break keyword filters.",
                evidence=[f"{cleaned.invisible_char_count} hidden char(s)"],
            )
        )
    if cleaned.separator_obfuscations or cleaned.spaced_obfuscations:
        ev = list(dict.fromkeys(cleaned.separator_obfuscations + cleaned.spaced_obfuscations))
        indicators.append(
            Indicator(
                category="obfuscation",
                severity="medium",
                title="Split or spaced-out obfuscated words",
                detail="Words were split with spaces or punctuation to bypass simple tokenizers.",
                evidence=ev[:5],
            )
        )

    # 4) Linguistic social-engineering cues (on normalized text!).
    urg_hits = list(dict.fromkeys(m.group(0).lower() for m in _URGENCY_PAT.finditer(norm)))
    if urg_hits:
        indicators.append(
            Indicator(
                category="social_engineering",
                severity="high",
                title="Urgency or account-threat language",
                detail="Pressures the recipient to act quickly or threatens account suspension.",
                evidence=urg_hits[:5],
            )
        )

    cred_hits = list(dict.fromkeys(m.group(0).lower() for m in _CREDENTIAL_PAT.finditer(norm)))
    if cred_hits:
        indicators.append(
            Indicator(
                category="social_engineering",
                severity="high",
                title="Credential or financial information request",
                detail="Requests login verification, passwords, payment updates, or sensitive personal data.",
                evidence=cred_hits[:5],
            )
        )

    rew_hits = list(dict.fromkeys(m.group(0).lower() for m in _REWARD_PAT.finditer(norm)))
    if rew_hits:
        indicators.append(
            Indicator(
                category="spam_lure",
                severity="medium",
                title="Prize, cash, or unsolicited offer lure",
                detail="Uses common promotional, lottery, or easy-money bait language.",
                evidence=rew_hits[:5],
            )
        )

    imp_hits = list(dict.fromkeys(m.group(0).lower() for m in _IMPERSONATION_PAT.finditer(norm)))
    if imp_hits and (urg_hits or cred_hits or url_summary.max_risk_score >= 25):
        indicators.append(
            Indicator(
                category="impersonation",
                severity="medium",
                title="Generic greeting or organization impersonation",
                detail="Combines generic authority/brand phrasing with urgent or credential requests.",
                evidence=imp_hits[:5],
            )
        )

    # 5) Formatting signals.
    letters = [c for c in plain if c.isalpha()]
    if len(letters) >= 20:
        upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
        if upper_ratio >= 0.45:
            indicators.append(
                Indicator(
                    category="formatting",
                    severity="low",
                    title="Excessive uppercase text",
                    detail=f"{upper_ratio:.0%} of letters are uppercase, which is common in aggressive spam.",
                    evidence=[f"{upper_ratio:.0%} uppercase"],
                )
            )
    excl_count = plain.count("!")
    if excl_count >= 3:
        indicators.append(
            Indicator(
                category="formatting",
                severity="low",
                title="Repeated exclamation marks",
                detail=f"Contains {excl_count} exclamation marks.",
                evidence=[f"{excl_count} '!' marks"],
            )
        )

    sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    indicators.sort(key=lambda ind: sev_rank.get(ind.severity, 9))
    return indicators


def _unwrap_linear_estimator(pipeline_or_cal):
    """Extract (feature_union_or_vec, linear_clf) from a Pipeline or CalibratedClassifierCV."""
    target = pipeline_or_cal
    # Handle CalibratedClassifierCV wrapping a Pipeline.
    if hasattr(target, "calibrated_classifiers_") and target.calibrated_classifiers_:
        target = target.calibrated_classifiers_[0].estimator
    if hasattr(target, "named_steps"):
        steps = list(target.named_steps.items())
        if len(steps) >= 2:
            vec = steps[0][1]
            clf = steps[-1][1]
            # Handle CalibratedClassifierCV inside the last pipeline step!
            if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
                clf = clf.calibrated_classifiers_[0].estimator
            return vec, clf
    return None, None


def compute_top_contributions(
    model,
    normalized_text: str,
    raw_text: str,
    top_k: int = 12,
) -> Tuple[List[FeatureContribution], int]:
    """Return (top_k feature contributions, total nonzero TF-IDF word+char terms).

    Uses exact dot-product contributions w_i * x_i for linear classifiers
    (LogisticRegression, LinearSVC) and log-odds contributions for Naive Bayes.
    """
    vec, clf = _unwrap_linear_estimator(model)
    if vec is None or clf is None:
        return [], 0

    try:
        # Check if vec is a FeatureUnion containing word_tfidf / char_tfidf / meta.
        known_terms = 0
        if hasattr(vec, "transformer_list"):
            X_parts = []
            feat_names: List[str] = []
            feat_sources: List[str] = []
            for name, trans in vec.transformer_list:
                inp = [raw_text] if name == "meta" else [normalized_text]
                part = trans.transform(inp)
                if name in ("word", "char", "word_tfidf", "char_tfidf"):
                    known_terms += int(part.nnz)
                X_parts.append(part)
                names = trans.get_feature_names_out()
                src = "meta" if name == "meta" else ("char" if "char" in name else "word")
                feat_names.extend([str(n) for n in names])
                feat_sources.extend([src] * len(names))
            from scipy import sparse

            X = sparse.hstack(X_parts, format="csr")
        else:
            X = vec.transform([normalized_text])
            known_terms = int(X.nnz)
            feat_names = [str(n) for n in vec.get_feature_names_out()]
            feat_sources = ["word"] * len(feat_names)

        # Retrieve weight vector pushing toward positive class (1 = spam/phishing).
        if hasattr(clf, "coef_"):
            weights = np.asarray(clf.coef_).ravel()
        elif hasattr(clf, "feature_log_prob_") and clf.feature_log_prob_.shape[0] == 2:
            weights = np.asarray(clf.feature_log_prob_[1] - clf.feature_log_prob_[0]).ravel()
        else:
            return [], known_terms

        nz_indices = X.nonzero()[1]
        if len(nz_indices) == 0:
            return [], known_terms

        vals = np.asarray(X[0, nz_indices].todense()).ravel()
        contribs = vals * weights[nz_indices]

        # Rank by absolute contribution, but prefer interpretable word/meta features over noisy char substrings.
        ranked = []
        for idx, c in zip(nz_indices, contribs):
            if abs(c) < 1e-4:
                continue
            fname = feat_names[idx]
            src = feat_sources[idx]
            # Clean display prefix for meta features.
            if src == "meta":
                display = fname.replace("meta_", "").replace("_", " ")
            elif src == "char":
                display = f'"{fname}" (char)'
            else:
                display = fname
            # Slightly prioritize word & meta interpretability while keeping strong char evidence.
            display_priority = abs(c) * (0.72 if src == "char" else 1.0)
            ranked.append((display_priority, float(c), display, src))

        ranked.sort(key=lambda item: item[0], reverse=True)
        # Keep a balanced mix (up to top_k total, max 4 char n-grams so explanations stay crisp).
        results: List[FeatureContribution] = []
        char_kept = 0
        for _, c, display, src in ranked:
            if src == "char" and char_kept >= 4:
                continue
            if src == "char":
                char_kept += 1
            results.append(
                FeatureContribution(
                    feature=display,
                    direction="spam" if c > 0 else "legitimate",
                    contribution=round(c, 4),
                    source=src,
                )
            )
            if len(results) >= top_k:
                break
        return results, known_terms
    except Exception:
        return [], 0


def count_word_tfidf_terms(model, normalized_text: str) -> int:
    """Fast count of matched word TF-IDF terms (avoids counting coincidental char n-grams in gibberish)."""
    vec, _ = _unwrap_linear_estimator(model)
    if vec is None:
        return 0
    try:
        if hasattr(vec, "transformer_list"):
            for name, trans in vec.transformer_list:
                if "word" in name:
                    return int(trans.transform([normalized_text]).nnz)
            # fallback
            return int(vec.transformer_list[0][1].transform([normalized_text]).nnz)
        return int(vec.transform([normalized_text]).nnz)
    except Exception:
        return 0
