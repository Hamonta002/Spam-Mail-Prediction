"""Unified SmartMail AI predictor with calibrated probabilities, OOD abstention,
phishing URL analysis, and human-readable explanations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Dict, List, Literal, Optional

import joblib
import numpy as np

from smartmail.explain import (
    FeatureContribution,
    Indicator,
    build_indicators,
    compute_top_contributions,
    count_word_tfidf_terms,
)
from smartmail.ood import OODDetector, OODReport
from smartmail.preprocessing import clean_and_validate_email
from smartmail.url_analyzer import URLAnalysisSummary, analyze_urls

ProfileName = Literal["balanced", "strict", "low_fp"]

# Abstention/decision profiles adjust [low_threshold, high_threshold] around calibrated P(spam).
THRESHOLD_PROFILES: Dict[str, Dict[str, float]] = {
    "balanced": {"low": 0.35, "high": 0.65},
    "strict": {"low": 0.25, "high": 0.50},
    "low_fp": {"low": 0.45, "high": 0.80},
}


@dataclass
class PredictionResult:
    """Complete structured response returned by SmartMail AI (UI & FastAPI)."""

    verdict: Literal["spam", "legitimate", "uncertain"]
    label_display: str
    spam_probability: float
    legitimate_probability: float
    confidence: float
    risk_score: int
    decision_reason: str
    profile: str
    thresholds: Dict[str, float]
    model_name: str
    model_version: str
    calibration_method: str
    ood_report: OODReport
    url_analysis: URLAnalysisSummary
    indicators: List[Indicator] = field(default_factory=list)
    top_features: List[FeatureContribution] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    normalized_preview: str = ""
    latency_ms: float = 0.0
    email_headers: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return {
            "verdict": self.verdict,
            "label_display": self.label_display,
            "spam_probability": self.spam_probability,
            "legitimate_probability": self.legitimate_probability,
            "confidence": self.confidence,
            "risk_score": self.risk_score,
            "decision_reason": self.decision_reason,
            "profile": self.profile,
            "thresholds": self.thresholds,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "calibration_method": self.calibration_method,
            "ood_report": self.ood_report.to_dict(),
            "url_analysis": self.url_analysis.to_dict(),
            "indicators": [ind.to_dict() for ind in self.indicators],
            "top_features": [fc.to_dict() for fc in self.top_features],
            "warnings": self.warnings,
            "normalized_preview": self.normalized_preview,
            "latency_ms": self.latency_ms,
            "email_headers": self.email_headers,
        }


class SmartMailPredictor:
    """Production inference wrapper loading a single versioned joblib bundle."""

    def __init__(self, bundle: Dict) -> None:
        self.model = bundle["model"]
        self.ood_detector: OODDetector = bundle["ood_detector"]
        self.model_name: str = bundle.get("model_name", "SmartMail Multi-Signal LinearSVC")
        self.model_version: str = bundle.get("model_version", "2.0.0")
        self.calibration_method: str = bundle.get("calibration_method", "sigmoid")
        self.default_thresholds: Dict[str, float] = bundle.get(
            "thresholds", {"low": 0.35, "high": 0.65}
        )
        self.metadata: Dict = bundle.get("metadata", {})

    @classmethod
    def from_artifact(cls, path: str | Path) -> "SmartMailPredictor":
        bundle = joblib.load(path)
        return cls(bundle)

    def _resolve_thresholds(self, profile: str) -> Dict[str, float]:
        if profile == "balanced":
            return dict(self.default_thresholds)
        return dict(THRESHOLD_PROFILES.get(profile, self.default_thresholds))

    def predict(
        self,
        text: str | None,
        subject: str | None = None,
        profile: str = "balanced",
        explain: bool = True,
    ) -> PredictionResult:
        """Analyze one email/message and return calibrated verdict + risk signals."""
        t0 = time.perf_counter()
        thresholds = self._resolve_thresholds(profile)
        t_low = float(thresholds["low"])
        t_high = float(thresholds["high"])

        cleaned = clean_and_validate_email(text, subject=subject)
        url_summary = analyze_urls(cleaned.combined_raw)
        has_high_risk_url = url_summary.max_risk_score >= 45
        has_critical_url = url_summary.max_risk_score >= 70

        # Count matched word-level TF-IDF terms so gibberish doesn't slip through via char fragments.
        word_terms = count_word_tfidf_terms(self.model, cleaned.normalized_text)
        ood_report = self.ood_detector.assess(
            raw_text=cleaned.combined_raw,
            normalized_text=cleaned.normalized_text,
            tfidf_known_terms=word_terms,
            has_high_risk_url=has_high_risk_url,
        )

        # Compute calibrated ML probability (if empty, avoid spurious scoring).
        if not cleaned.combined_raw.strip():
            p_spam = 0.5
            top_features: List[FeatureContribution] = []
        else:
            probs = self.model.predict_proba([cleaned.combined_raw])[0]
            p_spam = float(np.clip(probs[1], 0.0, 1.0))
            if explain:
                top_features, _ = compute_top_contributions(
                    self.model,
                    cleaned.normalized_text,
                    cleaned.combined_raw,
                    top_k=12,
                )
            else:
                top_features = []

        p_legit = 1.0 - p_spam

        # Combine calibrated ML probability + phishing URL risk + obfuscation cues into a 0-100 risk score.
        url_boost = 0.0
        if url_summary.max_risk_score >= 45:
            url_boost = 0.30 * (url_summary.max_risk_score / 100.0)
        obf_count = (
            (1 if cleaned.leet_replacements else 0)
            + (1 if cleaned.homoglyph_count > 0 else 0)
            + (1 if cleaned.invisible_char_count > 0 else 0)
            + (1 if (cleaned.spaced_obfuscations or cleaned.separator_obfuscations) else 0)
        )
        obf_boost = min(0.18, 0.08 * obf_count)

        # Decision policy with principled abstention ("uncertain").
        verdict: Literal["spam", "legitimate", "uncertain"]
        if ood_report.is_ood:
            if has_critical_url:
                verdict = "spam"
                decision_reason = (
                    "Text quality is atypical/limited, but a critical phishing link indicator was detected."
                )
            elif (
                not ood_report.is_gibberish
                and not ood_report.is_non_english_script
                and not ood_report.is_placeholder
                and obf_count >= 1
                and p_spam >= t_high
            ):
                verdict = "spam"
                decision_reason = (
                    "Message is brief but exhibits obfuscation combined with high calibrated spam probability."
                )
            else:
                verdict = "uncertain"
                if ood_report.is_non_english_script:
                    decision_reason = "Message is largely non-English / non-Latin script outside training distribution."
                elif ood_report.is_placeholder:
                    decision_reason = "Text resembles placeholder content rather than a real email."
                elif ood_report.is_gibberish:
                    decision_reason = "Message appears to be gibberish or random characters — abstaining instead of guessing."
                elif ood_report.is_too_short:
                    decision_reason = "Message is too short for reliable classification — abstaining."
                else:
                    decision_reason = "Input is out-of-distribution relative to training emails — abstaining."
        elif has_critical_url and p_spam >= t_low:
            verdict = "spam"
            decision_reason = (
                f"Calibrated probability ({p_spam:.1%}) combined with a critical phishing link "
                f"(risk score {url_summary.max_risk_score}/100) indicates phishing/spam."
            )
        elif has_critical_url and p_spam < t_low:
            # Conflict between legitimate-looking text and critical phishing URL -> escalate to uncertain or spam!
            verdict = "spam" if url_summary.has_display_mismatch or url_summary.has_brand_spoof else "uncertain"
            decision_reason = (
                "Email text looks benign, but a critical phishing link was detected — flagging for protection."
                if verdict == "spam"
                else "Conflict detected: text appears legitimate while an embedded link carries critical risk signals."
            )
        elif has_high_risk_url and p_spam < t_low:
            verdict = "uncertain"
            decision_reason = (
                "Text appears legitimate, but an embedded link triggered high-risk phishing indicators — review manually."
            )
        elif p_spam >= t_high:
            verdict = "spam"
            decision_reason = f"Calibrated spam/phishing probability ({p_spam:.1%}) exceeds the spam threshold ({t_high:.0%})."
        elif p_spam <= t_low:
            verdict = "legitimate"
            decision_reason = f"Calibrated spam/phishing probability ({p_spam:.1%}) is below the legitimate threshold ({t_low:.0%})."
        else:
            verdict = "uncertain"
            decision_reason = (
                f"Calibrated probability ({p_spam:.1%}) falls inside the uncertainty zone "
                f"({t_low:.0%}–{t_high:.0%}) — manual review recommended."
            )

        # Compute display confidence & risk score honestly.
        if verdict == "spam":
            confidence = max(p_spam, min(0.95, p_spam + url_boost))
            risk_score = int(round(100 * min(1.0, max(p_spam, url_summary.max_risk_score / 100.0, p_spam + obf_boost * 0.5))))
            label_display = "Spam / Phishing"
        elif verdict == "legitimate":
            confidence = p_legit
            risk_score = int(round(100 * min(0.45, max(p_spam, (url_summary.max_risk_score / 100.0) * 0.5))))
            label_display = "Legitimate"
        else:
            # Uncertainty confidence reflects how decisive the model is (low when OOD or borderline).
            confidence = float(max(0.0, 1.0 - max(ood_report.ood_score, 1.0 - abs(2 * p_spam - 1.0))))
            if ood_report.is_ood and not has_high_risk_url:
                risk_score = int(round(100 * min(0.55, max(0.20, url_summary.max_risk_score / 100.0))))
            else:
                risk_score = int(round(100 * min(0.85, max(p_spam, url_summary.max_risk_score / 100.0 * 0.85))))
            label_display = "Uncertain — Manual Review"

        indicators = build_indicators(cleaned, url_summary, ood_report)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return PredictionResult(
            verdict=verdict,
            label_display=label_display,
            spam_probability=round(p_spam, 4),
            legitimate_probability=round(p_legit, 4),
            confidence=round(float(confidence), 4),
            risk_score=risk_score,
            decision_reason=decision_reason,
            profile=profile,
            thresholds=thresholds,
            model_name=self.model_name,
            model_version=self.model_version,
            calibration_method=self.calibration_method,
            ood_report=ood_report,
            url_analysis=url_summary,
            indicators=indicators,
            top_features=top_features,
            warnings=cleaned.warnings,
            normalized_preview=cleaned.normalized_text[:600],
            latency_ms=latency_ms,
        )

    def predict_parsed_email(
        self,
        parsed,
        profile: str = "balanced",
        explain: bool = True,
    ) -> PredictionResult:
        """Predict on a ParsedEmail (.eml / Gmail 'Download message' / 'Show original' / .mbox)."""
        t0 = time.perf_counter()
        base = self.predict(
            text=parsed.analysis_text,
            subject=parsed.subject,
            profile=profile,
            explain=explain,
        )
        # Re-scan BOTH plain and HTML bodies for URLs so multipart <a href> mismatches are caught.
        url_summary = analyze_urls(parsed.url_scan_text)
        has_critical_url = url_summary.max_risk_score >= 70
        has_high_url = url_summary.max_risk_score >= 45

        # Rebuild body indicators using the richer multipart URL scan + append header/auth/attachment indicators.
        cleaned = clean_and_validate_email(parsed.analysis_text, subject=parsed.subject)
        body_indicators = build_indicators(cleaned, url_summary, base.ood_report)
        sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        merged_indicators = sorted(
            list(parsed.header_indicators) + body_indicators,
            key=lambda ind: sev_rank.get(ind.severity, 9),
        )

        # Fuse header/auth/attachment & multipart URL risks honestly with calibrated verdict.
        verdict = base.verdict
        decision_reason = base.decision_reason
        risk_score = max(base.risk_score, parsed.header_risk_score, url_summary.max_risk_score if has_high_url else 0)
        label_display = base.label_display
        confidence = base.confidence
        t_low = base.thresholds["low"]

        if parsed.has_critical_header_risk or (has_critical_url and url_summary.max_risk_score >= 70):
            if verdict != "spam" and (base.spam_probability >= t_low or parsed.has_critical_header_risk or url_summary.has_display_mismatch or url_summary.has_brand_spoof):
                verdict = "spam"
                label_display = "Spam / Phishing"
                confidence = max(base.confidence, min(0.95, max(parsed.header_risk_score, url_summary.max_risk_score) / 100.0))
                if parsed.has_critical_header_risk:
                    decision_reason = (
                        "Critical email header, authentication (SPF/DKIM/DMARC), or attachment risk detected."
                    )
                else:
                    decision_reason = (
                        f"Critical phishing link (risk score {url_summary.max_risk_score}/100) detected in multipart email HTML."
                    )
        elif parsed.header_risk_score >= 35 and verdict == "legitimate":
            verdict = "uncertain"
            label_display = "Uncertain — Manual Review"
            decision_reason = (
                "Email text looks benign, but sender authentication/header or attachment checks flagged elevated risk — review manually."
            )

        # Keep risk score bounded cleanly.
        if verdict == "legitimate":
            risk_score = min(45, max(base.risk_score, int(parsed.header_risk_score * 0.6)))
        elif verdict == "uncertain":
            risk_score = min(85, max(base.risk_score, int(max(parsed.header_risk_score, url_summary.max_risk_score) * 0.85)))
        else:
            risk_score = min(100, risk_score)

        return PredictionResult(
            verdict=verdict,
            label_display=label_display,
            spam_probability=base.spam_probability,
            legitimate_probability=base.legitimate_probability,
            confidence=round(float(confidence), 4),
            risk_score=int(risk_score),
            decision_reason=decision_reason,
            profile=base.profile,
            thresholds=base.thresholds,
            model_name=base.model_name,
            model_version=base.model_version,
            calibration_method=base.calibration_method,
            ood_report=base.ood_report,
            url_analysis=url_summary,
            indicators=merged_indicators,
            top_features=base.top_features,
            warnings=base.warnings,
            normalized_preview=base.normalized_preview,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            email_headers=parsed.to_metadata_dict(),
        )

    def predict_batch(
        self,
        messages: List[Dict[str, str | None]],
        profile: str = "balanced",
        explain: bool = True,
    ) -> List[PredictionResult]:
        return [
            self.predict(
                text=item.get("text", ""),
                subject=item.get("subject"),
                profile=profile,
                explain=explain,
            )
            for item in messages
        ]
