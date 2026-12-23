"""FastAPI prediction service for SmartMail AI — Spam & Phishing Detection.

Run locally:
    uvicorn api.main:app --reload --port 8000

Endpoints:
    GET  /health         — liveness and loaded model metadata
    GET  /model-info     — real benchmark metrics (if artifacts/metrics.json exists)
    POST /predict        — single email prediction with explanations & URL analysis
    POST /predict/batch  — batch prediction (up to 100 emails)
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartmail import __version__
from smartmail.email_parser import parse_eml_bytes
from smartmail.predictor import SmartMailPredictor, THRESHOLD_PROFILES
from smartmail.preprocessing import MAX_INPUT_CHARS

MODEL_PATH = REPO_ROOT / "artifacts" / "smartmail_model.joblib"
METRICS_PATH = REPO_ROOT / "artifacts" / "metrics.json"
MAX_BATCH_SIZE = 100
MAX_EML_BYTES = 10 * 1024 * 1024  # 10 MB upload cap

_state: Dict[str, Optional[SmartMailPredictor]] = {"predictor": None}


def get_predictor() -> SmartMailPredictor:
    if _state["predictor"] is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact not found at {MODEL_PATH}. Run scripts/train_and_eval.py first.",
            )
        _state["predictor"] = SmartMailPredictor.from_artifact(MODEL_PATH)
    return _state["predictor"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if MODEL_PATH.exists():
        _state["predictor"] = SmartMailPredictor.from_artifact(MODEL_PATH)
    yield
    _state["predictor"] = None


app = FastAPI(
    title="SmartMail AI API",
    description=(
        "Calibrated spam and phishing email detection with gibberish/OOD abstention, "
        "static phishing URL risk analysis, and human-readable explanations."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., description="Raw email body or message text.", max_length=MAX_INPUT_CHARS + 5000)
    subject: Optional[str] = Field(default=None, description="Optional email subject line.", max_length=2500)
    profile: Literal["balanced", "strict", "low_fp"] = Field(
        default="balanced",
        description="Decision threshold profile balancing recall vs false positives.",
    )
    explain: bool = Field(default=True, description="Include top linear feature contributions.")


class BatchPredictRequest(BaseModel):
    messages: List[PredictRequest] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)
    profile: Literal["balanced", "strict", "low_fp"] = Field(default="balanced")
    explain: bool = Field(default=False)


class IndicatorOut(BaseModel):
    category: str
    severity: str
    title: str
    detail: str
    evidence: List[str]


class FeatureContributionOut(BaseModel):
    feature: str
    direction: str
    contribution: float
    source: str


class URLFindingOut(BaseModel):
    original: str
    normalized: str
    defanged: str
    scheme: str
    host: str
    registrable_domain: str
    risk_score: int
    risk_level: str
    flags: List[str]
    reasons: List[str]
    display_text_mismatch: bool


class URLAnalysisOut(BaseModel):
    url_count: int
    max_risk_score: int
    overall_risk_level: str
    high_risk_count: int
    has_ip_url: bool
    has_shortener: bool
    has_suspicious_tld: bool
    has_brand_spoof: bool
    has_punycode: bool
    has_display_mismatch: bool
    findings: List[URLFindingOut]


class OODReportOut(BaseModel):
    is_ood: bool
    is_gibberish: bool
    is_too_short: bool
    is_non_english_script: bool
    is_placeholder: bool
    ood_score: float
    avg_bigram_logp: float
    vocab_coverage: float
    alpha_word_count: int
    char_count: int
    vowel_ratio: float
    max_consonant_run: int
    keyboard_mash_ratio: float
    non_latin_ratio: float
    tfidf_known_terms: int
    reasons: List[str]
    flags: List[str]


class PredictResponse(BaseModel):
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
    ood_report: OODReportOut
    url_analysis: URLAnalysisOut
    indicators: List[IndicatorOut]
    top_features: List[FeatureContributionOut]
    warnings: List[str]
    normalized_preview: str
    latency_ms: float
    email_headers: Optional[Dict] = None


class BatchPredictResponse(BaseModel):
    count: int
    summary: Dict[str, int]
    results: List[PredictResponse]


@app.get("/")
def root() -> Dict:
    return {
        "service": "SmartMail AI Prediction API",
        "version": __version__,
        "status": "ok",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "model_info": "GET /model-info",
            "predict": "POST /predict",
            "predict_eml": "POST /predict/eml",
            "predict_batch": "POST /predict/batch",
        },
    }


@app.get("/health")
def health() -> Dict:
    pred = get_predictor()
    return {
        "status": "ok",
        "api_version": __version__,
        "model_name": pred.model_name,
        "model_version": pred.model_version,
        "calibration_method": pred.calibration_method,
        "profiles": THRESHOLD_PROFILES,
    }


@app.get("/model-info")
def model_info() -> Dict:
    pred = get_predictor()
    metrics = None
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {
        "model_name": pred.model_name,
        "model_version": pred.model_version,
        "calibration_method": pred.calibration_method,
        "thresholds": pred.default_thresholds,
        "metadata": pred.metadata,
        "benchmarks": {
            "production_model": metrics.get("production_model") if metrics else None,
            "email_dataset_info": metrics.get("email_dataset_info") if metrics else None,
            "ood_evaluation": metrics.get("ood_evaluation") if metrics else None,
            "selective_abstention_eval": metrics.get("selective_abstention_eval") if metrics else None,
            "stress_tests_summary": (
                {
                    "passed": metrics["stress_tests"]["passed"],
                    "total": metrics["stress_tests"]["total"],
                    "pass_rate": metrics["stress_tests"]["pass_rate"],
                }
                if metrics and "stress_tests" in metrics
                else None
            ),
            "transformer_benchmark": metrics.get("transformer_benchmark") if metrics else None,
        },
    }


@app.post("/predict", response_model=PredictResponse)
def predict_single(req: PredictRequest) -> Dict:
    pred = get_predictor()
    res = pred.predict(
        text=req.text,
        subject=req.subject,
        profile=req.profile,
        explain=req.explain,
    )
    return res.to_dict()


@app.post("/predict/eml", response_model=PredictResponse)
async def predict_eml(
    file: UploadFile = File(..., description="Gmail .eml ('Download message') or raw RFC 5322 .txt file."),
    profile: Literal["balanced", "strict", "low_fp"] = Form(default="balanced"),
    explain: bool = Form(default=True),
) -> Dict:
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_EML_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded email file exceeds 10 MB limit.")
    if not raw_bytes.strip():
        raise HTTPException(status_code=422, detail="Uploaded email file is empty.")
    pred = get_predictor()
    parsed = parse_eml_bytes(raw_bytes, filename=file.filename or "message.eml")
    return pred.predict_parsed_email(parsed, profile=profile, explain=explain).to_dict()


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> Dict:
    if len(req.messages) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Batch size exceeds limit of {MAX_BATCH_SIZE} messages.",
        )
    pred = get_predictor()
    results = [
        pred.predict(
            text=item.text,
            subject=item.subject,
            profile=req.profile,
            explain=req.explain,
        ).to_dict()
        for item in req.messages
    ]
    summary = {
        "spam": sum(1 for r in results if r["verdict"] == "spam"),
        "legitimate": sum(1 for r in results if r["verdict"] == "legitimate"),
        "uncertain": sum(1 for r in results if r["verdict"] == "uncertain"),
        "high_risk_url_messages": sum(1 for r in results if r["url_analysis"]["high_risk_count"] > 0),
    }
    return {
        "count": len(results),
        "summary": summary,
        "results": results,
    }
