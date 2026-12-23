from pathlib import Path
import json

import pytest

from smartmail.predictor import SmartMailPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "artifacts" / "smartmail_model.joblib"
STRESS_PATH = REPO_ROOT / "data" / "stress_tests.json"


@pytest.fixture(scope="module")
def predictor() -> SmartMailPredictor:
    if not MODEL_PATH.exists():
        pytest.skip("Model artifact not trained yet.")
    return SmartMailPredictor.from_artifact(MODEL_PATH)


def test_calibrated_probabilities_bounded(predictor: SmartMailPredictor):
    res = predictor.predict("Hi team, please review the attached project timeline before Friday.")
    assert 0.0 <= res.spam_probability <= 1.0
    assert abs((res.spam_probability + res.legitimate_probability) - 1.0) < 1e-3
    assert 0 <= res.risk_score <= 100
    assert res.verdict in {"spam", "legitimate", "uncertain"}


def test_gibberish_and_short_return_uncertain(predictor: SmartMailPredictor):
    for txt in ["", "   ", "asdfghjkl qwertyuiop zxcvbnm", "1234567890 !@#$%", "ok", "hi"]:
        res = predictor.predict(txt)
        assert res.verdict == "uncertain", f"Expected uncertain for {txt!r}, got {res.verdict}"


def test_phishing_and_obfuscated_spam_detected(predictor: SmartMailPredictor):
    p1 = predictor.predict(
        "Verify immediately at http://paypa1-secure-login.xyz/verify",
        subject="URGENT: Account suspended",
    )
    assert p1.verdict == "spam"
    assert p1.url_analysis.has_brand_spoof is True
    assert p1.indicators

    p2 = predictor.predict("Fr3e m0n3y c1ick h3r3 n0w!!! Claim your $1000 b0nus today!")
    assert p2.verdict == "spam"
    assert any(i.category == "obfuscation" for i in p2.indicators)


def test_profiles_respect_monotonic_thresholds(predictor: SmartMailPredictor):
    txt = "Limited special offer this week! Check out our new catalog and reply for discount details."
    r_strict = predictor.predict(txt, profile="strict")
    r_lowfp = predictor.predict(txt, profile="low_fp")
    assert r_strict.thresholds["high"] < r_lowfp.thresholds["high"]


def test_stress_test_suite_high_pass_rate(predictor: SmartMailPredictor):
    cases = json.loads(STRESS_PATH.read_text(encoding="utf-8"))
    passed = 0
    for c in cases:
        res = predictor.predict(c["text"], subject=c["subject"])
        if res.verdict == c["expected_verdict"]:
            passed += 1
    assert passed / len(cases) >= 0.85, f"Only {passed}/{len(cases)} stress tests passed."
