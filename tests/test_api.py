from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from api.main import MODEL_PATH, app


@pytest.fixture(scope="module")
def client() -> TestClient:
    if not MODEL_PATH.exists():
        pytest.skip("Model artifact not trained yet.")
    with TestClient(app) as c:
        yield c


def test_root_and_health_endpoints(client: TestClient):
    r0 = client.get("/")
    assert r0.status_code == 200
    assert r0.json()["status"] == "ok"
    assert r0.json()["docs"] == "/docs"

    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "balanced" in body["profiles"]


def test_model_info_endpoint(client: TestClient):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert "model_name" in body
    assert "calibration_method" in body


def test_predict_spam_legit_uncertain(client: TestClient):
    r_spam = client.post(
        "/predict",
        json={
            "subject": "URGENT PayPal verification",
            "text": "Verify your account at http://paypa1-secure.xyz/login immediately.",
        },
    )
    assert r_spam.status_code == 200
    d_spam = r_spam.json()
    assert d_spam["verdict"] == "spam"
    assert d_spam["url_analysis"]["has_brand_spoof"] is True

    r_gib = client.post("/predict", json={"text": "asdfghjkl qwertyuiop zxcvbnm"})
    assert r_gib.status_code == 200
    assert r_gib.json()["verdict"] == "uncertain"

    r_leg = client.post(
        "/predict",
        json={
            "subject": "Sprint planning call",
            "text": "Hi team, please update your slides before Friday's sprint planning meeting. Thanks!",
        },
    )
    assert r_leg.status_code == 200
    assert r_leg.json()["verdict"] == "legitimate"


def test_batch_predict_and_validation(client: TestClient):
    r = client.post(
        "/predict/batch",
        json={
            "messages": [
                {"text": "hi"},
                {"text": "Verify now at http://192.168.1.50/login.php"},
            ]
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert body["summary"]["uncertain"] >= 1
    assert body["summary"]["spam"] >= 1

    r_bad = client.post("/predict/batch", json={"messages": []})
    assert r_bad.status_code == 422


def test_predict_eml_upload(client: TestClient):
    eml = (
        b"From: PayPal Alert <bad@evil-sender.xyz>\r\n"
        b"Reply-To: collector@other.top\r\n"
        b"Subject: URGENT Account Suspended\r\n"
        b"Authentication-Results: mx.google.com; spf=fail; dmarc=fail\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
        b"Verify immediately at http://paypa1-secure.xyz/login\r\n"
    )
    r = client.post(
        "/predict/eml",
        files={"file": ("gmail_sample.eml", eml, "message/rfc822")},
        data={"profile": "balanced", "explain": "true"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "spam"
    assert body["email_headers"]["auth_results"]["dmarc"] == "fail"
    assert body["url_analysis"]["has_brand_spoof"] is True

