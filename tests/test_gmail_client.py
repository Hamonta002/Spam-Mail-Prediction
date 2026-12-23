import base64
from urllib.parse import parse_qs, urlparse

import pytest

from smartmail.email_parser import parse_eml_bytes
from smartmail.gmail_client import (
    GMAIL_READONLY_SCOPE,
    GmailClientError,
    GmailOAuthConfig,
    build_authorization_url,
    create_signed_state,
    exchange_code_for_token,
    fetch_raw_message_bytes,
    get_profile_email,
    list_messages,
    load_gmail_oauth_config,
    verify_signed_state,
)


class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    def __init__(self, get_map=None, post_resp=None):
        self.get_map = get_map or {}
        self.post_resp = post_resp
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append(("GET", url, params))
        return self.get_map[url]

    def post(self, url, data=None, timeout=None):
        self.calls.append(("POST", url, data))
        return self.post_resp

    def close(self):
        pass


def _cfg() -> GmailOAuthConfig:
    return GmailOAuthConfig(
        client_id="12345.apps.googleusercontent.com",
        client_secret="super-secret-test-key",
        redirect_uri="https://example.streamlit.app",
    )


def test_load_config_handles_missing_and_placeholders(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("GOOGLE_REDIRECT_URI", raising=False)
    assert load_gmail_oauth_config({}) is None
    assert (
        load_gmail_oauth_config(
            {"gmail": {"client_id": "YOUR_ID", "client_secret": "YOUR_SECRET", "redirect_uri": "http://localhost:8501"}}
        )
        is None
    )
    cfg = load_gmail_oauth_config(
        {"gmail": {"client_id": "real-id", "client_secret": "real-sec", "redirect_uri": "http://localhost:8501"}}
    )
    assert cfg is not None
    assert cfg.client_id == "real-id"


def test_signed_state_roundtrip_tamper_and_expiry():
    secret = "test-secret-value"
    state = create_signed_state(secret, now_ts=1_700_000_000)
    assert verify_signed_state(state, secret, max_age_seconds=600, now_ts=1_700_000_300) is True
    assert verify_signed_state(state, secret, max_age_seconds=600, now_ts=1_700_001_000) is False
    assert verify_signed_state(state, "wrong-secret", max_age_seconds=600, now_ts=1_700_000_100) is False
    assert verify_signed_state(state[:-1] + ("0" if state[-1] != "0" else "1"), secret, now_ts=1_700_000_100) is False


def test_authorization_url_uses_readonly_scope_and_online_access():
    url = build_authorization_url(_cfg(), "abc.def.ghi")
    qs = parse_qs(urlparse(url).query)
    assert qs["response_type"] == ["code"]
    assert qs["access_type"] == ["online"]
    assert qs["state"] == ["abc.def.ghi"]
    assert GMAIL_READONLY_SCOPE in qs["scope"][0]


def test_exchange_profile_list_and_fetch_raw():
    raw_eml = (
        b"From: PayPal Alert <scam@evil.xyz>\r\n"
        b"Subject: Urgent verify\r\n"
        b"Authentication-Results: mx.google.com; dmarc=fail\r\n\r\n"
        b"Click http://paypa1-login.xyz/auth"
    )
    raw_b64 = base64.urlsafe_b64encode(raw_eml).decode("ascii").rstrip("=")

    sess = _FakeSession(
        post_resp=_FakeResp(200, {"access_token": "tok-123", "expires_in": 3600}),
        get_map={
            "https://gmail.googleapis.com/gmail/v1/users/me/profile": _FakeResp(
                200, {"emailAddress": "alice@gmail.com"}
            ),
            "https://gmail.googleapis.com/gmail/v1/users/me/messages": _FakeResp(
                200, {"messages": [{"id": "m1", "threadId": "t1"}]}
            ),
            "https://gmail.googleapis.com/gmail/v1/users/me/messages/m1": _FakeResp(
                200,
                {
                    "id": "m1",
                    "threadId": "t1",
                    "snippet": "Click http://paypa1-login.xyz/auth",
                    "labelIds": ["INBOX"],
                    "payload": {
                        "headers": [
                            {"name": "Subject", "value": "Urgent verify"},
                            {"name": "From", "value": "PayPal Alert <scam@evil.xyz>"},
                            {"name": "Date", "value": "Wed, 23 Dec 2026 10:00:00 +0000"},
                        ]
                    },
                    "raw": raw_b64,
                },
            ),
        },
    )

    tok = exchange_code_for_token(_cfg(), "auth-code-1", session=sess)
    assert tok["access_token"] == "tok-123"
    assert get_profile_email("tok-123", session=sess) == "alice@gmail.com"
    msgs = list_messages("tok-123", query="in:inbox", max_results=10, session=sess)
    assert len(msgs) == 1
    assert msgs[0].subject == "Urgent verify"

    fetched = fetch_raw_message_bytes("tok-123", "m1", session=sess)
    parsed = parse_eml_bytes(fetched, filename="gmail_m1.eml")
    assert parsed.auth_results["dmarc"] == "fail"
    assert parsed.has_critical_header_risk is True


def test_expired_token_raises_friendly_error():
    sess = _FakeSession(
        get_map={
            "https://gmail.googleapis.com/gmail/v1/users/me/profile": _FakeResp(401, {"error": "invalid"})
        }
    )
    with pytest.raises(GmailClientError, match="expired"):
        get_profile_email("expired", session=sess)
