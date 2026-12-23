"""Google Gmail API v1 + OAuth 2.0 client (read-only, ephemeral session tokens).

Uses pure `requests` + Python stdlib so no heavy Google client SDKs are required.
- Requests ONLY `https://www.googleapis.com/auth/gmail.readonly` (+ `openid email`).
- Uses `access_type=online` (no refresh tokens stored anywhere).
- Signs OAuth `state` with HMAC-SHA256 keyed by `client_secret` so CSRF protection
  survives Streamlit full-page OAuth redirects without persisting state to disk.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
import os
import secrets
import time
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlencode

import requests

GMAIL_READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
OAUTH_SCOPES = f"{GMAIL_READONLY_SCOPE} openid email"
AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
REVOKE_ENDPOINT = "https://oauth2.googleapis.com/revoke"
GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"

DEFAULT_TIMEOUT_S = 15


@dataclass(frozen=True)
class GmailOAuthConfig:
    client_id: str
    client_secret: str
    redirect_uri: str


@dataclass(frozen=True)
class GmailMessageSummary:
    message_id: str
    thread_id: str
    subject: str
    sender: str
    date: str
    snippet: str
    label_ids: List[str]


class GmailClientError(RuntimeError):
    """Raised when Google OAuth or Gmail API returns an error."""


def load_gmail_oauth_config(secrets_obj: Optional[Mapping[str, Any]] = None) -> Optional[GmailOAuthConfig]:
    """Load Gmail OAuth credentials from Streamlit secrets `[gmail]` or environment variables."""
    client_id = ""
    client_secret = ""
    redirect_uri = ""

    if secrets_obj is not None:
        try:
            section = secrets_obj.get("gmail") if hasattr(secrets_obj, "get") else None
            if section:
                client_id = str(section.get("client_id", "") or "").strip()
                client_secret = str(section.get("client_secret", "") or "").strip()
                redirect_uri = str(section.get("redirect_uri", "") or "").strip()
        except Exception:
            pass

    if not client_id:
        client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    if not client_secret:
        client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    if not redirect_uri:
        redirect_uri = os.environ.get("GOOGLE_REDIRECT_URI", "").strip()

    if not (client_id and client_secret and redirect_uri):
        return None
    if "YOUR_" in client_id or "YOUR_" in client_secret:
        return None
    return GmailOAuthConfig(
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
    )


def _signing_key(client_secret: str) -> bytes:
    return hashlib.sha256(f"smartmail-gmail-state:{client_secret}".encode("utf-8")).digest()


def create_signed_state(client_secret: str, now_ts: Optional[int] = None) -> str:
    """Create a timestamped HMAC-SHA256 signed OAuth CSRF `state` token."""
    ts = int(time.time()) if now_ts is None else int(now_ts)
    nonce = secrets.token_urlsafe(16)
    payload = f"{ts}.{nonce}"
    sig = hmac.new(_signing_key(client_secret), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_signed_state(
    state: str,
    client_secret: str,
    max_age_seconds: int = 600,
    now_ts: Optional[int] = None,
) -> bool:
    """Verify signature and freshness of an HMAC-signed OAuth `state` token."""
    if not state or not client_secret:
        return False
    parts = state.split(".")
    if len(parts) != 3:
        return False
    ts_str, nonce, sig = parts
    if not ts_str.isdigit() or len(nonce) < 10:
        return False
    ts = int(ts_str)
    now = int(time.time()) if now_ts is None else int(now_ts)
    if ts > now + 60 or (now - ts) > max_age_seconds:
        return False
    payload = f"{ts_str}.{nonce}"
    expected = hmac.new(_signing_key(client_secret), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def build_authorization_url(config: GmailOAuthConfig, state: str) -> str:
    """Construct the Google OAuth 2.0 consent URL requesting read-only Gmail access."""
    params = {
        "client_id": config.client_id,
        "redirect_uri": config.redirect_uri,
        "response_type": "code",
        "scope": OAUTH_SCOPES,
        "access_type": "online",
        "include_granted_scopes": "true",
        "prompt": "select_account",
        "state": state,
    }
    return f"{AUTH_ENDPOINT}?{urlencode(params)}"


def exchange_code_for_token(
    config: GmailOAuthConfig,
    code: str,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Exchange an authorization code server-side for a short-lived Google access token."""
    http = session or requests
    resp = http.post(
        TOKEN_ENDPOINT,
        data={
            "code": code,
            "client_id": config.client_id,
            "client_secret": config.client_secret,
            "redirect_uri": config.redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=DEFAULT_TIMEOUT_S,
    )
    if resp.status_code != 200:
        raise GmailClientError(f"Token exchange failed (HTTP {resp.status_code}). Check redirect URI and client credentials.")
    payload = resp.json()
    if "access_token" not in payload:
        raise GmailClientError("Token response did not include an access token.")
    return payload


def revoke_token(access_token: str, session: Optional[requests.Session] = None) -> None:
    """Best-effort revoke of an active OAuth access token on disconnect."""
    if not access_token:
        return
    http = session or requests
    try:
        http.post(REVOKE_ENDPOINT, data={"token": access_token}, timeout=5)
    except Exception:
        pass


def _auth_headers(access_token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {access_token}"}


def get_profile_email(access_token: str, session: Optional[requests.Session] = None) -> str:
    """Fetch the connected Gmail user's email address."""
    http = session or requests
    resp = http.get(
        f"{GMAIL_API_BASE}/profile",
        headers=_auth_headers(access_token),
        timeout=DEFAULT_TIMEOUT_S,
    )
    if resp.status_code == 401:
        raise GmailClientError("Your Gmail session expired. Please reconnect.")
    if resp.status_code != 200:
        raise GmailClientError(f"Could not read Gmail profile (HTTP {resp.status_code}).")
    return str(resp.json().get("emailAddress", ""))


def list_messages(
    access_token: str,
    query: str = "in:inbox",
    max_results: int = 20,
    session: Optional[requests.Session] = None,
) -> List[GmailMessageSummary]:
    """List recent Gmail messages matching a search query with Subject/From/Date metadata."""
    http = session or requests.Session()
    own_session = session is None
    try:
        params: Dict[str, Any] = {"maxResults": max(1, min(50, int(max_results)))}
        if query and query.strip():
            params["q"] = query.strip()

        resp = http.get(
            f"{GMAIL_API_BASE}/messages",
            headers=_auth_headers(access_token),
            params=params,
            timeout=DEFAULT_TIMEOUT_S,
        )
        if resp.status_code == 401:
            raise GmailClientError("Your Gmail session expired. Please reconnect.")
        if resp.status_code == 403:
            raise GmailClientError(
                "Gmail API access denied (HTTP 403). Ensure the Gmail API is enabled in Google Cloud Console "
                "and your account is listed as a test user."
            )
        if resp.status_code != 200:
            raise GmailClientError(f"Failed to list Gmail messages (HTTP {resp.status_code}).")

        refs = resp.json().get("messages") or []
        summaries: List[GmailMessageSummary] = []
        for ref in refs:
            mid = ref.get("id")
            if not mid:
                continue
            m_resp = http.get(
                f"{GMAIL_API_BASE}/messages/{mid}",
                headers=_auth_headers(access_token),
                params=[
                    ("format", "metadata"),
                    ("metadataHeaders", "Subject"),
                    ("metadataHeaders", "From"),
                    ("metadataHeaders", "Date"),
                ],
                timeout=DEFAULT_TIMEOUT_S,
            )
            if m_resp.status_code != 200:
                continue
            data = m_resp.json()
            headers = {
                str(h.get("name", "")).lower(): str(h.get("value", ""))
                for h in (data.get("payload", {}) or {}).get("headers", []) or []
            }
            summaries.append(
                GmailMessageSummary(
                    message_id=str(data.get("id", mid)),
                    thread_id=str(data.get("threadId", "")),
                    subject=headers.get("subject") or "(No subject)",
                    sender=headers.get("from") or "(Unknown sender)",
                    date=headers.get("date") or "",
                    snippet=str(data.get("snippet", "") or ""),
                    label_ids=[str(lbl) for lbl in data.get("labelIds", []) or []],
                )
            )
        return summaries
    finally:
        if own_session:
            http.close()


def fetch_raw_message_bytes(
    access_token: str,
    message_id: str,
    session: Optional[requests.Session] = None,
) -> bytes:
    """Fetch a single Gmail message as raw RFC 5322 bytes suitable for `parse_eml_bytes()`."""
    http = session or requests
    resp = http.get(
        f"{GMAIL_API_BASE}/messages/{message_id}",
        headers=_auth_headers(access_token),
        params={"format": "raw"},
        timeout=DEFAULT_TIMEOUT_S,
    )
    if resp.status_code == 401:
        raise GmailClientError("Your Gmail session expired. Please reconnect.")
    if resp.status_code != 200:
        raise GmailClientError(f"Failed to fetch Gmail message (HTTP {resp.status_code}).")
    raw_b64 = resp.json().get("raw", "")
    if not raw_b64:
        raise GmailClientError("Gmail API returned an empty message body.")
    # Pad base64url safely before decoding.
    padded = raw_b64 + "=" * (-len(raw_b64) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))
