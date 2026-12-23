from email.message import EmailMessage
import mailbox
from pathlib import Path
import tempfile

from smartmail.email_parser import (
    looks_like_raw_email,
    parse_eml_bytes,
    parse_mbox_bytes,
    parse_raw_email_text,
)


def _build_phishing_eml() -> bytes:
    msg = EmailMessage()
    msg["From"] = "PayPal Security <alert@random-evil.xyz>"
    msg["Reply-To"] = "support@collector-mail.top"
    msg["Return-Path"] = "<bounce@other-host.click>"
    msg["To"] = "user@example.com"
    msg["Subject"] = "URGENT: Account suspended"
    msg["Date"] = "Wed, 23 Dec 2026 10:00:00 +0000"
    msg["Authentication-Results"] = (
        "mx.google.com; spf=fail smtp.mailfrom=other-host.click; "
        "dkim=fail header.d=random-evil.xyz; dmarc=fail action=quarantine"
    )
    msg.set_content("Your account is locked. Verify immediately.")
    msg.add_alternative(
        '<html><body><p>Click <a href="http://evil-login.top/verify">https://paypal.com/login</a></p></body></html>',
        subtype="html",
    )
    msg.add_attachment(
        b"dummy payload",
        maintype="application",
        subtype="octet-stream",
        filename="invoice.pdf.exe",
    )
    return msg.as_bytes()


def test_parse_phishing_eml_headers_auth_and_attachment():
    parsed = parse_eml_bytes(_build_phishing_eml(), filename="phish.eml")
    assert parsed.subject == "URGENT: Account suspended"
    assert parsed.auth_results["spf"] == "fail"
    assert parsed.auth_results["dkim"] == "fail"
    assert parsed.auth_results["dmarc"] == "fail"
    assert parsed.has_auth_failure is True
    assert parsed.has_critical_header_risk is True
    assert "evil-login.top" in parsed.url_scan_text
    assert len(parsed.attachments) == 1
    assert parsed.attachments[0].is_risky is True
    assert parsed.attachments[0].severity == "critical"
    cats = {i.category for i in parsed.header_indicators}
    assert {"email_auth", "header_spoofing", "attachment"} <= cats


def test_parse_legit_eml():
    msg = EmailMessage()
    msg["From"] = "Nadia <nadia@university.edu>"
    msg["To"] = "team@university.edu"
    msg["Subject"] = "Weekly lab meeting"
    msg["Authentication-Results"] = "mx.google.com; spf=pass; dkim=pass; dmarc=pass"
    msg.set_content("Hi team, let us meet on Friday at 10 AM in room 302 to review the draft.")
    parsed = parse_eml_bytes(msg.as_bytes(), filename="legit.eml")
    assert parsed.has_auth_failure is False
    assert parsed.has_critical_header_risk is False
    assert parsed.header_risk_score == 0
    assert parsed.header_indicators == []


def test_raw_email_detection_and_parsing():
    raw = _build_phishing_eml().decode("utf-8", errors="replace")
    assert looks_like_raw_email(raw) is True
    assert looks_like_raw_email("Hey, are we still on for lunch tomorrow?") is False
    parsed = parse_raw_email_text(raw)
    assert parsed.from_domain == "random-evil.xyz"


def test_parse_mbox_bytes():
    with tempfile.NamedTemporaryFile(suffix=".mbox", delete=False) as tmp:
        path = tmp.name
    try:
        mb = mailbox.mbox(path)
        mb.add(_build_phishing_eml())
        mb.flush()
        mb.close()
        data = Path(path).read_bytes()
    finally:
        Path(path).unlink(missing_ok=True)

    items = parse_mbox_bytes(data, filename="takeout.mbox", max_messages=10)
    assert len(items) == 1
    assert items[0].has_critical_header_risk is True
