"""Safe RFC 5322 (.eml / Gmail 'Download message' / 'Show original') and .mbox parser.

Uses only Python's standard library (`email` and `mailbox`). Never executes
attachments, never writes attachment payloads to disk, and never performs
network requests.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser, Parser
from email.utils import parseaddr
import mailbox
import os
from pathlib import Path
import re
import tempfile
from typing import Dict, List, Optional, Tuple

from smartmail.explain import Indicator
from smartmail.url_analyzer import KNOWN_BRANDS, _registrable_domain

_MAX_ATTACHMENTS = 25
_MAX_MBOX_BYTES = 100 * 1024 * 1024  # 100 MB safety cap

_RISKY_ATTACHMENT_EXTS = {
    ".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".vbe", ".js", ".jse",
    ".msi", ".msp", ".iso", ".img", ".hta", ".jar", ".apk", ".lnk", ".reg",
    ".pif", ".com", ".docm", ".xlsm", ".pptm", ".dotm", ".xltm",
    ".zip", ".rar", ".7z", ".gz", ".tar",
    ".html", ".htm", ".xhtml", ".svg",
}
_HIGH_RISK_EXTS = {
    ".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".vbe", ".js", ".jse",
    ".msi", ".iso", ".img", ".hta", ".jar", ".apk", ".lnk", ".reg", ".pif",
    ".docm", ".xlsm", ".pptm", ".html", ".htm", ".xhtml",
}
_DOC_EXTS = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".txt", ".jpg", ".jpeg", ".png", ".csv"}

_AUTH_HEADER_RE = re.compile(r"\b(spf|dkim|dmarc)\s*=\s*(pass|fail|softfail|neutral|none|temperror|permerror|bestguesspass)\b", re.IGNORECASE)
_RECEIVED_SPF_RE = re.compile(r"^\s*(pass|fail|softfail|neutral|none|temperror|permerror)\b", re.IGNORECASE)
_RAW_HEADER_LINE_RE = re.compile(r"^(?:From|To|Subject|Date|MIME-Version|Return-Path|Delivered-To|Authentication-Results|Message-ID):", re.IGNORECASE | re.MULTILINE)


@dataclass
class AttachmentInfo:
    filename: str
    content_type: str
    size_bytes: int
    is_risky: bool
    severity: str  # "critical" | "high" | "medium" | "low"
    risk_reason: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ParsedEmail:
    filename: str
    subject: str
    from_header: str
    from_display: str
    from_email: str
    from_domain: str
    to_header: str
    date_header: str
    reply_to_header: str
    reply_to_domain: str
    return_path_header: str
    return_path_domain: str
    auth_results: Dict[str, str]  # {"spf": "pass"|..., "dkim": ..., "dmarc": ...}
    body_text: str
    body_html: str
    analysis_text: str
    url_scan_text: str
    attachments: List[AttachmentInfo] = field(default_factory=list)
    header_indicators: List[Indicator] = field(default_factory=list)
    header_risk_score: int = 0
    has_auth_failure: bool = False
    has_critical_header_risk: bool = False

    def to_metadata_dict(self) -> Dict:
        return {
            "filename": self.filename,
            "subject": self.subject,
            "from": self.from_header,
            "from_email": self.from_email,
            "from_domain": self.from_domain,
            "to": self.to_header,
            "date": self.date_header,
            "reply_to": self.reply_to_header,
            "reply_to_domain": self.reply_to_domain,
            "return_path": self.return_path_header,
            "return_path_domain": self.return_path_domain,
            "auth_results": self.auth_results,
            "header_risk_score": self.header_risk_score,
            "has_auth_failure": self.has_auth_failure,
            "has_critical_header_risk": self.has_critical_header_risk,
            "attachments": [a.to_dict() for a in self.attachments],
        }


def looks_like_raw_email(text: str) -> bool:
    """Return True if pasted text resembles raw RFC 5322 Gmail 'Show original' content."""
    if not text or len(text) < 25:
        return False
    head = text[:2000]
    matches = _RAW_HEADER_LINE_RE.findall(head)
    return len({m.lower() for m in matches}) >= 3


def _domain_from_addr(raw_header: str) -> Tuple[str, str, str]:
    display, addr = parseaddr(raw_header or "")
    addr = addr.strip().lower()
    if "@" not in addr:
        return display.strip(), addr, ""
    host = addr.rsplit("@", 1)[-1].strip().strip(">").strip()
    return display.strip(), addr, _registrable_domain(host)


def _extract_auth_results(msg: EmailMessage) -> Dict[str, str]:
    results: Dict[str, str] = {}
    for hdr in msg.get_all("Authentication-Results", []) or []:
        for mech, status in _AUTH_HEADER_RE.findall(str(hdr)):
            key = mech.lower()
            val = status.lower()
            # Preserve strongest failure signal if multiple Authentication-Results headers exist.
            if key not in results or val in {"fail", "softfail", "permerror"}:
                results[key] = val
    if "spf" not in results:
        for hdr in msg.get_all("Received-SPF", []) or []:
            m = _RECEIVED_SPF_RE.match(str(hdr))
            if m:
                results["spf"] = m.group(1).lower()
                break
    return results


def _inspect_attachment(filename: str, content_type: str, size_bytes: int) -> AttachmentInfo:
    clean_name = (filename or "unnamed_attachment").strip()
    low = clean_name.lower()
    parts = low.split(".")
    ext = f".{parts[-1]}" if len(parts) >= 2 else ""
    prev_ext = f".{parts[-2]}" if len(parts) >= 3 else ""

    if len(parts) >= 3 and prev_ext in _DOC_EXTS and ext in _HIGH_RISK_EXTS:
        return AttachmentInfo(
            filename=clean_name,
            content_type=content_type,
            size_bytes=size_bytes,
            is_risky=True,
            severity="critical",
            risk_reason=f"Double-extension masquerade ('{prev_ext}{ext}') hiding a dangerous file type.",
        )
    if ext in _HIGH_RISK_EXTS:
        sev = "critical" if ext in {".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".hta", ".iso", ".js"} else "high"
        return AttachmentInfo(
            filename=clean_name,
            content_type=content_type,
            size_bytes=size_bytes,
            is_risky=True,
            severity=sev,
            risk_reason=f"Potentially dangerous attachment extension ('{ext}') commonly used for malware or credential forms.",
        )
    if ext in _RISKY_ATTACHMENT_EXTS:
        return AttachmentInfo(
            filename=clean_name,
            content_type=content_type,
            size_bytes=size_bytes,
            is_risky=True,
            severity="medium",
            risk_reason=f"Archive or active-format attachment ('{ext}') can conceal malicious payloads.",
        )
    return AttachmentInfo(
        filename=clean_name,
        content_type=content_type,
        size_bytes=size_bytes,
        is_risky=False,
        severity="low",
        risk_reason="",
    )


def _check_display_name_brand_spoof(display_name: str, from_domain: str) -> Optional[str]:
    if not display_name or not from_domain:
        return None
    disp_norm = re.sub(r"[^a-z0-9]", "", display_name.lower())
    for brand_raw, official_domains in KNOWN_BRANDS.items():
        brand = brand_raw.lower()
        if len(brand) >= 4 and brand in disp_norm:
            if not any(from_domain == od or from_domain.endswith("." + od) for od in official_domains):
                return f"Sender display name '{display_name}' claims '{brand_raw}' but email domain is '{from_domain}'."
    return None


def _build_header_indicators(
    from_display: str,
    from_email: str,
    from_domain: str,
    reply_to_domain: str,
    return_path_domain: str,
    auth_results: Dict[str, str],
    attachments: List[AttachmentInfo],
) -> Tuple[List[Indicator], int, bool, bool]:
    indicators: List[Indicator] = []
    risk = 0
    has_auth_fail = False
    has_critical = False

    # 1) SPF / DKIM / DMARC checks
    fail_items = [f"{k.upper()}={v}" for k, v in auth_results.items() if v in {"fail", "permerror"}]
    soft_items = [f"{k.upper()}={v}" for k, v in auth_results.items() if v == "softfail"]
    if fail_items:
        has_auth_fail = True
        dmarc_or_multi = auth_results.get("dmarc") == "fail" or len(fail_items) >= 2
        if dmarc_or_multi:
            has_critical = True
            risk += 55
            sev = "critical"
        else:
            risk += 35
            sev = "high"
        indicators.append(
            Indicator(
                category="email_auth",
                severity=sev,
                title="Email authentication failed (SPF/DKIM/DMARC)",
                detail="Mail server authentication checks failed, indicating possible sender spoofing.",
                evidence=fail_items,
            )
        )
    elif soft_items:
        has_auth_fail = True
        risk += 20
        indicators.append(
            Indicator(
                category="email_auth",
                severity="medium",
                title="Soft email authentication failure",
                detail="Sender server was not firmly authorized by the domain's policy.",
                evidence=soft_items,
            )
        )

    # 2) Display-name brand spoofing
    spoof_msg = _check_display_name_brand_spoof(from_display, from_domain)
    if spoof_msg:
        has_critical = True
        risk += 50
        indicators.append(
            Indicator(
                category="header_spoofing",
                severity="critical",
                title="Sender display-name brand impersonation",
                detail=spoof_msg,
                evidence=[f"{from_display} <{from_email}>"],
            )
        )

    # 3) From vs Reply-To domain mismatch
    if from_domain and reply_to_domain and from_domain != reply_to_domain:
        risk += 28
        indicators.append(
            Indicator(
                category="header_spoofing",
                severity="high",
                title="Reply-To domain differs from From domain",
                detail=f"Replies are redirected to '{reply_to_domain}' instead of sender domain '{from_domain}'.",
                evidence=[f"From: {from_domain}", f"Reply-To: {reply_to_domain}"],
            )
        )

    # 4) From vs Return-Path domain mismatch (lower severity on its own since ESPs legitimately differ)
    if from_domain and return_path_domain and from_domain != return_path_domain:
        risk += 12 if not has_auth_fail else 25
        indicators.append(
            Indicator(
                category="header_spoofing",
                severity="medium" if has_auth_fail else "low",
                title="Return-Path domain differs from From domain",
                detail=f"Bounce/envelope domain is '{return_path_domain}' vs visible sender '{from_domain}'.",
                evidence=[f"From: {from_domain}", f"Return-Path: {return_path_domain}"],
            )
        )

    # 5) Risky attachments
    risky_atts = [a for a in attachments if a.is_risky]
    if risky_atts:
        top_sev = "low"
        sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        for a in risky_atts:
            if sev_rank[a.severity] < sev_rank[top_sev]:
                top_sev = a.severity
        if top_sev == "critical":
            has_critical = True
            risk += 55
        elif top_sev == "high":
            risk += 35
        else:
            risk += 18
        indicators.append(
            Indicator(
                category="attachment",
                severity=top_sev,
                title=f"Risky attachment metadata detected ({len(risky_atts)})",
                detail=risky_atts[0].risk_reason,
                evidence=[a.filename for a in risky_atts[:4]],
            )
        )

    return indicators, min(100, risk), has_auth_fail, has_critical


def _extract_from_message(msg: EmailMessage, filename: str) -> ParsedEmail:
    subject = str(msg.get("Subject", "") or "").strip()
    from_hdr = str(msg.get("From", "") or "").strip()
    to_hdr = str(msg.get("To", "") or "").strip()
    date_hdr = str(msg.get("Date", "") or "").strip()
    reply_to_hdr = str(msg.get("Reply-To", "") or "").strip()
    return_path_hdr = str(msg.get("Return-Path", "") or "").strip()

    from_display, from_email, from_domain = _domain_from_addr(from_hdr)
    _, _, reply_to_domain = _domain_from_addr(reply_to_hdr)
    _, _, return_path_domain = _domain_from_addr(return_path_hdr)
    auth_results = _extract_auth_results(msg)

    plain_parts: List[str] = []
    html_parts: List[str] = []
    attachments: List[AttachmentInfo] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            disp = str(part.get_content_disposition() or "").lower()
            ctype = str(part.get_content_type() or "application/octet-stream").lower()
            fname = part.get_filename()
            if fname or disp == "attachment":
                if len(attachments) < _MAX_ATTACHMENTS:
                    payload = part.get_payload(decode=True) or b""
                    attachments.append(_inspect_attachment(fname or "unnamed", ctype, len(payload)))
                continue
            try:
                content = part.get_content()
            except Exception:
                raw = part.get_payload(decode=True) or b""
                content = raw.decode("utf-8", errors="replace")
            if not isinstance(content, str):
                continue
            if ctype == "text/plain":
                plain_parts.append(content)
            elif ctype == "text/html":
                html_parts.append(content)
    else:
        ctype = str(msg.get_content_type() or "text/plain").lower()
        try:
            content = msg.get_content()
        except Exception:
            raw = msg.get_payload(decode=True) or b""
            content = raw.decode("utf-8", errors="replace")
        if isinstance(content, str):
            if ctype == "text/html":
                html_parts.append(content)
            else:
                plain_parts.append(content)

    body_text = "\n\n".join(p.strip() for p in plain_parts if p.strip())
    body_html = "\n".join(h.strip() for h in html_parts if h.strip())

    # Prefer plain text for ML classification; fall back to HTML (cleaned downstream).
    analysis_text = body_text if body_text else body_html
    # Scan BOTH plain and HTML for URLs so hidden <a href> mismatches in multipart Gmail messages are caught.
    url_scan_text = "\n".join(part for part in (subject, body_text, body_html) if part)

    header_indicators, header_risk_score, has_auth_fail, has_critical = _build_header_indicators(
        from_display=from_display,
        from_email=from_email,
        from_domain=from_domain,
        reply_to_domain=reply_to_domain,
        return_path_domain=return_path_domain,
        auth_results=auth_results,
        attachments=attachments,
    )

    return ParsedEmail(
        filename=filename,
        subject=subject,
        from_header=from_hdr,
        from_display=from_display,
        from_email=from_email,
        from_domain=from_domain,
        to_header=to_hdr,
        date_header=date_hdr,
        reply_to_header=reply_to_hdr,
        reply_to_domain=reply_to_domain,
        return_path_header=return_path_hdr,
        return_path_domain=return_path_domain,
        auth_results=auth_results,
        body_text=body_text,
        body_html=body_html,
        analysis_text=analysis_text,
        url_scan_text=url_scan_text,
        attachments=attachments,
        header_indicators=header_indicators,
        header_risk_score=header_risk_score,
        has_auth_failure=has_auth_fail,
        has_critical_header_risk=has_critical,
    )


def parse_eml_bytes(data: bytes, filename: str = "message.eml") -> ParsedEmail:
    """Parse raw .eml or Gmail 'Show original' bytes safely into a ParsedEmail."""
    msg = BytesParser(policy=policy.default).parsebytes(data or b"")
    return _extract_from_message(msg, filename=filename)


def parse_raw_email_text(text: str, filename: str = "pasted_original.eml") -> ParsedEmail:
    """Parse pasted raw RFC 5322 Gmail 'Show original' text."""
    msg = Parser(policy=policy.default).parsestr(text or "")
    return _extract_from_message(msg, filename=filename)


def parse_mbox_bytes(data: bytes, filename: str = "export.mbox", max_messages: int = 200) -> List[ParsedEmail]:
    """Parse a Google Takeout .mbox archive into a list of ParsedEmail objects."""
    if len(data) > _MAX_MBOX_BYTES:
        raise ValueError(f"MBOX archive exceeds maximum supported size ({_MAX_MBOX_BYTES // (1024 * 1024)} MB).")

    tmp_path = None
    parsed: List[ParsedEmail] = []
    try:
        with tempfile.NamedTemporaryFile(suffix=".mbox", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        mbox = mailbox.mbox(tmp_path)
        try:
            for idx, raw_msg in enumerate(mbox):
                if idx >= max_messages:
                    break
                msg_bytes = raw_msg.as_bytes()
                parsed.append(parse_eml_bytes(msg_bytes, filename=f"{filename}#{idx + 1}"))
        finally:
            mbox.close()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                Path(tmp_path).unlink()
            except OSError:
                pass
    return parsed
