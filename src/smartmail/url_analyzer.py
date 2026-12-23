"""Safe static URL extraction and phishing link risk analysis.

Never performs network requests or visits extracted links. Defangs URLs
for safe display so users cannot accidentally click potentially malicious links.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ipaddress
import re
from typing import Dict, List, Set, Tuple
from urllib.parse import parse_qs, unquote, urlparse

# Extract explicit http(s)/hxxp(s)/www links, including defanged dots like [.] or (.).
_EXPLICIT_URL_RE = re.compile(
    r"(?i)\b(?:h(?:tt|xx)ps?://|www\.)(?:\[\.\]|\(\.\)|[^\s<>\"'\)\]])+",
)

# Extract bare domains that carry a path or a commonly abused/major TLD.
_BARE_DOMAIN_RE = re.compile(
    r"(?i)(?<![@\w/.\-])((?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?(?:\.|\[\.\]|\(\.\))){1,5}"
    r"(?:com|net|org|edu|gov|io|co|uk|us|ca|de|fr|ru|cn|info|biz|"
    r"xyz|top|click|tk|ml|ga|cf|gq|zip|mov|icu|work|support|buzz|rest|loan|cam|sbs|"
    r"shop|online|site|club|live|pro|vip|link|cfd|cyou|monster|quest|beauty|hair)"
    r"(?::\d{2,5})?(?:/[^\s<>\"'\)\]]*)?)"
)

# HTML <a href="...">text</a> extractor for deceptive link text detection.
_ANCHOR_RE = re.compile(
    r"""<a\s+[^>]*?href\s*=\s*["']([^"']+)["'][^>]*>(.*?)</a>""",
    re.IGNORECASE | re.DOTALL,
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")

_TRAILING_PUNCT = ".,;:!?'\">)}]"

URL_SHORTENERS: Set[str] = {
    "bit.ly", "tinyurl.com", "t.co", "ow.ly", "rb.gy", "is.gd", "buff.ly",
    "cutt.ly", "shorturl.at", "tiny.cc", "goo.gl", "rebrand.ly", "bl.ink",
    "lnkd.in", "bit.do", "s.id", "v.gd", "t.ly", "clck.ru", "adf.ly",
}

SUSPICIOUS_TLDS: Set[str] = {
    "xyz", "top", "click", "tk", "ml", "ga", "cf", "gq", "zip", "mov", "icu",
    "work", "support", "buzz", "rest", "loan", "cam", "sbs", "cfd", "cyou",
    "monster", "quest", "beauty", "hair", "fit", "surf", "uno", "bid", "win",
    "stream", "gdn", "mom", "xin", "kim", "country", "download", "racing",
}

# Brand name -> official registrable domains (for spoofing & typosquatting detection).
KNOWN_BRANDS: Dict[str, Set[str]] = {
    "paypal": {"paypal.com", "paypalobjects.com"},
    "microsoft": {"microsoft.com", "live.com", "outlook.com", "office.com", "microsoftonline.com", "sharepoint.com"},
    "apple": {"apple.com", "icloud.com"},
    "google": {"google.com", "googleapis.com", "accounts.google.com", "gmail.com", "google.co.uk"},
    "amazon": {"amazon.com", "amazon.co.uk", "amazon.de", "amazon.ca", "aws.amazon.com"},
    "netflix": {"netflix.com"},
    "meta": {"meta.com", "facebook.com", "instagram.com", "whatsapp.com"},
    "facebook": {"facebook.com", "fb.com"},
    "chase": {"chase.com"},
    "bankofamerica": {"bankofamerica.com", "bofa.com"},
    "wellsfargo": {"wellsfargo.com"},
    "citibank": {"citi.com", "citibank.com"},
    "dhl": {"dhl.com"},
    "fedex": {"fedex.com"},
    "ups": {"ups.com"},
    "usps": {"usps.com"},
    "stripe": {"stripe.com"},
    "coinbase": {"coinbase.com"},
    "binance": {"binance.com"},
    "github": {"github.com", "githubusercontent.com"},
    "linkedin": {"linkedin.com"},
    "dropbox": {"dropbox.com"},
    "adobe": {"adobe.com"},
    "docuSign": {"docusign.com", "docusign.net"},
    "irs": {"irs.gov"},
    "hsbc": {"hsbc.com", "hsbc.co.uk"},
    "barclays": {"barclays.co.uk", "barclays.com"},
}

_BRAND_DELEET_MAP = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b"})
_BRAND_ALT_1_MAP = str.maketrans({"1": "i"})

_SUSPICIOUS_PATH_KEYWORDS = (
    "login", "signin", "sign-in", "log-in", "verify", "verification", "validate",
    "confirm", "account", "suspend", "locked", "unlock", "secure", "security",
    "password", "reset", "update", "billing", "invoice", "payment", "refund",
    "wallet", "kyc", "otp", "auth", "authenticate", "credential", "webscr",
    "banking", "claim", "prize", "giftcard", "recover",
)

_DANGEROUS_EXTENSIONS = (
    ".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jse", ".msi",
    ".apk", ".iso", ".img", ".hta", ".jar", ".zip", ".rar", ".7z", ".docm", ".xlsm",
)

_REDIRECT_PARAMS = {"redirect", "redirect_uri", "redirect_url", "next", "url", "target", "goto", "return", "return_to", "dest", "continue"}

_MULTI_PART_TLDS = {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "co.in", "com.bd", "ac.bd", "co.jp", "com.br", "co.za"}


@dataclass
class URLFinding:
    """Risk assessment for a single extracted URL."""

    original: str
    normalized: str
    defanged: str
    scheme: str
    host: str
    registrable_domain: str
    risk_score: int
    risk_level: str
    flags: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    display_text_mismatch: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class URLAnalysisSummary:
    """Aggregated link inspection result across an entire message."""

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
    findings: List[URLFinding] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "url_count": self.url_count,
            "max_risk_score": self.max_risk_score,
            "overall_risk_level": self.overall_risk_level,
            "high_risk_count": self.high_risk_count,
            "has_ip_url": self.has_ip_url,
            "has_shortener": self.has_shortener,
            "has_suspicious_tld": self.has_suspicious_tld,
            "has_brand_spoof": self.has_brand_spoof,
            "has_punycode": self.has_punycode,
            "has_display_mismatch": self.has_display_mismatch,
            "findings": [f.to_dict() for f in self.findings],
        }


def defang_url(url: str) -> str:
    """Defang URL so users cannot accidentally click it in UI/logs."""
    out = re.sub(r"(?i)^https://", "hxxps://", url)
    out = re.sub(r"(?i)^http://", "hxxp://", out)
    # Defang only the first dot before path to stay readable.
    parts = out.split("/", 3)
    if len(parts) >= 3 and "://" in out:
        parts[2] = parts[2].replace(".", "[.]")
        return "/".join(parts)
    return out.replace(".", "[.]", 2)


def _normalize_raw_url(raw: str) -> str:
    u = raw.strip().rstrip(_TRAILING_PUNCT)
    u = re.sub(r"(?i)^hxxps://", "https://", u)
    u = re.sub(r"(?i)^hxxp://", "http://", u)
    u = re.sub(r"\[\.\]|\(\.\)", ".", u)
    if not re.match(r"(?i)^https?://", u):
        u = "http://" + u
    return u


def _registrable_domain(host: str) -> str:
    host_l = host.lower().strip(".")
    if not host_l or _is_ip_address(host_l):
        return host_l
    labels = host_l.split(".")
    if len(labels) <= 2:
        return host_l
    last_two = ".".join(labels[-2:])
    if last_two in _MULTI_PART_TLDS and len(labels) >= 3:
        return ".".join(labels[-3:])
    return last_two


def _is_ip_address(host: str) -> bool:
    cleaned = host.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        pass
    # Catch obfuscated decimal/hex IPv4 like http://3232235521 or http://0xc0.0xa8.0x01.0x01
    if re.fullmatch(r"0x[0-9a-f]+|\d{8,10}", cleaned, flags=re.I):
        return True
    if re.fullmatch(r"(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+)){3}", cleaned, flags=re.I):
        return True
    return False


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _check_brand_spoofing(host: str, reg_domain: str, full_path: str) -> Tuple[bool, str | None]:
    """Detect brand impersonation via subdomain spoofing, leetspeak, or typosquatting."""
    host_l = host.lower()
    reg_l = reg_domain.lower()
    reg_stem = reg_l.split(".")[0] if reg_l else ""
    # Replace common multi-char visual confusable "rn" -> "m", "vv" -> "w"
    visual_stem = reg_stem.replace("rn", "m").replace("vv", "w")
    deleet_l = visual_stem.translate(_BRAND_DELEET_MAP)
    deleet_i = visual_stem.translate(_BRAND_ALT_1_MAP).translate(_BRAND_DELEET_MAP)

    for brand_raw, official_domains in KNOWN_BRANDS.items():
        brand = brand_raw.lower()
        if any(reg_l == od or reg_l.endswith("." + od) for od in official_domains):
            continue

        # 1) Brand appears inside registrable domain (e.g. paypal-secure-login.xyz, verify-paypal.com).
        if len(brand) >= 4 and (brand in deleet_l or brand in deleet_i):
            return True, f"Domain imitates '{brand_raw}' but resolves to '{reg_domain}'."

        # 2) Brand appears in subdomain while registrable domain is unrelated (e.g. paypal.com.evil.xyz, dhl.com.foo.click).
        sub_part = host_l.replace(reg_l, "")
        if len(brand) >= 4 and brand in sub_part:
            return True, f"Subdomain references '{brand_raw}' while actual domain is '{reg_domain}'."
        if len(brand) == 3 and re.search(rf"(?<![a-z0-9]){re.escape(brand)}(?![a-z0-9])", sub_part):
            return True, f"Subdomain references '{brand_raw}' while actual domain is '{reg_domain}'."

        # 3) Visual typosquatting / edit distance 1-2 for longer brand names.
        if len(brand) >= 5:
            stem_tokens = re.split(r"[\-_]", deleet_l)
            stem_tokens_i = re.split(r"[\-_]", deleet_i)
            for tok in set(stem_tokens + stem_tokens_i):
                if not tok or tok == brand:
                    continue
                dist = _levenshtein(tok, brand)
                max_dist = 1 if len(brand) <= 6 else 2
                if 1 <= dist <= max_dist and abs(len(tok) - len(brand)) <= 1:
                    return True, f"Lookalike domain '{reg_domain}' resembles '{brand_raw}'."

    # 4) Brand named inside path paired with login/verify words on an unofficial host.
    path_l = full_path.lower()
    if any(k in path_l for k in ("login", "verify", "signin", "secure", "account", "password")):
        for brand_raw, official_domains in KNOWN_BRANDS.items():
            brand = brand_raw.lower()
            if len(brand) >= 5 and brand in path_l:
                if not any(reg_l == od or reg_l.endswith("." + od) for od in official_domains):
                    return True, f"URL path targets '{brand_raw}' on unofficial domain '{reg_domain}'."
    return False, None


def _has_mixed_script(host: str) -> bool:
    has_ascii = bool(re.search(r"[a-zA-Z]", host))
    has_non_ascii = any(ord(c) > 127 for c in host)
    return has_ascii and has_non_ascii


def _risk_level_from_score(score: int) -> str:
    if score >= 70:
        return "critical"
    if score >= 45:
        return "high"
    if score >= 20:
        return "medium"
    return "low"


def _safe_urlparse(url: str):
    """Parse URL safely without crashing on malformed IPv6 brackets or bad ports."""
    try:
        return urlparse(url)
    except ValueError:
        return None


def _safe_hostname(url: str) -> str:
    parsed = _safe_urlparse(url)
    if parsed is None:
        return ""
    try:
        return (parsed.hostname or "").lower()
    except ValueError:
        return ""


def _safe_port(parsed) -> int | None:
    if parsed is None:
        return None
    try:
        return parsed.port
    except ValueError:
        return None


def _extract_urls_and_mismatches(text: str) -> Tuple[List[str], Dict[str, str]]:
    """Extract unique URL strings and record HTML display-text -> href mismatches."""
    found: List[str] = []
    seen: Set[str] = set()
    mismatch_map: Dict[str, str] = {}

    # 1) HTML anchors first (captures deceptive link text).
    for href_raw, inner_html in _ANCHOR_RE.findall(text):
        href = href_raw.strip()
        if not re.match(r"(?i)^(?:https?|hxxps?)://|^www\.", href):
            continue
        href_norm = _normalize_raw_url(href)
        if href_norm not in seen:
            seen.add(href_norm)
            found.append(href)
        display_text = _TAG_STRIP_RE.sub("", inner_html).strip()
        disp_url_match = _EXPLICIT_URL_RE.search(display_text) or _BARE_DOMAIN_RE.search(display_text)
        if disp_url_match:
            disp_norm = _normalize_raw_url(disp_url_match.group(0))
            disp_reg = _registrable_domain(_safe_hostname(disp_norm))
            href_reg = _registrable_domain(_safe_hostname(href_norm))
            if disp_reg and href_reg and disp_reg != href_reg:
                mismatch_map[href_norm] = f"Link text displays '{disp_reg}' but points to '{href_reg}'."

    # 2) Explicit URLs.
    for m in _EXPLICIT_URL_RE.finditer(text):
        raw = m.group(0).rstrip(_TRAILING_PUNCT)
        norm = _normalize_raw_url(raw)
        if norm not in seen:
            seen.add(norm)
            found.append(raw)

    # 3) Bare domains (skip substrings already covered inside explicit URLs or email addresses).
    existing_hosts = {_safe_hostname(_normalize_raw_url(u)) for u in found}
    for m in _BARE_DOMAIN_RE.finditer(text):
        raw = m.group(1).rstrip(_TRAILING_PUNCT)
        # Skip common email-style matches or non-URL prose like "U.S.A" / "e.g." / "file.pro".
        norm = _normalize_raw_url(raw)
        host = _safe_hostname(norm)
        if not host or "." not in host:
            continue
        tld = host.rsplit(".", 1)[-1]
        # Avoid matching ordinary words/filenames like "document.doc" or "summary.info" without scheme/path
        if "/" not in raw and tld not in SUSPICIOUS_TLDS and not host.startswith("www.") and host not in URL_SHORTENERS:
            continue
        if host in existing_hosts or norm in seen:
            continue
        seen.add(norm)
        found.append(raw)

    return found, mismatch_map


def analyze_single_url(raw_url: str, mismatch_note: str | None = None) -> URLFinding:
    """Assess phishing/malware risk of a single URL string statically."""
    norm = _normalize_raw_url(raw_url)
    parsed = _safe_urlparse(norm)
    if parsed is None:
        return URLFinding(
            original=raw_url,
            normalized=norm,
            defanged=defang_url(norm),
            scheme="unknown",
            host="",
            registrable_domain="",
            risk_score=35,
            risk_level="medium",
            flags=["malformed_url"],
            reasons=["Malformed URL syntax (often seen in obfuscated or broken phishing links)."],
            display_text_mismatch=bool(mismatch_note),
        )
    scheme = (parsed.scheme or "http").lower()
    raw_host = _safe_hostname(norm)
    reg_domain = _registrable_domain(raw_host)
    full_path = unquote(parsed.path or "")
    query = unquote(parsed.query or "")
    combined_pq = f"{full_path}?{query}".lower()

    score = 0
    flags: List[str] = []
    reasons: List[str] = []

    if mismatch_note:
        score += 55
        flags.append("display_text_mismatch")
        reasons.append(mismatch_note)

    if "@" in parsed.netloc:
        score += 45
        flags.append("userinfo_at_trick")
        reasons.append("URL uses '@' in the authority section to disguise the real destination host.")

    if _is_ip_address(raw_host):
        score += 50
        flags.append("ip_address_host")
        reasons.append(f"Uses a raw IP address ('{raw_host}') instead of a registered domain name.")

    if "xn--" in raw_host.lower() or _has_mixed_script(raw_host):
        score += 45
        flags.append("punycode_or_homograph")
        reasons.append("Domain uses Punycode or mixed Unicode scripts (homograph spoofing risk).")

    spoofed, spoof_reason = _check_brand_spoofing(raw_host, reg_domain, combined_pq)
    if spoofed and spoof_reason:
        score += 50
        flags.append("brand_impersonation")
        reasons.append(spoof_reason)

    if reg_domain in URL_SHORTENERS:
        score += 30
        flags.append("url_shortener")
        reasons.append(f"Uses URL shortener '{reg_domain}' which hides the final destination.")

    tld = reg_domain.rsplit(".", 1)[-1].lower() if "." in reg_domain else ""
    if tld in SUSPICIOUS_TLDS:
        score += 28
        flags.append("suspicious_tld")
        reasons.append(f"Uses high-risk/commonly abused top-level domain '.{tld}'.")

    # Non-HTTPS check (only mild on its own; stronger when paired with login/verify terms or explicit http://).
    has_explicit_http = bool(re.match(r"(?i)^h(?:tt|xx)p://", raw_url.strip()))
    kw_hits = [kw for kw in _SUSPICIOUS_PATH_KEYWORDS if kw in combined_pq or kw in raw_host.lower()]
    if has_explicit_http and kw_hits:
        score += 25
        flags.append("insecure_http_with_auth_terms")
        reasons.append("Unencrypted HTTP link contains credential/account keywords.")
    elif has_explicit_http and _is_ip_address(raw_host):
        score += 10
    elif has_explicit_http:
        score += 10
        flags.append("insecure_http")
        reasons.append("Uses unencrypted HTTP instead of HTTPS.")

    if kw_hits:
        # Don't double-penalize harmless brand portals unless combined with other risk signals.
        base_kw_score = min(22, 8 * len(set(kw_hits)))
        if score == 0 and scheme == "https" and any(reg_domain in ods for ods in KNOWN_BRANDS.values()):
            base_kw_score = 0
        if base_kw_score > 0:
            score += base_kw_score
            flags.append("phishing_keywords")
            shown = ", ".join(sorted(set(kw_hits))[:4])
            reasons.append(f"Contains sensitive/phishing keywords in URL ({shown}).")

    if any(full_path.lower().endswith(ext) for ext in _DANGEROUS_EXTENSIONS):
        score += 45
        flags.append("dangerous_file_extension")
        reasons.append("Points directly to an executable, script, archive, or macro-enabled file.")

    # Excessive subdomains.
    labels = [lbl for lbl in raw_host.split(".") if lbl]
    if not _is_ip_address(raw_host) and len(labels) >= 5:
        score += 20
        flags.append("excessive_subdomains")
        reasons.append(f"Unusually deep subdomain chain ({len(labels)} labels).")

    # Suspicious non-standard port.
    port = _safe_port(parsed)
    if port and port not in (80, 443):
        score += 25
        flags.append("non_standard_port")
        reasons.append(f"Uses non-standard network port :{port}.")

    # Open redirect parameter pointing to external URL.
    qs = parse_qs(parsed.query)
    for k, vals in qs.items():
        if k.lower() in _REDIRECT_PARAMS:
            if any(re.search(r"https?://|www\.", unquote(v), re.I) for v in vals):
                score += 25
                flags.append("open_redirect")
                reasons.append(f"Contains redirect parameter '{k}' targeting another URL.")
                break

    # Excessive hyphens or digits in registrable domain stem.
    stem = reg_domain.split(".")[0] if reg_domain else ""
    if not _is_ip_address(raw_host) and stem:
        if stem.count("-") >= 3:
            score += 18
            flags.append("excessive_hyphens")
            reasons.append("Domain contains an unusual number of hyphens.")
        digit_ratio = sum(1 for c in stem if c.isdigit()) / max(1, len(stem))
        if len(stem) >= 6 and digit_ratio >= 0.35:
            score += 15
            flags.append("digit_heavy_domain")
            reasons.append("Domain name contains a high ratio of digits.")

    if len(norm) >= 120:
        score += 12
        flags.append("very_long_url")
        reasons.append(f"Unusually long URL ({len(norm)} characters).")

    score = min(100, score)
    level = _risk_level_from_score(score)

    return URLFinding(
        original=raw_url,
        normalized=norm,
        defanged=defang_url(norm),
        scheme=scheme,
        host=raw_host,
        registrable_domain=reg_domain,
        risk_score=score,
        risk_level=level,
        flags=flags,
        reasons=reasons,
        display_text_mismatch=bool(mismatch_note),
    )


def analyze_urls(text: str) -> URLAnalysisSummary:
    """Extract and statically analyze all URLs in an email message."""
    raw_urls, mismatch_map = _extract_urls_and_mismatches(text or "")
    findings: List[URLFinding] = []
    for raw in raw_urls[:25]:  # cap to prevent pathological inputs from stalling
        norm = _normalize_raw_url(raw)
        findings.append(analyze_single_url(raw, mismatch_note=mismatch_map.get(norm)))

    if not findings:
        return URLAnalysisSummary(
            url_count=0,
            max_risk_score=0,
            overall_risk_level="none",
            high_risk_count=0,
            has_ip_url=False,
            has_shortener=False,
            has_suspicious_tld=False,
            has_brand_spoof=False,
            has_punycode=False,
            has_display_mismatch=False,
            findings=[],
        )

    findings.sort(key=lambda f: f.risk_score, reverse=True)
    max_score = findings[0].risk_score
    high_risk_count = sum(1 for f in findings if f.risk_score >= 45)
    return URLAnalysisSummary(
        url_count=len(findings),
        max_risk_score=max_score,
        overall_risk_level=_risk_level_from_score(max_score),
        high_risk_count=high_risk_count,
        has_ip_url=any("ip_address_host" in f.flags for f in findings),
        has_shortener=any("url_shortener" in f.flags for f in findings),
        has_suspicious_tld=any("suspicious_tld" in f.flags for f in findings),
        has_brand_spoof=any("brand_impersonation" in f.flags for f in findings),
        has_punycode=any("punycode_or_homograph" in f.flags for f in findings),
        has_display_mismatch=any(f.display_text_mismatch for f in findings),
        findings=findings,
    )
