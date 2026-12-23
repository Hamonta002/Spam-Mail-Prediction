"""Email text cleaning, validation, obfuscation decoding, and normalization.

Design goals:
- Preserve raw text for URL extraction, character n-grams, and indicator checks.
- Build a canonicalized text view that exposes obfuscated spam/phishing tricks
  (zero-width characters, Cyrillic/Greek homoglyphs, leetspeak, spaced letters,
  dot/hyphen-separated words, elongated characters) while replacing URLs,
  emails, phones, currency amounts, and bare numbers with semantic tokens.
- Never crash on empty, binary-like, or huge inputs.
- Optionally integrate NLTK stopwords when installed, falling back cleanly to
  scikit-learn's English stopword list so deployments work fully offline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import html
import re
import unicodedata
from typing import List, Set, Tuple

# Maximum raw characters inspected to bound latency and memory on pathological inputs.
MAX_INPUT_CHARS = 50_000

# Zero-width, bidi override, and soft-hyphen characters commonly abused to break tokenizers.
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\uffa0]"
)

# Control characters except standard whitespace (\t, \n, \r).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# HTML script/style blocks and tags.
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]{1,500}>")
_WHITESPACE_RE = re.compile(r"\s+")

# Common Cyrillic and Greek homoglyphs mapped to Latin lookalikes (lowercase + uppercase).
_HOMOGLYPH_MAP = str.maketrans(
    {
        "а": "a", "А": "A", "α": "a", "Α": "A",
        "в": "b", "В": "B", "β": "b", "Β": "B",
        "с": "c", "С": "C", "ϲ": "c",
        "е": "e", "Е": "E", "ε": "e", "Ε": "E",
        "ё": "e", "Ё": "E",
        "ɡ": "g",
        "һ": "h", "Н": "H", "н": "h", "η": "h",
        "і": "i", "І": "I", "ї": "i", "ι": "i", "Ι": "I",
        "ј": "j", "Ј": "J",
        "к": "k", "К": "K", "κ": "k", "Κ": "K",
        "ӏ": "l", "І": "I",
        "м": "m", "М": "M", "μ": "m", "Μ": "M",
        "ո": "n", "Ν": "N",
        "о": "o", "О": "O", "ο": "o", "Ο": "O", "σ": "o", "0": "0",
        "р": "p", "Р": "P", "ρ": "p", "Ρ": "P",
        "ԛ": "q",
        "г": "r",
        "ѕ": "s", "Ѕ": "S",
        "т": "t", "Т": "T", "τ": "t", "Τ": "T",
        "у": "y", "У": "Y", "υ": "y", "Υ": "Y",
        "ѵ": "v", "ν": "v",
        "х": "x", "Х": "X", "χ": "x", "Χ": "X",
        "ｚ": "z",
    }
)

# Digit/symbol -> letter mapping used for de-leeting mixed alphanumeric tokens.
_LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "l",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "8": "b",
        "@": "a",
        "$": "s",
        "!": "i",
        "|": "l",
    }
)

# Secondary mapping for ambiguous '1' -> 'i' (e.g., c1ick -> click, w1n -> win).
_LEET_ALT_1_MAP = str.maketrans({"1": "i"})

# Small lexicon of high-value tokens where ambiguous '1'->'i' vs '1'->'l' resolves accurately.
_COMMON_WORDS_FOR_DELEET: Set[str] = {
    "free", "money", "click", "here", "now", "win", "winner", "prize", "cash",
    "claim", "urgent", "verify", "account", "login", "password", "bank", "paypal",
    "amazon", "microsoft", "apple", "google", "netflix", "chase", "wellsfargo",
    "secure", "security", "suspended", "locked", "expired", "update", "confirm",
    "billing", "payment", "invoice", "refund", "gift", "card", "credit", "loan",
    "offer", "deal", "bonus", "reward", "viagra", "cialis", "pharmacy", "pills",
    "crypto", "bitcoin", "invest", "profit", "wire", "transfer", "limited", "time",
    "immediately", "action", "required", "warning", "alert", "notice", "final",
    "hello", "dear", "customer", "user", "service", "support", "help", "reset",
    "code", "token", "link", "access", "sign", "signin", "wallet", "online",
    "message", "email", "mail", "text", "call", "reply", "unsubscribe", "stop",
    "cheap", "discount", "save", "million", "dollar", "dollars", "congratulations",
    "selected", "guaranteed", "risk", "earn", "income", "work", "home", "easy",
    "fast", "instant", "today", "hours", "only", "your", "this", "that", "with",
    "have", "will", "from", "please", "thank", "thanks", "meeting", "project",
    "report", "attached", "tomorrow", "friday", "team", "review",
}

# Patterns for semantic replacement (applied AFTER URL analysis sees raw URLs).
_DEFANG_HTTP_RE = re.compile(r"\bhxxps?://", re.IGNORECASE)
_DEFANG_DOT_RE = re.compile(r"\[\.\]|\(\.\)|\{.\}")
_URL_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)[^\s<>\"'\)\]]+",
)
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\-\s\(\)]{7,}\d)(?!\w)")
_MONEY_RE = re.compile(r"(?:[\$€£₹]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:usd|eur|gbp|bdt|inr|dollars?|pounds?|euros?)\b)", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d[\d,\.]*\b")

# Obfuscated separator words: f.r.e.e, v-i-a-g-r-a, p*a*y*p*a*l, u_r_g_e_n_t (3+ single letters).
_SEP_OBFUSCATED_RE = re.compile(
    r"(?<![a-zA-Z0-9])(?:[a-zA-Z][.\-_*+/|]){2,}[a-zA-Z](?![a-zA-Z0-9])"
)
# Spaced-out single letters: "c l i c k" or "f r e e" (4+ letters separated by spaces).
_SPACED_LETTERS_RE = re.compile(
    r"(?<![a-zA-Z])(?:[a-zA-Z]\s+){3,}[a-zA-Z](?![a-zA-Z])"
)
# Elongated letters: "freeeeee" -> "free" (3+ repeats reduced to 2).
_ELONGATED_RE = re.compile(r"([a-zA-Z])\1{2,}")

# Mixed alphanumeric/symbol token candidate for de-leeting: e.g. fr3e, m0n3y, c1ick, p@ypal, $ave.
_LEET_TOKEN_RE = re.compile(r"(?<![a-zA-Z0-9])[a-zA-Z0-9@$!|]{3,20}(?![a-zA-Z0-9])")


@dataclass
class CleanedEmail:
    """Structured result of cleaning and validating an email message."""

    raw_text: str
    subject: str
    body: str
    combined_raw: str
    plain_text: str
    normalized_text: str
    has_html: bool = False
    was_truncated: bool = False
    invisible_char_count: int = 0
    homoglyph_count: int = 0
    leet_replacements: List[Tuple[str, str]] = field(default_factory=list)
    spaced_obfuscations: List[str] = field(default_factory=list)
    separator_obfuscations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def get_stopwords() -> Set[str]:
    """Return English stopwords from NLTK if already downloaded locally, else sklearn."""
    try:
        from nltk.corpus import stopwords as nltk_sw

        return set(nltk_sw.words("english"))
    except Exception:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        return set(ENGLISH_STOP_WORDS)


def _count_homoglyphs(text: str) -> Tuple[str, int]:
    """Replace Cyrillic/Greek lookalikes ONLY when embedded near Latin text (or track count)."""
    if text.isascii():
        return text, 0
    has_latin = bool(re.search(r"[a-zA-Z]", text))
    if not has_latin:
        return text, 0

    count = 0
    out_chars: List[str] = []
    # Only count/replace homoglyphs inside tokens that mix Latin + non-Latin scripts.
    tokens = re.split(r"(\s+)", text)
    for tok in tokens:
        has_tok_latin = bool(re.search(r"[a-zA-Z]", tok))
        has_tok_cyr_grk = bool(re.search(r"[\u0370-\u03ff\u0400-\u04ff]", tok))
        if has_tok_latin and has_tok_cyr_grk:
            replaced = tok.translate(_HOMOGLYPH_MAP)
            diff = sum(1 for a, b in zip(tok, replaced) if a != b)
            count += diff
            out_chars.append(replaced)
        else:
            out_chars.append(tok)
    return "".join(out_chars), count


def _looks_like_leet_token(token: str) -> bool:
    """Return True if token mixes letters with typical leetspeak digits/symbols."""
    low = token.lower()
    if low.startswith(("http", "www", "__")):
        return False
    # Ignore normal ordinals like 1st, 2nd, 3rd, 4th, 24h, 2026, 365, mp3, v2.
    if re.fullmatch(r"\d+(?:st|nd|rd|th|am|pm|hr|hrs|h|m|s|ms|gb|mb|kb|px|k|x)?", low):
        return False
    if re.fullmatch(r"v\d+(?:\.\d+)?", low):
        return False
    if re.fullmatch(r"(?:mp3|mp4|h264|utf8|b2b|b2c|p2p|o365|m365|win10|win11)", low):
        return False
    has_alpha = any(c.isalpha() for c in low)
    has_leet_char = any(c in "0134578@$!|" for c in low)
    # Require >= 2 letters so strings like "1a" or "90s" aren't flagged.
    alpha_count = sum(1 for c in low if c.isalpha())
    return has_alpha and has_leet_char and alpha_count >= 2


def _deleet_token(token: str) -> str | None:
    """Attempt to decode a leetspeak token; return decoded word or None if unlikely."""
    if not _looks_like_leet_token(token):
        return None
    low = token.lower()
    cand_l = low.translate(_LEET_MAP)
    cand_i = low.translate(_LEET_ALT_1_MAP).translate(_LEET_MAP)

    # Prefer exact lexicon match.
    if cand_i in _COMMON_WORDS_FOR_DELEET:
        return cand_i
    if cand_l in _COMMON_WORDS_FOR_DELEET:
        return cand_l

    # Also decode general mixed tokens where a leet char sits between letters
    # (e.g., "fr3e", "m0n3y", "w0rk", "s3cure") without touching trailing version digits like "q3".
    if re.search(r"[a-z][0134578@$!|][a-z]", low) or re.search(r"[03457@$][a-z]{2,}", low):
        # Avoid decoding normal codes containing uppercase+digits like "A1B2C3" or "ID34X".
        alpha_chars = [c for c in low if c.isalpha()]
        if len(alpha_chars) >= 2 and cand_i.isalpha():
            # Heuristic: choose 'i' when replacing '1' yields a plausible vowel-bearing word.
            if "1" in low:
                vowels_i = sum(1 for c in cand_i if c in "aeiou")
                vowels_l = sum(1 for c in cand_l if c in "aeiou")
                return cand_i if vowels_i > vowels_l else cand_l
            return cand_l
    return None


def _deobfuscate_separators(text: str) -> Tuple[str, List[str]]:
    found: List[str] = []

    def _repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        collapsed = re.sub(r"[.\-_*+/|]", "", raw)
        # Skip legitimate abbreviations like "U.S.A." or "e.g." / "i.e." or "a.m." / "p.m."
        if collapsed.lower() in {"usa", "uk", "eu", "phd", "bsc", "msc", "eg", "ie", "am", "pm", "etc"}:
            return raw
        if len(collapsed) >= 3:
            found.append(f"{raw} -> {collapsed.lower()}")
            return f" {collapsed} "
        return raw

    return _SEP_OBFUSCATED_RE.sub(_repl, text), found


def _deobfuscate_spaced_letters(text: str) -> Tuple[str, List[str]]:
    found: List[str] = []

    def _repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        collapsed = re.sub(r"\s+", "", raw)
        # Skip sequences of all identical letters like "A A A A" (handled as repetition/gibberish)
        if len(set(collapsed.lower())) <= 1:
            return raw
        # Skip common spelled-out initials/abbreviations like "H T T P" only if not suspicious; keep if len >= 4
        if len(collapsed) >= 4:
            found.append(f"{raw.strip()} -> {collapsed.lower()}")
            return f" {collapsed} "
        return raw

    return _SPACED_LETTERS_RE.sub(_repl, text), found


def strip_html_preserving_text(text: str) -> Tuple[str, bool]:
    """Strip HTML tags cleanly while flagging whether HTML markup was present."""
    has_html = bool(re.search(r"<(?:a|div|p|br|table|tr|td|html|body|span|script|style|img|form)\b", text, re.I))
    if not has_html:
        return text, False
    cleaned = _SCRIPT_STYLE_RE.sub(" ", text)
    cleaned = re.sub(r"<br\s*/?>|</p>|</div>|</tr>|</li>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    return cleaned, True


def clean_and_validate_email(text: str | None, subject: str | None = None) -> CleanedEmail:
    """Clean, validate, and produce canonicalized representations of an email."""
    raw_body = "" if text is None else str(text)
    raw_subject = "" if subject is None else str(subject)
    warnings: List[str] = []

    was_truncated = False
    if len(raw_body) > MAX_INPUT_CHARS:
        raw_body = raw_body[:MAX_INPUT_CHARS]
        was_truncated = True
        warnings.append(f"Input body truncated to {MAX_INPUT_CHARS:,} characters.")
    if len(raw_subject) > 2_000:
        raw_subject = raw_subject[:2_000]
        was_truncated = True
        warnings.append("Input subject truncated to 2,000 characters.")

    combined_raw = (
        f"Subject: {raw_subject.strip()}\n\n{raw_body}"
        if raw_subject.strip()
        else raw_body
    )

    # Normalize Unicode compatibility forms (catches full-width/math-styled spam letters!).
    if combined_raw.isascii():
        working = combined_raw
        invisible_count = 0
    else:
        working = unicodedata.normalize("NFKC", combined_raw)
        invisible_count = len(_INVISIBLE_CHARS_RE.findall(working))
        if invisible_count > 0:
            working = _INVISIBLE_CHARS_RE.sub("", working)
            warnings.append(f"Removed {invisible_count} hidden/zero-width Unicode character(s).")

    # Strip control characters.
    working = _CONTROL_CHARS_RE.sub(" ", working)

    # Unescape HTML and strip markup for plain text.
    plain_text, has_html = strip_html_preserving_text(working)
    plain_text = _WHITESPACE_RE.sub(" ", plain_text).strip()

    # Check mixed-script homoglyph obfuscation BEFORE lowercasing.
    norm, homoglyph_count = _count_homoglyphs(plain_text)
    if homoglyph_count > 0:
        warnings.append(f"Normalized {homoglyph_count} mixed-script homoglyph character(s).")

    # Normalize defanged links slightly for sentinel detection (raw URL analyzer sees original).
    norm = _DEFANG_HTTP_RE.sub("http://", norm)
    norm = _DEFANG_DOT_RE.sub(".", norm)

    # Sentinelize structured entities before de-leeting so URLs/emails/phones don't get mangled.
    norm = _URL_RE.sub(" __URL__ ", norm)
    norm = _EMAIL_RE.sub(" __EMAIL__ ", norm)
    norm = _MONEY_RE.sub(" __MONEY__ ", norm)
    norm = _PHONE_RE.sub(" __PHONE__ ", norm)

    # De-obfuscate separator-split words (f.r.e.e, v-i-a-g-r-a) and spaced words (c l i c k).
    norm, sep_found = _deobfuscate_separators(norm)
    norm, spaced_found = _deobfuscate_spaced_letters(norm)

    # Lowercase and decode leetspeak tokens, preserving original sentinel tokens.
    leet_replacements: List[Tuple[str, str]] = []

    def _replace_leet(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("__") and tok.endswith("__"):
            return tok
        decoded = _deleet_token(tok)
        if decoded and decoded != tok.lower():
            leet_replacements.append((tok, decoded))
            return decoded
        return tok

    norm_lower_tokens: List[str] = []
    for part in re.split(r"(\s+)", norm):
        if not part or part.isspace():
            norm_lower_tokens.append(" ")
        elif part in {"__URL__", "__EMAIL__", "__MONEY__", "__PHONE__", "__NUM__"}:
            norm_lower_tokens.append(part)
        else:
            norm_lower_tokens.append(_LEET_TOKEN_RE.sub(_replace_leet, part).lower())
    norm = "".join(norm_lower_tokens)

    # Replace remaining bare numbers with __NUM__ sentinel.
    norm = _NUM_RE.sub(" __NUM__ ", norm)

    # Collapse elongated characters (e.g., "freeeeeee" -> "free", "hellooo" -> "hello").
    # Preserve sentinel underscores and avoid touching short runs.
    norm = _ELONGATED_RE.sub(r"\1\1", norm)

    # Final whitespace cleanup (keep sentinel uppercase tokens intact!).
    norm = _WHITESPACE_RE.sub(" ", norm).strip()

    # Restore exact sentinel casing just in case any regex lowered them.
    for s in ("url", "email", "money", "phone", "num"):
        norm = norm.replace(f"__{s}__", f"__{s.upper()}__")

    return CleanedEmail(
        raw_text=raw_body,
        subject=raw_subject.strip(),
        body=raw_body.strip(),
        combined_raw=combined_raw.strip(),
        plain_text=plain_text,
        normalized_text=norm,
        has_html=has_html,
        was_truncated=was_truncated,
        invisible_char_count=invisible_count,
        homoglyph_count=homoglyph_count,
        leet_replacements=leet_replacements,
        spaced_obfuscations=spaced_found,
        separator_obfuscations=sep_found,
        warnings=warnings,
    )


def normalize_for_model(text: str) -> str:
    """Fast wrapper returning only normalized text for sklearn Vectorizer / pipelines."""
    return clean_and_validate_email(text).normalized_text
