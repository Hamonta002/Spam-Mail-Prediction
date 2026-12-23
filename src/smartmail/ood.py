"""Gibberish, low-information, and Out-of-Distribution (OOD) detection.

Trained on in-distribution email text to learn:
1. A Laplace-smoothed character bigram language model log-likelihood distribution.
2. In-distribution vocabulary coverage (from legitimate & spam training emails).
3. Calibrated percentile thresholds so legitimate unseen-domain emails pass while
   gibberish, keyboard mashes, placeholder text, non-Latin scripts, symbol dumps,
   and ultra-short messages are reliably routed to "uncertain".
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
import re
from typing import Dict, Iterable, List, Set

import numpy as np

# Character alphabet for smoothed English bigram LM.
_ALPHABET = "abcdefghijklmnopqrstuvwxyz "
_CHAR_TO_IDX = {ch: i for i, ch in enumerate(_ALPHABET)}
_ALPHA_SIZE = len(_ALPHABET)

_VOWELS = set("aeiouy")
_ALPHA_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_SENTINEL_RE = re.compile(r"__(?:URL|EMAIL|PHONE|MONEY|NUM)__")
_URL_STRIP_RE = re.compile(r"(?i)\b(?:h(?:tt|xx)ps?://|www\.)\S+")

# Standard QWERTY rows for keyboard-mash detection.
_KB_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890"]
_KB_ADJ_PAIRS: Set[str] = set()
for _row in _KB_ROWS:
    for _i in range(len(_row) - 1):
        _KB_ADJ_PAIRS.add(_row[_i : _i + 2])
        _KB_ADJ_PAIRS.add(_row[_i + 1] + _row[_i])

_PLACEHOLDER_WORDS = {
    "lorem", "ipsum", "dolor", "sit", "amet", "consectetur",
    "adipiscing", "elit", "sed", "eiusmod", "tempor", "incididunt",
    "labore", "dolore", "magna", "aliqua", "ut", "enim", "ad", "minim",
    "veniam", "quis", "nostrud", "exercitation", "ullamco", "laboris",
    "perspiciatis", "unde", "omnis", "iste", "natus", "voluptatem",
    "accusantium", "doloremque", "laudantium", "totam", "rem", "aperiam",
    "aliquip", "commodo", "consequat", "duis", "aute", "irure",
}


@dataclass
class OODReport:
    """Structured output of gibberish / OOD / input-quality assessment."""

    is_ood: bool
    is_gibberish: bool
    is_too_short: bool
    is_non_english_script: bool
    is_placeholder: bool
    ood_score: float  # 0.0 (definitely in-distribution) -> 1.0 (strongly OOD)
    avg_bigram_logp: float
    vocab_coverage: float
    alpha_word_count: int
    char_count: int
    vowel_ratio: float
    max_consonant_run: int
    keyboard_mash_ratio: float
    non_latin_ratio: float
    tfidf_known_terms: int
    reasons: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


class OODDetector:
    """Lightweight statistical gibberish & out-of-distribution detector."""

    def __init__(
        self,
        bigram_alpha: float = 1.0,
        min_alpha_words: int = 3,
        min_chars: int = 12,
    ) -> None:
        self.bigram_alpha = bigram_alpha
        self.min_alpha_words = min_alpha_words
        self.min_chars = min_chars

        self.log_probs_: np.ndarray | None = None
        self.vocab_: Set[str] = set()
        self.bigram_threshold_: float = -3.35
        self.bigram_warn_threshold_: float = -3.05
        self.train_bigram_mean_: float = -2.45
        self.train_bigram_std_: float = 0.25

    @staticmethod
    def _clean_for_lm(text: str) -> str:
        t = _URL_STRIP_RE.sub(" ", text or "")
        t = _SENTINEL_RE.sub(" ", t)
        t = t.lower()
        t = re.sub(r"[^a-z]+", " ", t)
        return re.sub(r"\s+", " ", t).strip()

    def _bigram_avg_logp(self, text: str) -> float:
        assert self.log_probs_ is not None
        cleaned = f" {self._clean_for_lm(text)} "
        if len(cleaned) < 4:
            return -5.0
        total = 0.0
        count = 0
        for a, b in zip(cleaned[:-1], cleaned[1:]):
            ia = _CHAR_TO_IDX.get(a)
            ib = _CHAR_TO_IDX.get(b)
            if ia is not None and ib is not None:
                total += float(self.log_probs_[ia, ib])
                count += 1
        return total / count if count > 0 else -5.0

    def fit(self, texts: Iterable[str], max_vocab: int = 60_000) -> "OODDetector":
        """Fit character bigram LM and word vocabulary on training email texts."""
        counts = np.full((_ALPHA_SIZE, _ALPHA_SIZE), self.bigram_alpha, dtype=np.float64)
        word_counts: Counter[str] = Counter()
        lm_samples: List[str] = []

        for idx, raw in enumerate(texts):
            if not raw:
                continue
            cleaned = self._clean_for_lm(raw)
            if len(cleaned) < 10:
                continue
            # Use up to 1500 chars per email for fast fitting.
            clipped = f" {cleaned[:1500]} "
            for a, b in zip(clipped[:-1], clipped[1:]):
                ia = _CHAR_TO_IDX.get(a)
                ib = _CHAR_TO_IDX.get(b)
                if ia is not None and ib is not None:
                    counts[ia, ib] += 1.0
            for w in cleaned.split():
                if len(w) >= 2 and not (len(w) >= 3 and len(set(w)) == 1):
                    word_counts[w] += 1
            if idx < 15_000:
                lm_samples.append(cleaned[:1000])

        row_sums = counts.sum(axis=1, keepdims=True)
        self.log_probs_ = np.log(counts / row_sums)
        self.vocab_ = {w for w, c in word_counts.most_common(max_vocab) if c >= 2}

        # Calibrate bigram log-prob thresholds on actual training texts.
        scores = np.array([self._bigram_avg_logp(s) for s in lm_samples if len(s) >= 25], dtype=np.float64)
        if len(scores) >= 50:
            self.train_bigram_mean_ = float(np.mean(scores))
            self.train_bigram_std_ = float(max(0.08, np.std(scores)))
            # Hard rejection sits slightly below 0.5th percentile so real diverse emails aren't rejected.
            p05 = float(np.percentile(scores, 0.5))
            p2 = float(np.percentile(scores, 2.0))
            self.bigram_threshold_ = min(p05 - 0.15, -3.10)
            self.bigram_warn_threshold_ = min(p2 - 0.05, -2.85)
        return self

    def assess(
        self,
        raw_text: str,
        normalized_text: str,
        tfidf_known_terms: int = 0,
        has_high_risk_url: bool = False,
    ) -> OODReport:
        """Assess whether a message is gibberish, too short, non-English, or OOD."""
        raw = (raw_text or "").strip()
        norm = (normalized_text or "").strip()
        reasons: List[str] = []
        flags: List[str] = []

        # Strip URLs/sentinels when judging linguistic naturalness so phishing links don't disguise gibberish.
        raw_no_url = _URL_STRIP_RE.sub(" ", raw).strip()
        norm_no_sentinels = _SENTINEL_RE.sub(" ", norm).strip()
        char_count = len(raw)

        # Case 1: Empty / whitespace-only.
        if char_count == 0:
            return OODReport(
                is_ood=True, is_gibberish=False, is_too_short=True,
                is_non_english_script=False, is_placeholder=False,
                ood_score=1.0, avg_bigram_logp=-5.0, vocab_coverage=0.0,
                alpha_word_count=0, char_count=0, vowel_ratio=0.0,
                max_consonant_run=0, keyboard_mash_ratio=0.0, non_latin_ratio=0.0,
                tfidf_known_terms=0,
                reasons=["Empty or whitespace-only input."],
                flags=["empty_input"],
            )

        # Check script distribution (letters only, ignoring digits/punctuation/emojis).
        letters = [ch for ch in raw_no_url if ch.isalpha()]
        non_latin_letters = [ch for ch in letters if ord(ch) > 0x024F]
        non_latin_ratio = (len(non_latin_letters) / len(letters)) if letters else 0.0

        is_non_english = len(non_latin_letters) >= 4 and non_latin_ratio >= 0.35
        if is_non_english:
            flags.append("non_latin_script")
            reasons.append(
                f"Message contains predominantly non-Latin script ({non_latin_ratio:.0%} of letters); "
                "model was trained on English emails."
            )

        # Alphabetic tokens (from normalized text so legitimate de-leeted spam like "Fr3e m0n3y" is judged fairly).
        words = [w.lower() for w in _ALPHA_WORD_RE.findall(norm_no_sentinels)]
        alpha_word_count = len(words)

        # Case 2: No real words (only numbers, symbols, punctuation, or single chars).
        if len(letters) == 0 or (alpha_word_count == 0 and not has_high_risk_url):
            if not is_non_english:
                flags.append("no_alphabetic_words")
                reasons.append("Contains no recognizable alphabetic words (numbers, symbols, or single characters only).")
            return OODReport(
                is_ood=True, is_gibberish=not is_non_english, is_too_short=char_count < self.min_chars,
                is_non_english_script=is_non_english, is_placeholder=False,
                ood_score=0.98, avg_bigram_logp=-5.0, vocab_coverage=0.0,
                alpha_word_count=alpha_word_count, char_count=char_count, vowel_ratio=0.0,
                max_consonant_run=0, keyboard_mash_ratio=0.0, non_latin_ratio=non_latin_ratio,
                tfidf_known_terms=tfidf_known_terms,
                reasons=reasons, flags=flags,
            )

        # Linguistic / orthographic features on Latin text.
        latin_str = "".join(w for w in words)
        latin_len = len(latin_str)
        vowel_count = sum(1 for c in latin_str if c in _VOWELS)
        vowel_ratio = (vowel_count / latin_len) if latin_len > 0 else 0.0

        # Max consecutive consonant run within any single word.
        max_cons_run = 0
        for w in words:
            run = 0
            for ch in w:
                if ch in _VOWELS:
                    run = 0
                else:
                    run += 1
                    if run > max_cons_run:
                        max_cons_run = run

        # Keyboard-mash adjacent bigram ratio.
        pair_total = 0
        kb_hits = 0
        for w in words:
            if len(w) >= 4:
                for a, b in zip(w[:-1], w[1:]):
                    pair_total += 1
                    if (a + b) in _KB_ADJ_PAIRS:
                        kb_hits += 1
        keyboard_mash_ratio = (kb_hits / pair_total) if pair_total > 0 else 0.0

        # Repeated character / low-entropy repetition check MUST run on raw_no_url
        # BEFORE elongated-character collapsing turns "aaaaa" into "aa".
        raw_alpha_words = [w.lower() for w in _ALPHA_WORD_RE.findall(raw_no_url)]
        repeated_char_words = sum(
            1 for w in raw_alpha_words
            if len(w) >= 4 and (len(set(w)) <= 2 or len(set(w)) / len(w) <= 0.30)
        )
        repeated_word_ratio = (
            (repeated_char_words / len(raw_alpha_words)) if raw_alpha_words else 0.0
        )
        # Also catch runs of identical single-char words or collapsed repeats like "aaaaa bbbbb ccccc".
        single_char_repeat_words = sum(1 for w in raw_alpha_words if len(w) >= 4 and len(set(w)) == 1)
        all_same_char_gibberish = (
            len(raw_alpha_words) >= 2 and single_char_repeat_words / len(raw_alpha_words) >= 0.50
        )

        # Unique token diversity on longer messages.
        unique_ratio = (len(set(words)) / len(words)) if len(words) >= 6 else 1.0

        # Placeholder text (Lorem ipsum).
        placeholder_hits = sum(1 for w in words if w in _PLACEHOLDER_WORDS)
        is_placeholder = len(words) >= 4 and (placeholder_hits / len(words)) >= 0.45
        if is_placeholder:
            flags.append("placeholder_text")
            reasons.append("Text resembles Latin placeholder content (e.g., 'Lorem ipsum').")

        # Vocabulary coverage and character bigram log-likelihood.
        known_vocab_words = sum(1 for w in words if w in self.vocab_)
        vocab_coverage = (known_vocab_words / len(words)) if words else 0.0
        avg_bigram_logp = self._bigram_avg_logp(norm_no_sentinels) if self.log_probs_ is not None else -2.5

        # Short / low-context message check.
        # Allow through if there's a high-risk URL (e.g. phishing SMS: "Verify: http://bad.xyz")
        # or clear multi-word obfuscated spam lure.
        is_too_short = (
            (alpha_word_count < self.min_alpha_words or len(raw_no_url) < self.min_chars)
            and not has_high_risk_url
            and not is_non_english
        )
        if is_too_short:
            flags.append("insufficient_context")
            reasons.append(
                f"Message is very short ({alpha_word_count} word(s), {char_count} chars) — "
                "insufficient context for a reliable classification."
            )

        # Gibberish score accumulation (principled linguistic evidence, NOT word blacklists).
        gibberish_points = 0.0
        if not is_non_english and latin_len >= 8:
            if avg_bigram_logp < self.bigram_threshold_:
                gibberish_points += 0.55
                flags.append("low_language_likelihood")
                reasons.append(
                    f"Character patterns strongly deviate from English (bigram log-prob {avg_bigram_logp:.2f})."
                )
            elif avg_bigram_logp < self.bigram_warn_threshold_ and vocab_coverage < 0.35:
                gibberish_points += 0.35
                flags.append("unusual_char_patterns")
                reasons.append(
                    f"Unusual character transitions ({avg_bigram_logp:.2f}) with low vocabulary coverage ({vocab_coverage:.0%})."
                )

            if max_cons_run >= 6 and vocab_coverage < 0.5:
                gibberish_points += 0.40
                flags.append("long_consonant_run")
                reasons.append(f"Contains a long unnatural consonant sequence ({max_cons_run} consonants).")

            if (vowel_ratio < 0.14 or vowel_ratio > 0.78) and vocab_coverage < 0.45:
                gibberish_points += 0.40
                flags.append("abnormal_vowel_ratio")
                reasons.append(f"Abnormal vowel ratio ({vowel_ratio:.0%}) for natural English text.")

            if keyboard_mash_ratio >= 0.42 and vocab_coverage < 0.50:
                gibberish_points += 0.50
                flags.append("keyboard_mash")
                reasons.append(f"High adjacent-keyboard character pattern ({keyboard_mash_ratio:.0%}).")

            if all_same_char_gibberish or (repeated_word_ratio >= 0.50 and vocab_coverage < 0.60):
                gibberish_points += 0.55
                flags.append("repeated_characters")
                reasons.append("Most words consist of repetitive or low-entropy character sequences.")

            if len(words) >= 8 and unique_ratio <= 0.25 and vocab_coverage < 0.50:
                gibberish_points += 0.35
                flags.append("extreme_repetition")
                reasons.append("Message is heavily dominated by repeated tokens.")

        is_gibberish = gibberish_points >= 0.50

        # Zero / ultra-low TF-IDF feature energy (prevents the linear-intercept fallback bug!).
        low_tfidf_energy = False
        if tfidf_known_terms == 0 and not has_high_risk_url and not is_non_english:
            low_tfidf_energy = True
            flags.append("zero_known_features")
            reasons.append("No recognized model vocabulary features were matched in this input.")
        elif alpha_word_count >= 5 and vocab_coverage < 0.15 and not is_non_english:
            low_tfidf_energy = True
            flags.append("very_low_vocab_coverage")
            reasons.append(
                f"Only {vocab_coverage:.0%} of words appear in the training vocabulary (heavily out-of-distribution)."
            )

        # Combine into continuous [0, 1] OOD score.
        ood_score = 0.0
        if is_non_english:
            ood_score = max(ood_score, 0.90)
        if is_placeholder:
            ood_score = max(ood_score, 0.85)
        if is_too_short:
            ood_score = max(ood_score, 0.72)
        if low_tfidf_energy:
            ood_score = max(ood_score, 0.78)
        ood_score = max(ood_score, min(1.0, gibberish_points))

        # Soft English OOD signal (only nudges score, doesn't falsely reject legitimate unseen-domain emails).
        if not is_non_english and vocab_coverage < 0.40 and avg_bigram_logp < self.bigram_warn_threshold_:
            ood_score = max(ood_score, 0.55)

        is_ood = bool(
            is_gibberish
            or is_non_english
            or is_placeholder
            or is_too_short
            or low_tfidf_energy
        )

        # Deduplicate reasons cleanly.
        dedup_reasons = list(dict.fromkeys(reasons))
        dedup_flags = list(dict.fromkeys(flags))

        return OODReport(
            is_ood=is_ood,
            is_gibberish=is_gibberish,
            is_too_short=is_too_short,
            is_non_english_script=is_non_english,
            is_placeholder=is_placeholder,
            ood_score=round(float(ood_score), 4),
            avg_bigram_logp=round(float(avg_bigram_logp), 4),
            vocab_coverage=round(float(vocab_coverage), 4),
            alpha_word_count=alpha_word_count,
            char_count=char_count,
            vowel_ratio=round(float(vowel_ratio), 4),
            max_consonant_run=max_cons_run,
            keyboard_mash_ratio=round(float(keyboard_mash_ratio), 4),
            non_latin_ratio=round(float(non_latin_ratio), 4),
            tfidf_known_terms=tfidf_known_terms,
            reasons=dedup_reasons,
            flags=dedup_flags,
        )
