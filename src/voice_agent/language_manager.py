"""Session language manager: default Hindi, hysteresis, explicit/sustained switches."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Literal

from loguru import logger

ReplyLanguage = Literal["hi", "en"]
ObservedKind = Literal[
    "hi",
    "en",
    "mixed",
    "explicit_en",
    "explicit_hi",
    "unknown",
    "borrow_only",
]

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")

# Explicit switch phrases (user intent).
_EXPLICIT_EN = re.compile(
    r"(?i)\b("
    r"speak\s+english|in\s+english|english\s+please|talk\s+in\s+english|"
    r"switch\s+to\s+english|angrezi|angreji|english\s+mein|english\s+me"
    r")\b|अंग्रेजी\s*में|अंग्रेज़ी\s*में"
)
_EXPLICIT_HI = re.compile(
    r"(?i)\b("
    r"speak\s+hindi|in\s+hindi|hindi\s+please|talk\s+in\s+hindi|"
    r"switch\s+to\s+hindi|hindi\s+mein|hindi\s+me"
    r")\b|हिंदी\s*में|हिन्दी\s*में|हिंदी\s*बोलो|हिन्दी\s*बोलो"
)

# Strong roman-Hindi / Hindi function words (not scheme brands alone).
_HI_MARKERS = frozenset(
    {
        "hai",
        "hain",
        "mein",
        "main",
        "kya",
        "aap",
        "nahi",
        "nahin",
        "hoon",
        "hun",
        "raha",
        "rahi",
        "rahe",
        "kaun",
        "kyun",
        "namaste",
        "kripya",
        "chahiye",
        "chahte",
        "batao",
        "suno",
        "kuch",
        "mere",
        "aapko",
        "bahut",
        "theek",
        "accha",
        "dhanyavad",
        "shukriya",
        "rupaye",
        "hazar",
        "mahine",
        "saal",
    }
)

_EN_MARKERS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "will",
        "would",
        "could",
        "should",
        "can",
        "this",
        "that",
        "these",
        "those",
        "i",
        "you",
        "he",
        "she",
        "it",
        "we",
        "they",
        "my",
        "your",
        "of",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "about",
        "and",
        "but",
        "or",
        "because",
        "if",
        "when",
        "please",
        "thank",
        "thanks",
        "hello",
        "sorry",
        "what",
        "which",
        "who",
        "how",
        "where",
        "why",
        "want",
        "need",
        "tell",
        "know",
        "help",
    }
)

# Latin tokens that are borrowings / brands — do not count as English-intent alone.
_BORROW_OR_BRAND = frozenset(
    {
        "pm",
        "pmkisan",
        "kisan",
        "ayushman",
        "otp",
        "uan",
        "portal",
        "status",
        "scheme",
        "income",
        "limit",
        "benefit",
        "eligibility",
        "installment",
        "time",
        "check",
        "official",
        "faq",
        "aadhaar",
        "aadhar",
        "pan",
        "upi",
        "app",
        "sms",
        "ok",
        "okay",
        "yes",
        "no",
    }
)


@dataclass
class LanguageDecision:
    current_language: ReplyLanguage
    observed: ObservedKind
    action: Literal["hold", "switch_en", "switch_hi"]
    reason: str
    en_streak: int = 0
    hi_streak: int = 0


@dataclass
class LanguageManager:
    """Call-scoped reply language with hysteresis."""

    call_id: str = "-"
    current_language: ReplyLanguage = "hi"
    en_streak: int = 0
    hi_streak: int = 0
    last_reason: str = "init"
    _en_need: int = field(default=2, repr=False)
    _hi_need: int = field(default=1, repr=False)

    def __post_init__(self) -> None:
        default = os.getenv("LANG_DEFAULT", "hi").strip().lower() or "hi"
        self.current_language = "en" if default.startswith("en") else "hi"
        try:
            self._en_need = max(1, int(os.getenv("LANG_EN_STREAK", "2").strip() or "2"))
        except ValueError:
            self._en_need = 2
        try:
            self._hi_need = max(1, int(os.getenv("LANG_HI_STREAK", "1").strip() or "1"))
        except ValueError:
            self._hi_need = 1

    def observe_user_text(self, text: str) -> LanguageDecision:
        observed = classify_user_turn(text)
        prev = self.current_language
        action: Literal["hold", "switch_en", "switch_hi"] = "hold"
        reason = f"observed_{observed}"

        if observed == "explicit_en":
            self.current_language = "en"
            self.en_streak = 0
            self.hi_streak = 0
            action = "switch_en" if prev != "en" else "hold"
            reason = "explicit_en"
        elif observed == "explicit_hi":
            self.current_language = "hi"
            self.en_streak = 0
            self.hi_streak = 0
            action = "switch_hi" if prev != "hi" else "hold"
            reason = "explicit_hi"
        elif observed == "en":
            self.en_streak += 1
            self.hi_streak = 0
            if prev != "en" and self.en_streak >= self._en_need:
                self.current_language = "en"
                action = "switch_en"
                reason = f"sustained_en streak={self.en_streak}"
                self.en_streak = 0
            else:
                reason = f"en_streak={self.en_streak}/{self._en_need}"
        elif observed in ("hi", "mixed", "borrow_only"):
            # Mixed / borrow-only count as Hindi signals (do not advance EN streak).
            self.hi_streak += 1
            self.en_streak = 0
            if prev != "hi" and self.hi_streak >= self._hi_need:
                self.current_language = "hi"
                action = "switch_hi"
                reason = f"sustained_hi observed={observed} streak={self.hi_streak}"
                self.hi_streak = 0
            else:
                reason = f"hi_signal={observed} streak={self.hi_streak}/{self._hi_need}"
        else:
            # unknown: hold; mild decay of EN streak so one garbage turn doesn't lock EN path
            reason = "unknown_hold"

        self.last_reason = reason
        decision = LanguageDecision(
            current_language=self.current_language,
            observed=observed,
            action=action,
            reason=reason,
            en_streak=self.en_streak,
            hi_streak=self.hi_streak,
        )
        logger.info(
            "lang_manager call_id={} current={} observed={} action={} reason={}",
            self.call_id,
            decision.current_language,
            decision.observed,
            decision.action,
            decision.reason,
        )
        return decision


def _latin_tokens(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z]+", text or "")]


def classify_user_turn(text: str) -> ObservedKind:
    """Classify one user transcript for language switching (not TTS)."""
    raw = (text or "").strip()
    if not raw:
        return "unknown"
    if _EXPLICIT_EN.search(raw):
        return "explicit_en"
    if _EXPLICIT_HI.search(raw):
        return "explicit_hi"

    has_dev = bool(_DEVANAGARI_RE.search(raw))
    toks = _latin_tokens(raw)
    if has_dev and not toks:
        return "hi"
    if has_dev and toks:
        # Devanagari + any Latin → mixed (stay Hindi for session language).
        return "mixed"

    if not toks:
        return "unknown"

    hi_n = sum(1 for t in toks if t in _HI_MARKERS)
    en_n = sum(1 for t in toks if t in _EN_MARKERS)
    borrow_n = sum(1 for t in toks if t in _BORROW_OR_BRAND)
    content = [t for t in toks if t not in _BORROW_OR_BRAND]

    # Latin-only but only brands/loanwords → not an English switch signal.
    if borrow_n and not content:
        return "borrow_only"
    if borrow_n and en_n == 0 and hi_n == 0 and len(content) <= 1:
        return "borrow_only"

    if hi_n >= 2 or (hi_n >= 1 and hi_n >= en_n):
        if en_n >= 2 and en_n > hi_n:
            return "mixed"
        return "hi" if not has_dev else "mixed"

    if en_n >= 2 or (en_n >= 1 and len(toks) >= 3 and en_n > hi_n):
        return "en"
    if en_n >= 1 and hi_n == 0 and borrow_n < len(toks):
        # Short English ("I need help") 
        if len(toks) >= 2:
            return "en"
    if hi_n >= 1:
        return "mixed" if en_n else "hi"
    if borrow_n:
        return "borrow_only"
    return "unknown"


def reply_language_policy_blurb(lang: ReplyLanguage) -> str:
    if lang == "en":
        return (
            "REPLY_LANGUAGE: en. Reply in Latin English only. "
            "Do not use Devanagari. Stay in English until the user asks for Hindi."
        )
    return (
        "REPLY_LANGUAGE: hi. Reply in Devanagari Hindi only. "
        "Write borrowed English words in Devanagari too "
        "(टाइम, स्कीम, पीएम, इनकम, ओटीपी, पोर्टल, स्टेटस)—never Latin letters "
        "inside Hindi replies. Digits in Devanagari (२०००). "
        "Do not switch to English for loanwords or mixed user speech."
    )


# Spoken persona (English + Devanagari). Override via AGENT_NAME / AGENT_NAME_HI.
_DEFAULT_AGENT_NAME = "Patika"
_DEFAULT_AGENT_NAME_HI = "पतिका"


def agent_name() -> str:
    """English display name for the voice persona."""
    return os.getenv("AGENT_NAME", _DEFAULT_AGENT_NAME).strip() or _DEFAULT_AGENT_NAME


def agent_name_hi() -> str:
    """Hindi (Devanagari) display name for the voice persona."""
    return (
        os.getenv("AGENT_NAME_HI", _DEFAULT_AGENT_NAME_HI).strip()
        or _DEFAULT_AGENT_NAME_HI
    )


def _default_greeting_hi() -> str:
    return f"नमस्ते, मैं {agent_name_hi()} हूँ। आपका नाम क्या है?"


def _default_greeting_en() -> str:
    return f"Hello, I'm {agent_name()}. What's your name?"


def connect_greeting_phrase(
    lang: str,
    *,
    known_name: str | None = None,
    shared_names: list[str] | None = None,
) -> str:
    """Spoken open line for call start — greets and asks identity in REPLY_LANGUAGE.

    Aligns with policy identify: open name ask, confirm known primary, or
    disambiguate shared-phone names. Keep short for voice UX.
    """
    is_en = (lang or "hi").strip().lower().startswith("en")
    names = [str(n).strip() for n in (shared_names or []) if str(n).strip()]
    known = (known_name or "").strip() or None
    me = agent_name()
    me_hi = agent_name_hi()

    if len(names) >= 2:
        if is_en:
            joined = ", ".join(names[:-1]) + f", or {names[-1]}"
            return (
                f"Hello, I'm {me}. Which of these people is speaking — {joined}?"
            )
        joined = ", ".join(names[:-1]) + f", या {names[-1]}"
        return (
            f"नमस्ते, मैं {me_hi} हूँ। आप इनमें से कौन बोल रहे हैं — {joined}?"
        )

    if known:
        if is_en:
            return f"Hello, I'm {me}. Am I speaking with {known}?"
        return f"नमस्ते, मैं {me_hi} हूँ। क्या मैं {known} से बात कर रही हूँ?"

    if is_en:
        default_en = _default_greeting_en()
        return os.getenv("GREETING_PHRASE_EN", default_en).strip() or default_en
    default_hi = _default_greeting_hi()
    return os.getenv("GREETING_PHRASE_HI", default_hi).strip() or default_hi
