"""Normalise TTS input: Latin English or Devanagari Hindi only (no romanised Hindi)."""

from __future__ import annotations

import os
import re
from typing import Literal

from loguru import logger

NormalizeReason = Literal[
    "passthrough_devanagari",
    "passthrough_latin_english",
    "passthrough_empty",
    "to_devanagari",
    "stripped_tool_call",
    "disabled",
]

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[\u0900-\u097F]+|[^\s\w]", re.UNICODE)

# Groq/Llama sometimes streams tool markup into the visible reply text.
_TOOL_CALL_START_RE = re.compile(
    r"(?is)"
    r"(?:"
    r"<function\b|"
    r"</?tool_call\b|"
    r"<\|tool_call\b|"
    r"<\|plugin\b|"
    r"\[TOOL_CALL\b|"
    r"\blookup_f(?:aq)?\b|"
    r"\blookup_[A-Za-z_]+\b\s*[\{\(]"
    r")"
)

# High-frequency roman Hindi → Devanagari (casual spellings).
_HI_LEXICON: dict[str, str] = {
    "main": "मैं",
    "mein": "में",
    "mai": "मैं",
    "mere": "मेरे",
    "mera": "मेरा",
    "meri": "मेरी",
    "mujhe": "मुझे",
    "mujhse": "मुझसे",
    "aap": "आप",
    "aapko": "आपको",
    "aapka": "आपका",
    "aapki": "आपकी",
    "aapke": "आपके",
    "hum": "हम",
    "ham": "हम",
    "tum": "तुम",
    "yeh": "यह",
    "ye": "ये",
    "woh": "वह",
    "wo": "वो",
    "us": "उस",
    "un": "उन",
    "in": "इन",
    "ka": "का",
    "ki": "की",
    "ke": "के",
    "ko": "को",
    "se": "से",
    "par": "पर",
    "pe": "पे",
    "aur": "और",
    "ya": "या",
    "yaani": "यानी",
    "yani": "यानी",
    "toh": "तो",
    "bhi": "भी",
    "nahi": "नहीं",
    "nahin": "नहीं",
    "nai": "नहीं",
    "haan": "हाँ",
    "han": "हाँ",
    "kya": "क्या",
    "kaun": "कौन",
    "kab": "कब",
    "kahan": "कहाँ",
    "kyun": "क्यों",
    "kyuki": "क्योंकि",
    "kyunki": "क्योंकि",
    "agar": "अगर",
    "lekin": "लेकिन",
    "magar": "मगर",
    "bas": "बस",
    "ab": "अब",
    "phir": "फिर",
    "fir": "फिर",
    "bahut": "बहुत",
    "thoda": "थोड़ा",
    "zyada": "ज़्यादा",
    "jyada": "ज़्यादा",
    "hai": "है",
    "hain": "हैं",
    "ho": "हो",
    "hoon": "हूँ",
    "hun": "हूँ",
    "tha": "था",
    "thi": "थी",
    "raha": "रहा",
    "rahi": "रही",
    "rahe": "रहे",
    "kar": "कर",
    "karo": "करो",
    "karein": "करें",
    "kariye": "करिए",
    "kijiye": "कीजिए",
    "kiijiye": "कीजिए",
    "chahiye": "चाहिए",
    "chahte": "चाहते",
    "chahti": "चाहती",
    "chahta": "चाहता",
    "sakta": "सकता",
    "sakti": "सकती",
    "sakte": "सकते",
    "bata": "बता",
    "batao": "बताओ",
    "bataata": "बताता",
    "batata": "बताता",
    "batati": "बताती",
    "sun": "सुन",
    "sunno": "सुनो",
    "suno": "सुनो",
    "bol": "बोल",
    "kehna": "कहना",
    "jod": "जोड़",
    "deti": "देती",
    "deta": "देता",
    "dete": "देते",
    "dena": "देना",
    "lena": "लेना",
    "namaste": "नमस्ते",
    "yojana": "योजना",
    "yojna": "योजना",
    "kisaan": "किसान",
    "kisan": "किसान",
    "parivar": "परिवार",
    "parivaron": "परिवारों",
    "parivaar": "परिवार",
    "parivaaron": "परिवारों",
    "patra": "पात्र",
    "paatra": "पात्र",
    "rupaye": "रुपये",
    "rupaya": "रुपया",
    "hazar": "हजार",
    "hazaar": "हजार",
    "mahine": "महीने",
    "mahina": "महीना",
    "saal": "साल",
    "char": "चार",
    "chhe": "छह",
    "chhah": "छह",
    "do": "दो",
    "teen": "तीन",
    "ek": "एक",
    "vyakti": "व्यक्ति",
    "paas": "पास",
    "pm": "पीएम",
    "ayushman": "आयुष्मान",
    "ration": "राशन",
    "theek": "ठीक",
    "thik": "ठीक",
    "apna": "अपना",
    "apni": "अपनी",
    "apne": "अपने",
    "kuch": "कुछ",
    "har": "हर",
    "sab": "सब",
    "sabhi": "सभी",
    "kaise": "कैसे",
    "accha": "अच्छा",
    "acha": "अच्छा",
    "dhanyavad": "धन्यवाद",
    "shukriya": "शुक्रिया",
    "kripya": "कृपया",
    "kirpya": "कृपया",
    "second": "सेकंड",
}

# Stay Latin inside mixed utterances (true English).
_KEEP_LATIN: frozenset[str] = frozenset(
    {
        "please",
        "hold",
        "excuse",
        "me",
        "are",
        "you",
        "trying",
        "to",
        "speak",
        "something",
        "hello",
        "ok",
        "okay",
        "yes",
        "no",
        "thanks",
        "thank",
        "sorry",
        "the",
        "a",
        "an",
        "is",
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
        "he",
        "she",
        "it",
        "we",
        "they",
        "my",
        "your",
        "his",
        "her",
        "their",
        "our",
        "of",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "as",
        "and",
        "but",
        "or",
        "because",
        "if",
        "when",
        "while",
        "where",
        "how",
        "what",
        "which",
        "who",
    }
)

# English borrowings → Devanagari phonetics (Hindi-mode TTS).
_LOANWORD_LEXICON: dict[str, str] = {
    "time": "टाइम",
    "scheme": "स्कीम",
    "schemes": "स्कीम",
    "pm": "पीएम",
    "pmkisan": "पीएम किसान",
    "income": "इनकम",
    "otp": "ओटीपी",
    "portal": "पोर्टल",
    "status": "स्टेटस",
    "official": "आधिकारिक",
    "check": "चेक",
    "eligibility": "एलिजिबिलिटी",
    "eligible": "एलिजिबल",
    "installment": "किश्त",
    "installments": "किश्त",
    "benefit": "बेनिफिट",
    "benefits": "बेनिफिट",
    "limit": "लिमिट",
    "limits": "लिमिट",
    "farming": "फार्मिंग",
    "farmer": "फार्मर",
    "farmers": "किसान",
    "detail": "डिटेल",
    "details": "डिटेल",
    "verified": "वेरिफाइड",
    "exact": "एग्ज़ैक्ट",
    "rule": "रूल",
    "rules": "रूल",
    "please": "प्लीज़",
    "hold": "होल्ड",
    "hello": "हेलो",
    "ok": "ओके",
    "okay": "ओके",
    "yes": "येस",
    "no": "नो",
    "thanks": "थैंक्स",
    "thank": "थैंक",
    "sorry": "सॉरी",
    "faq": "एफएक्यू",
    "uan": "यूएएन",
    "aadhaar": "आधार",
    "aadhar": "आधार",
    "pan": "पैन",
    "upi": "यूपीआई",
    "app": "ऐप",
    "sms": "एसएमएस",
    "card": "कार्ड",
    "bank": "बैंक",
    "account": "अकाउंट",
    "number": "नंबर",
    "helpline": "हेल्पलाइन",
    "online": "ऑनलाइन",
    "website": "वेबसाइट",
    "login": "लॉगिन",
    "register": "रजिस्टर",
    "registration": "रजिस्ट्रेशन",
    "document": "डॉक्यूमेंट",
    "documents": "डॉक्यूमेंट",
    "family": "फैमिली",
    "year": "ईयर",
    "years": "ईयर्स",
    "month": "मंथ",
    "months": "मंथ्स",
    "rupees": "रुपये",
    "rupee": "रुपया",
    "rs": "रुपये",
    "for": "फॉर",
    "with": "विद",
    "from": "फ्रॉम",
    "about": "अबाउट",
    "per": "पर",
    "the": "द",
    "a": "ए",
    "an": "एन",
    "to": "टू",
    "of": "ऑफ",
    "in": "इन",
    "on": "ऑन",
    "and": "एंड",
    "or": "ऑर",
}

_HI_MARKERS: frozenset[str] = frozenset(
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
        "rupaye",
        "kaun",
        "kyun",
        "kyunki",
        "bahut",
        "thoda",
        "namaste",
        "kripya",
        "kijiye",
        "chahiye",
        "chahte",
        "batao",
        "suno",
        "sunno",
        "hazar",
        "hazaar",
        "mahine",
        "saal",
        "parivaron",
        "vyakti",
        "paas",
        "kehna",
        "jod",
        "accha",
        "theek",
        "dhanyavad",
        "shukriya",
        "kuch",
        "aapko",
        "mere",
        # Note: do NOT treat scheme brands (kisan/yojana/pm) as Hindi markers —
        # English FAQ lines often contain them and must stay Latin English.
    }
)

_EN_MARKERS: frozenset[str] = frozenset(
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
        "excuse",
        "trying",
        "speak",
        "something",
        "official",
        "portal",
        "check",
        "detail",
        "verified",
        "exact",
        "scheme",
        "rule",
        "eligibility",
        "income",
        "limit",
        "benefit",
        "prefer",
        "short",
        "answers",
        "farming",
    }
)


def normalize_enabled() -> bool:
    return os.getenv("TTS_NORMALIZE_ROMAN_HI", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _latin_tokens(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z]+", text or "")]


def looks_like_romanised_hindi(text: str) -> bool:
    """True when text's Latin portion looks like romanised Hindi."""
    if not (text or "").strip():
        return False
    toks = _latin_tokens(text)
    if not toks:
        return False
    hi = sum(1 for t in toks if t in _HI_MARKERS)
    en = sum(1 for t in toks if t in _EN_MARKERS)
    if hi >= 2:
        return True
    if hi >= 1 and hi >= en:
        return True
    if hi >= 1 and len(toks) >= 2 and any(t in _HI_MARKERS for t in toks):
        return True
    return False


def _map_token(tok: str, *, hi_mode: bool = False) -> str:
    if _DEVANAGARI_RE.search(tok):
        return tok
    if not re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", tok):
        return tok
    low = tok.lower()
    if hi_mode:
        if low in _LOANWORD_LEXICON:
            return _LOANWORD_LEXICON[low]
        if low in _HI_LEXICON:
            return _HI_LEXICON[low]
        return tok
    if low in _KEEP_LATIN:
        return tok
    if low in _HI_LEXICON:
        return _HI_LEXICON[low]
    return tok


def roman_hinglish_to_devanagari(text: str, *, hi_mode: bool = False) -> str:
    """Lexicon rewrite of romanised Hindi / loanword tokens."""
    s = text or ""
    out: list[str] = []
    idx = 0
    for tok in _TOKEN_RE.findall(s):
        pos = s.find(tok, idx)
        if pos < 0:
            continue
        if pos > idx:
            out.append(s[idx:pos])
        out.append(_map_token(tok, hi_mode=hi_mode))
        idx = pos + len(tok)
    if idx < len(s):
        out.append(s[idx:])
    converted = "".join(out)
    converted = re.sub(
        r"(चाहते|चाहती|चाहता)\s+[Tt]he\b",
        r"\1 थे",
        converted,
    )
    return converted


def leftover_latin_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[A-Za-z]+", text or "")]


_ASCII_DIGITS = "0123456789"
_DEV_DIGITS = "०१२३४५६७८९"
_ASCII_TO_DEV_DIGITS = str.maketrans(_ASCII_DIGITS, _DEV_DIGITS)
_DEV_TO_ASCII_DIGITS = str.maketrans(_DEV_DIGITS, _ASCII_DIGITS)


def dominant_text_script(text: str) -> Literal["hi", "en", "neutral"]:
    """Letter-script bias for digit harmonisation (ignores digits/punctuation)."""
    dev = len(_DEVANAGARI_RE.findall(text or ""))
    lat = len(_LATIN_RE.findall(text or ""))
    if dev > lat:
        return "hi"
    if lat > dev:
        return "en"
    if dev > 0:
        return "hi"
    if lat > 0:
        return "en"
    return "neutral"


def harmonize_digit_script(text: str) -> str:
    """Put digits in the same script as surrounding letters."""
    s = text or ""
    bias = dominant_text_script(s)
    if bias == "hi":
        return s.translate(_ASCII_TO_DEV_DIGITS)
    if bias == "en":
        return s.translate(_DEV_TO_ASCII_DIGITS)
    return s


def strip_tool_call_text(text: str) -> tuple[str, bool]:
    """Remove streamed tool/function markup so TTS never speaks it.

    Returns (spoken_text, did_strip).
    """
    raw = text or ""
    match = _TOOL_CALL_START_RE.search(raw)
    if not match:
        return raw, False
    spoken = raw[: match.start()].rstrip(" \t\n\r,;:")
    return spoken, True


def normalize_tts_text(
    text: str,
    *,
    reply_language: str = "hi",
) -> tuple[str, NormalizeReason]:
    """Return (text_for_kokoro, reason).

    When reply_language=hi: force Devanagari including loanwords + Devanagari digits.
    When reply_language=en: Latin English passthrough (roman Hindi still converted).
    """
    raw = text or ""
    if not normalize_enabled():
        return raw, "disabled"

    spoken, stripped_tool = strip_tool_call_text(raw)
    if stripped_tool and not spoken.strip():
        return "", "stripped_tool_call"

    stripped = spoken.strip()
    if not stripped:
        return spoken, "passthrough_empty"

    hi_mode = (reply_language or "hi").strip().lower() != "en"
    has_dev = bool(_DEVANAGARI_RE.search(stripped))
    has_lat = bool(_LATIN_RE.search(stripped))

    if hi_mode:
        if has_lat or looks_like_romanised_hindi(stripped):
            out = roman_hinglish_to_devanagari(spoken, hi_mode=True)
            reason: NormalizeReason = "to_devanagari"
        elif has_dev:
            out, reason = spoken, "passthrough_devanagari"
        else:
            out, reason = spoken, "passthrough_empty"
        out = out.translate(_ASCII_TO_DEV_DIGITS)
        if stripped_tool and not out.strip():
            return "", "stripped_tool_call"
        return out, reason

    # English reply mode
    if looks_like_romanised_hindi(stripped):
        out = roman_hinglish_to_devanagari(spoken, hi_mode=False)
        return harmonize_digit_script(out), "to_devanagari"
    if has_dev and not has_lat:
        return spoken, "passthrough_devanagari"
    if has_dev:
        return harmonize_digit_script(spoken), "passthrough_devanagari"
    return harmonize_digit_script(spoken), "passthrough_latin_english"


def normalize_tts_text_logged(
    text: str,
    *,
    call_id: str = "-",
    reply_language: str = "hi",
) -> str:
    from voice_agent.gender_hi import enforce_female_self_hi

    out, reason = normalize_tts_text(text, reply_language=reply_language)
    if (reply_language or "hi").strip().lower() != "en":
        fixed = enforce_female_self_hi(out)
        if fixed != out:
            logger.info(
                "tts_gender_hi call_id={} in={!r} out={!r}",
                call_id,
                (out or "")[:120],
                (fixed or "")[:120],
            )
            out = fixed
    left = leftover_latin_tokens(out) if (reply_language or "hi") != "en" else []
    if reason in ("to_devanagari", "stripped_tool_call") or left:
        logger.info(
            "tts_normalize call_id={} reason={} reply_language={} "
            "in={!r} out={!r} leftover_latin={}",
            call_id,
            reason,
            reply_language,
            (text or "")[:120],
            (out or "")[:120],
            left[:12],
        )
    else:
        logger.debug(
            "tts_normalize call_id={} reason={} reply_language={} text={!r}",
            call_id,
            reason,
            reply_language,
            (text or "")[:80],
        )
    return out
