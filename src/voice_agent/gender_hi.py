"""Force feminine first-person Hindi self-forms for Patika (female persona).

Kokoro voices are already female (hf_alpha / af_heart). Gender flips users hear
are almost always LLM grammar: masculine रहा हूँ / सकता हूँ vs feminine रही हूँ.
"""

from __future__ import annotations

import re

# Longest / most specific first. Only rewrite clear first-person self forms.
_FEMALE_SELF_SUBS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat), repl)
    for pat, repl in (
        (r"सकती\s+हूँ", "सकती हूँ"),  # normalize spacing (no-op identity guard)
        (r"सकता\s+हूँ", "सकती हूँ"),
        (r"चाहता\s+हूँ", "चाहती हूँ"),
        (r"करता\s+हूँ", "करती हूँ"),
        (r"जाता\s+हूँ", "जाती हूँ"),
        (r"बोलता\s+हूँ", "बोलती हूँ"),
        (r"सुनता\s+हूँ", "सुनती हूँ"),
        (r"देखता\s+हूँ", "देखती हूँ"),
        (r"समझता\s+हूँ", "समझती हूँ"),
        (r"पूछता\s+हूँ", "पूछती हूँ"),
        (r"बताता\s+हूँ", "बताती हूँ"),
        (r"रखता\s+हूँ", "रखती हूँ"),
        (r"मानता\s+हूँ", "मानती हूँ"),
        (r"सोचता\s+हूँ", "सोचती हूँ"),
        (r"रहा\s+हूँ", "रही हूँ"),
        (r"रहा\s+था", "रही थी"),
        (r"रहा\s+थाँ?", "रही थी"),
        (r"वाला\s+हूँ", "वाली हूँ"),
        # Bare progressive without हूँ when still first-person habit (rare in short replies)
        (r"देख\s+रहा\b", "देख रही"),
        (r"सुन\s+रहा\b", "सुन रही"),
        (r"बोल\s+रहा\b", "बोल रही"),
        (r"कर\s+रहा\b", "कर रही"),
        (r"जा\s+रहा\b", "जा रही"),
        (r"सोच\s+रहा\b", "सोच रही"),
    )
)


def enforce_female_self_hi(text: str) -> str:
    """Rewrite masculine first-person Hindi self-forms to feminine.

    No-op for English / empty. Does not change second/third person (आप/वह).
    """
    raw = text or ""
    if not raw.strip():
        return raw
    # Skip if no Devanagari — English path stays gender-neutral.
    if not re.search(r"[\u0900-\u097F]", raw):
        return raw
    out = raw
    for pat, repl in _FEMALE_SELF_SUBS:
        out = pat.sub(repl, out)
    return out
