"""Urdu text normalization for Nawa.

The normalizer maps visually identical Arabic-script code points to a single
canonical Urdu representation, expands numerals into Urdu number words and
reduces punctuation to a small prosodic inventory. It deliberately does **not**
perform grapheme-to-phoneme conversion: Urdu orthography is kept intact so that
aspirated (``ھ``) and retroflex (``ٹ ڈ ڑ``) letters, nasal ``ں`` and the vowel
letters ``ا و ی ے`` remain distinct input symbols.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --- canonical character mapping -------------------------------------------------
# Arabic code points that are commonly typed in place of their Urdu equivalents.
CHAR_MAP: dict[str, str] = {
    "ي": "ی",  # ARABIC YEH -> FARSI YEH (ی)
    "ى": "ی",  # ALEF MAKSURA -> FARSI YEH
    "ك": "ک",  # ARABIC KAF -> KEHEH (ک)
    "ه": "ہ",  # ARABIC HEH -> HEH GOAL (ہ)
    "ە": "ہ",  # AE -> HEH GOAL
    "ة": "ۃ",  # TEH MARBUTA -> TEH MARBUTA GOAL (ۃ)
    "ۀ": "ۂ",  # HEH WITH YEH ABOVE -> HEH GOAL WITH HAMZA (ۂ)
    "ـ": "",  # TATWEEL (kashida) carries no sound
    "‌": "",  # ZWNJ
    "‍": "",  # ZWJ
    "‎": "",  # LRM
    "‏": "",  # RLM
    "﻿": "",  # BOM
    " ": " ",
}

# Urdu diacritics (aerab). They are rare in running text; whether they are kept is
# a configuration choice evaluated in the dataset audit.
DIACRITICS = set(
    "ًٌٍَُِّْٰٕٖٓٗ٘"
)

# Prosodic punctuation retained as tokens; everything else is mapped onto these.
PUNCT_MAP: dict[str, str] = {
    "۔": "۔", ".": "۔", "؟": "؟", "?": "؟", "!": "!", "،": "،", ",": "،",
    "؛": "،", ";": "،", ":": "،", "٫": "،", "-": " ", "–": "،", "—": "،",
    "(": " ", ")": " ", "[": " ", "]": " ", "{": " ", "}": " ", '"': " ",
    "'": " ", "“": " ", "”": " ", "‘": " ", "’": " ", "«": " ", "»": " ",
    "*": " ", "/": " ", "\\": " ", "_": " ", "…": "۔", "۔۔": "۔", "٭": " ",
    "﴾": " ", "﴿": " ",
}

DIGIT_MAP = {ord(a): str(i) for i, a in enumerate("٠١٢٣٤٥٦٧٨٩")}
DIGIT_MAP.update({ord(a): str(i) for i, a in enumerate("۰۱۲۳۴۵۶۷۸۹")})

# Urdu cardinal numbers 0-99 are irregular and must be listed explicitly.
_UNITS = (
    "صفر ایک دو تین چار پانچ چھ سات آٹھ نو دس گیارہ بارہ تیرہ چودہ پندرہ سولہ سترہ "
    "اٹھارہ انیس بیس اکیس بائیس تئیس چوبیس پچیس چھبیس ستائیس اٹھائیس انتیس تیس اکتیس "
    "بتیس تینتیس چونتیس پینتیس چھتیس سینتیس اڑتیس انتالیس چالیس اکتالیس بیالیس "
    "تینتالیس چوالیس پینتالیس چھیالیس سینتالیس اڑتالیس انچاس پچاس اکاون باون ترپن "
    "چوون پچپن چھپن ستاون اٹھاون انسٹھ ساٹھ اکسٹھ باسٹھ تریسٹھ چونسٹھ پینسٹھ چھیاسٹھ "
    "سڑسٹھ اڑسٹھ انہتر ستر اکہتر بہتر تہتر چوہتر پچھتر چھہتر ستتر اٹھہتر اناسی اسی "
    "اکیاسی بیاسی تراسی چوراسی پچاسی چھیاسی ستاسی اٹھاسی نواسی نوے اکانوے بانوے "
    "ترانوے چورانوے پچانوے چھیانوے ستانوے اٹھانوے ننانوے"
).split()
assert len(_UNITS) == 100, len(_UNITS)

_SCALES = ((10**9, "ارب"), (10**7, "کروڑ"), (10**5, "لاکھ"), (1000, "ہزار"), (100, "سو"))


def number_to_urdu(n: int) -> str:
    """Spell a non-negative integer with the South-Asian (lakh/crore) system."""
    if n < 0:
        return "منفی " + number_to_urdu(-n)
    if n < 100:
        return _UNITS[n]
    for value, word in _SCALES:
        if n >= value:
            head, rest = divmod(n, value)
            out = f"{number_to_urdu(head)} {word}"
            return out if rest == 0 else f"{out} {number_to_urdu(rest)}"
    raise AssertionError("unreachable")


def _expand_number(match: re.Match[str]) -> str:
    s = match.group(0).replace(",", "")
    if "." in s:
        whole, frac = s.split(".", 1)
        words = number_to_urdu(int(whole or 0)) + " اعشاریہ " + " ".join(_UNITS[int(d)] for d in frac)
    elif len(s) > 1 and s.startswith("0"):
        words = " ".join(_UNITS[int(d)] for d in s)  # e.g. phone numbers
    elif len(s) > 12:
        words = " ".join(_UNITS[int(d)] for d in s)
    else:
        words = number_to_urdu(int(s))
    return f" {words} "


_NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class NormalizerConfig:
    keep_diacritics: bool = False
    expand_numbers: bool = True
    keep_latin: bool = False


class UrduNormalizer:
    """Deterministic Urdu text normalizer."""

    def __init__(self, config: NormalizerConfig | None = None) -> None:
        self.config = config or NormalizerConfig()

    def __call__(self, text: str) -> str:
        cfg = self.config
        # NFKC folds presentation forms and ligatures (e.g. U+FDF2 -> الله) onto base
        # letters; NFC afterwards recomposes ۂ / ۓ / ؤ / أ sequences.
        text = unicodedata.normalize("NFKC", text)
        text = unicodedata.normalize("NFC", text)
        text = "".join(CHAR_MAP.get(c, c) for c in text)
        text = text.translate(DIGIT_MAP)
        if cfg.expand_numbers:
            text = _NUM_RE.sub(_expand_number, text)
        if not cfg.keep_diacritics:
            text = "".join(c for c in text if c not in DIACRITICS)
        out = []
        for c in text:
            if c in PUNCT_MAP:
                out.append(PUNCT_MAP[c] if PUNCT_MAP[c] == " " else f" {PUNCT_MAP[c]} ")
            elif _is_urdu_letter(c) or (cfg.keep_diacritics and c in DIACRITICS):
                out.append(c)
            elif c.isspace():
                out.append(" ")
            elif cfg.keep_latin and c.isascii() and c.isalnum():
                out.append(c.lower())
            else:
                out.append(" ")
        text = _WS_RE.sub(" ", "".join(out)).strip()
        # attach punctuation to the preceding word, collapse repeats
        text = re.sub(r" ([۔،؟!])", r"\1", text)
        text = re.sub(r"([۔،؟!])(?:[۔،؟!])+", r"\1", text)
        text = re.sub(r"^[۔،؟! ]+", "", text)
        return text


def _is_urdu_letter(c: str) -> bool:
    cp = ord(c)
    if 0x0621 <= cp <= 0x063A or 0x0641 <= cp <= 0x064A:
        return True
    if c in "ٹپچڈڈڑژکگںھہۂۃیےۓٴآأؤئ":
        return True
    return 0x0671 <= cp <= 0x06D3 and unicodedata.category(c).startswith("L")


def is_urdu_char(c: str) -> bool:
    return _is_urdu_letter(c)
