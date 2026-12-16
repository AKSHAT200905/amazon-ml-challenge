"""Dependency-free romanization of the nine Brahmic scripts in the India data
(Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada,
Malayalam).

Noise pattern: the same business appears in S1 romanized ('Ram Marketing Pvt
Ltd') and in S2/S3 in native script ('राम मार्केटिंग प्राइवेट लिमिटेड').
Character n-grams of the two share nothing, so blocking and every string
feature score such pairs 0. Romanizing the native side gives them real overlap
('ram marketing praivet limited').

All nine blocks follow the ISCII layout: each is 128 code points, and the same
offset means the same letter (0x15 = KA in every script). So one offset table
covers all of them. Spelling choices aim at similarity to English loanwords,
not at a scholarly scheme: long vowels fold to short ones (ii -> i), PHA -> f,
and the inherent 'a' is dropped at word end (Hindi schwa deletion).
"""
import re

_BLOCK_STARTS = (0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00)
_INDIC_RE = re.compile(r"[ऀ-ൿ]")

_SIGNS = {0x01: "n", 0x02: "n", 0x03: "h"}
_VOWELS = {
    0x04: "a", 0x05: "a", 0x06: "a", 0x07: "i", 0x08: "i", 0x09: "u", 0x0A: "u", 0x0B: "ri", 0x0C: "li",
    0x0D: "e", 0x0E: "e", 0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au",
    0x60: "ri", 0x61: "li",
}
_CONSONANTS = {
    0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "n",
    0x1A: "ch", 0x1B: "chh", 0x1C: "j", 0x1D: "jh", 0x1E: "n",
    0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n",
    0x24: "t", 0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n",
    0x2A: "p", 0x2B: "f", 0x2C: "b", 0x2D: "bh", 0x2E: "m",
    0x2F: "y", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "zh", 0x35: "v",
    0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h",
    # Devanagari nukta letters (and their Bengali/Oriya/Gurmukhi analogues).
    0x58: "q", 0x59: "kh", 0x5A: "g", 0x5B: "z", 0x5C: "d", 0x5D: "dh", 0x5E: "f", 0x5F: "y",
}
_MATRAS = {
    0x3E: "a", 0x3F: "i", 0x40: "i", 0x41: "u", 0x42: "u", 0x43: "ri", 0x44: "ri",
    0x45: "e", 0x46: "e", 0x47: "e", 0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au",
    0x4E: "e", 0x4F: "o", 0x55: "", 0x56: "ai", 0x57: "au", 0x62: "li", 0x63: "li",
}
_VIRAMA = 0x4D
_SILENT = {0x3C, 0x3D, 0x00, 0x50, 0x51, 0x52, 0x53, 0x54}  # nukta, avagraha, om/accents
_DIGIT0 = 0x66
_DANDA = {0x64, 0x65}


def _offset(ch: str) -> int | None:
    o = ord(ch)
    if 0x0900 <= o < 0x0D80:
        return (o - 0x0900) % 0x80
    return None


def has_indic(text: str) -> bool:
    return bool(text) and _INDIC_RE.search(text) is not None


def romanize(text: str) -> str:
    """Romanize every Brahmic character in `text`; anything else passes
    through unchanged, so Latin/French text and digits are untouched."""
    if not has_indic(text):
        return text
    out = []
    pending_a = False  # a consonant was emitted and still owns its inherent 'a'
    for ch in text:
        off = _offset(ch)
        if off is None:
            if pending_a:
                # Word boundary (space, Latin letter, digit): schwa deletion.
                pending_a = False
            out.append(ch)
            continue
        if off in _CONSONANTS:
            if pending_a:
                out.append("a")
            out.append(_CONSONANTS[off])
            pending_a = True
        elif off in _MATRAS:
            out.append(_MATRAS[off])
            pending_a = False
        elif off == _VIRAMA:
            pending_a = False
        elif off in _VOWELS:
            if pending_a:
                out.append("a")
                pending_a = False
            out.append(_VOWELS[off])
        elif off in _SIGNS:
            if pending_a:
                out.append("a")
                pending_a = False
            out.append(_SIGNS[off])
        elif 0x66 <= off <= 0x6F:
            if pending_a:
                pending_a = False
            out.append(str(off - _DIGIT0))
        elif off in _DANDA:
            pending_a = False
            out.append(" ")
        elif off in _SILENT:
            continue
        else:
            # Script-specific letters outside the shared layout (e.g. Tamil
            # 0x0BF0 numerals, Malayalam chillu letters 0x7A-0x7F).
            if 0x7A <= off <= 0x7F:
                out.append({0x7A: "n", 0x7B: "n", 0x7C: "r", 0x7D: "l", 0x7E: "l", 0x7F: "k"}[off])
                pending_a = False
            else:
                pending_a = False
    return "".join(out)
