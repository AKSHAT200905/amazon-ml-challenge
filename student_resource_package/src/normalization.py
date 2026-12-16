"""Name/address normalization for entity resolution.

Keeps raw fields alongside normalized ones (CLAUDE.md sec.6): different
features may need different representations, and normalization here is
deliberately lexical-only (no destructive drops of information).
"""
import re
import unicodedata

import pandas as pd

# Legal-suffix / abbreviation noise called out in CLAUDE.md sec.1:
# Corp/Corporation, Pvt/Private, Ltd/Limited, Inc/Incorporated, LLC, LLP, Co.
# Mapped to a single canonical token so "Corp" and "Corporation" collide.
LEGAL_SUFFIX_MAP = {
    "corporation": "corp",
    "corp": "corp",
    "incorporated": "inc",
    "inc": "inc",
    "limited": "ltd",
    "ltd": "ltd",
    "llp": "llp",
    "llc": "llc",
    "private": "pvt",
    "pvt": "pvt",
    "company": "co",
    "co": "co",
}

# Common address abbreviations (CLAUDE.md sec.1: Rd/Road etc.)
ADDRESS_ABBREV_MAP = {
    "rd": "road",
    "road": "road",
    "st": "street",
    "street": "street",
    "ave": "avenue",
    "avenue": "avenue",
    "dr": "drive",
    "drive": "drive",
    "ln": "lane",
    "lane": "lane",
    "blvd": "boulevard",
    "boulevard": "boulevard",
    "apt": "apartment",
    "apartment": "apartment",
    "ct": "court",
    "court": "court",
    "cir": "circle",
    "circle": "circle",
}

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")
_DIGIT_RUN_RE = re.compile(r"\d+")


def _nfkc_normalize(series: pd.Series) -> pd.Series:
    """NFKC-normalize only non-ASCII strings (the common case is pure ASCII and
    unicodedata.normalize is a per-row Python call -- skipping it for ASCII-only
    rows is a large speedup on this dataset, which is majority US/English)."""
    is_ascii = series.str.isascii()
    out = series.copy()
    non_ascii_mask = ~is_ascii
    if non_ascii_mask.any():
        out.loc[non_ascii_mask] = series.loc[non_ascii_mask].map(
            lambda x: unicodedata.normalize("NFKC", x)
        )
    return out


def _basic_clean(series: pd.Series) -> pd.Series:
    """Unicode-normalize, lowercase, '&'->'and', strip punctuation, collapse whitespace."""
    s = series.fillna("").astype(str)
    s = _nfkc_normalize(s)
    s = s.str.lower()
    s = s.str.replace("&", " and ", regex=False)
    s = s.str.replace(_PUNCT_RE, " ", regex=True)
    s = s.str.replace(_WS_RE, " ", regex=True).str.strip()
    return s


def _map_tokens(text: str, mapping: dict) -> str:
    if not text:
        return text
    return " ".join(mapping.get(tok, tok) for tok in text.split(" "))


def normalize_name(series: pd.Series) -> pd.DataFrame:
    """Return DataFrame with norm_name (legal-suffix-aware) and name_tokens (frozenset)."""
    cleaned = _basic_clean(series)
    normalized = cleaned.map(lambda x: _map_tokens(x, LEGAL_SUFFIX_MAP))
    normalized = normalized.str.replace(_WS_RE, " ", regex=True).str.strip()
    tokens = normalized.str.split(" ").map(lambda toks: frozenset(t for t in toks if t))
    return pd.DataFrame({"norm_name": normalized, "name_tokens": tokens})


def normalize_address(series: pd.Series) -> pd.DataFrame:
    """Return DataFrame with norm_address, address_tokens (frozenset), numeric_tokens (frozenset)."""
    cleaned = _basic_clean(series)
    normalized = cleaned.map(lambda x: _map_tokens(x, ADDRESS_ABBREV_MAP))
    normalized = normalized.str.replace(_WS_RE, " ", regex=True).str.strip()
    tokens = normalized.str.split(" ").map(lambda toks: frozenset(t for t in toks if t))
    # digit runs (house numbers, PIN/ZIP codes, municipal numbering) as a set for overlap checks
    numeric_tokens = series.fillna("").astype(str).map(
        lambda x: frozenset(_DIGIT_RUN_RE.findall(x))
    )
    return pd.DataFrame(
        {"norm_address": normalized, "address_tokens": tokens, "numeric_tokens": numeric_tokens}
    )


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalized columns to a source dataframe with business_name/business_address, in place semantics via copy."""
    out = df.copy()
    name_feats = normalize_name(out["business_name"])
    addr_feats = normalize_address(out["business_address"])
    out["norm_name"] = name_feats["norm_name"]
    out["name_tokens"] = name_feats["name_tokens"]
    out["norm_address"] = addr_feats["norm_address"]
    out["address_tokens"] = addr_feats["address_tokens"]
    out["numeric_tokens"] = addr_feats["numeric_tokens"]
    return out
