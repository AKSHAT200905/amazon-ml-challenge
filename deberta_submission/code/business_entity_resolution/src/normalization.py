"""Name/address normalization for entity resolution.

Produces exactly the CONTRACTS.md sec.1 `records.parquet` schema: raw fields
are kept alongside normalized ones (GUIDELINES.md sec.3 invariant 10 -- no
destructive drops), and normalization here is deliberately lexical-only
(NFKC + casefold + punctuation-to-space; no stemming, no dictionary
abbreviation expansion, no phonetic overwrites, no numeric rounding).

Run: python -m src.normalization {train,test}
"""
import argparse
import os
import re
import time
import unicodedata

import pandas as pd

from src.manifest import write_manifest
from src.translit import romanize

# Legal-suffix noise called out in GUIDELINES.md sec.1: Corp/Corporation,
# Pvt/Private, Ltd/Limited, Inc/Incorporated, LLC, LLP, Co. Mapped to a single
# canonical trailing token so name_core collides across suffix spelling.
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
    # Romanized Devanagari spellings (src/translit.py output of प्राइवेट / लिमिटेड /
    # कंपनी), so a native-script name gets the same core as its romanized twin.
    "praivet": "pvt",
    "privet": "pvt",
    "limitad": "ltd",
    "kampani": "co",
    "kanpani": "co",
    # 2026-09-26: forms found by a label-free count of trailing name_core tokens
    # per country (train + test). US professional/partnership forms:
    "lp": "lp", "pc": "pc", "pllc": "pllc", "plc": "plc", "md": "md",
    # Indic romanization variants (limited / private / public limited):
    "limitet": "ltd", "praibhet": "pvt", "public": "public",
    # French legal forms -- France is ~15% of test and absent from train, so the
    # model never saw them; without these 47% of French name_core kept the form.
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "eurl": "eurl", "sa": "sa", "sci": "sci",
    "snc": "snc", "ei": "ei", "selarl": "selarl", "scop": "scop", "sca": "sca", "gie": "gie",
    "cie": "co",
}
# Two-token forms stripped only as a pair ('pra li' = romanized प्रा. लि., Pvt.
# Ltd.): 'li' alone is also a surname, so it is never stripped by itself.
LEGAL_SUFFIX_PAIRS = {("pra", "li"): "pvt ltd"}

# Brahmic vowel signs and viramas are Unicode category Mn/Mc, which `\w` does
# not match: the old `[^\w\s]` replaced every matra with a space and turned
# 'राम मार्केटिंग' into 'र म म र क ट ग' (lost E5b diagnosis, GUIDELINES.md sec.3
# invariant 10). The U+0900-U+0D7F range keeps the nine Indic blocks intact.
_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u0D7F]", flags=re.UNICODE)
# Zero-width (non-)joiners sit inside Indic words; replacing them with a space
# would split one word in two.
_ZW_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_WS_RE = re.compile(r"\s+")
_DIGIT_RUN_RE = re.compile(r"\d+")
_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _nfkc_casefold_punct(series: pd.Series) -> pd.Series:
    """NFKC-normalize, casefold, '&'->'and', punctuation->space, collapse whitespace.
    Accents are kept (NFKC does not strip diacritics) -- only NFKD+ascii-encode
    (used for the *_ascii columns below) does that."""
    s = series.fillna("").astype(str)
    s = s.map(lambda x: unicodedata.normalize("NFKC", x))
    s = s.str.casefold()
    s = s.str.replace(_ZW_RE, "", regex=True)
    s = s.str.replace("&", " and ", regex=False)
    s = s.str.replace(_PUNCT_RE, " ", regex=True)
    s = s.str.replace(_WS_RE, " ", regex=True).str.strip()
    return s


def _ascii_fold(series: pd.Series) -> pd.Series:
    """Strip accents/diacritics from Latin text via NFKD decomposition (stdlib
    only -- no unidecode/transliteration dependency, which would need GUIDELINES.md
    sec.6 confirmation before adding). Non-Latin scripts (e.g. Devanagari) have
    no NFKD decomposition into ASCII, so the nine Brahmic scripts are romanized
    first (src/translit.py) -- otherwise they fold to empty and every
    cross-script pair scores 0."""
    def fold(x: str) -> str:
        decomposed = unicodedata.normalize("NFKD", romanize(x))
        return decomposed.encode("ascii", "ignore").decode("ascii")

    out = series.map(fold)
    out = out.str.replace(_WS_RE, " ", regex=True).str.strip()
    return out


def _detect_script(series: pd.Series) -> pd.Series:
    def classify(x: str) -> str:
        if _DEVANAGARI_RE.search(x):
            return "devanagari"
        if _LATIN_RE.search(x):
            return "latin"
        return "other"

    return series.fillna("").astype(str).map(classify)


def _strip_legal_suffix(name_norm: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (name_core, legal_suffix). Every trailing legal-suffix token is
    removed, not just the last one, so 'abc pvt ltd', 'abc ltd' and 'abc
    private limited' share the core 'abc' (legal-suffix inconsistency noise).
    legal_suffix is the canonical removed tokens joined by spaces, or None.
    A name made only of suffix tokens keeps them, so the core is never empty."""
    cores, suffixes = [], []
    for text in name_norm:
        toks = text.split(" ") if text else []
        # Dotted acronyms arrive as single letters ('L.L.C.' -> 'l l c',
        # 'S.A.R.L.' -> 's a r l'): rejoin a trailing run of >= 2 single
        # letters before the lookup. Only the derived core is affected.
        k = 0
        while k < len(toks) and len(toks[-1 - k]) == 1 and toks[-1 - k].isalpha():
            k += 1
        if k >= 2 and k < len(toks):
            toks = toks[:-k] + ["".join(toks[-k:])]
        removed = []
        while len(toks) > 1:
            if toks[-1] in LEGAL_SUFFIX_MAP:
                removed.append(LEGAL_SUFFIX_MAP[toks.pop()])
            elif len(toks) > 2 and (toks[-2], toks[-1]) in LEGAL_SUFFIX_PAIRS:
                removed.append(LEGAL_SUFFIX_PAIRS[(toks[-2], toks[-1])])
                del toks[-2:]
            else:
                break
        cores.append(" ".join(toks))
        suffixes.append(" ".join(reversed(removed)) if removed else None)
    idx = name_norm.index
    return pd.Series(cores, index=idx), pd.Series(suffixes, index=idx)


def _digit_runs(series: pd.Series, lo: int, hi: int | None = None) -> pd.Series:
    def extract(x: str) -> list:
        runs = _DIGIT_RUN_RE.findall(x)
        if hi is None:
            return [r for r in runs if len(r) >= lo]
        return [r for r in runs if lo <= len(r) <= hi]

    return series.map(extract)


def annotate_records(df: pd.DataFrame) -> pd.DataFrame:
    """Given a raw source dataframe (entity_id, business_name, business_address,
    country), return the CONTRACTS.md sec.1 records schema. `source` is derived
    from the entity_id prefix (the only source indicator, GUIDELINES.md sec.1)."""
    out = pd.DataFrame(index=df.index)
    out["entity_id"] = df["entity_id"]
    out["source"] = df["entity_id"].str.split("-").str[0]
    country_raw = df["country"].astype(str) if "country" in df else pd.Series("", index=df.index)
    out["country"] = country_raw.where(country_raw.str.strip() != "", None)
    out["name_raw"] = df["business_name"]
    out["addr_raw"] = df["business_address"]

    out["name_norm"] = _nfkc_casefold_punct(df["business_name"])
    out["addr_norm"] = _nfkc_casefold_punct(df["business_address"])
    out["name_ascii"] = _ascii_fold(out["name_norm"])
    out["addr_ascii"] = _ascii_fold(out["addr_norm"])

    # From the ASCII (romanized, accent-folded) name, so C1's exact key also
    # fires across scripts and accent variants.
    name_core, legal_suffix = _strip_legal_suffix(out["name_ascii"])
    out["name_core"] = name_core
    out["legal_suffix"] = legal_suffix

    out["postcode_like"] = _digit_runs(out["addr_norm"], lo=4)
    out["housenum_like"] = _digit_runs(out["addr_norm"], lo=1, hi=3)

    out["script_name"] = _detect_script(df["business_name"])
    out["name_missing"] = df["business_name"].fillna("").astype(str).str.strip() == ""
    out["addr_missing"] = df["business_address"].fillna("").astype(str).str.strip() == ""

    return out


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def build_split_records(paths: list) -> pd.DataFrame:
    frames = [annotate_records(load_raw(p)) for p in paths]
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Build cache/{split}/records.parquet")
    parser.add_argument("split", choices=["train", "test"])
    args = parser.parse_args()

    data_dir = f"dataset/{args.split}"
    prefix = f"{args.split}_"
    paths = [f"{data_dir}/{prefix}source{i}.tsv" for i in (1, 2, 3)]

    t0 = time.time()
    records = build_split_records(paths)
    runtime_s = time.time() - t0

    out_dir = f"cache/{args.split}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/records.parquet"
    records.to_parquet(out_path, compression="snappy", index=False)
    write_manifest(out_path, "normalization", len(records), runtime_s, {"split": args.split})

    print(f"{out_path}: {len(records)} rows in {runtime_s:.1f}s")
    print(records["source"].value_counts())
    print(records["script_name"].value_counts())


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- derived keys (E5x, 2026-09-26)
# Extra blocking keys derived from name_core, never overwriting it (invariant 10).
# Gate A v3 India misses: honorific prefixes ('M/s 5urya It Private'), legal
# forms in front/middle ('LIMITED CLASSIC INDUSTRIES', 'North Pvt Ltd Services'),
# digit-for-letter typos ('5urya', 'Pr0ject'), domain-style names
# ('iconconsulting.com'), and romanization variants of Indic names
# ('dayanamik propartij' vs 'dynamic properties').
_HONORIFIC_FIRST = {"ms", "mr", "mrs", "messrs", "the", "shri", "sri", "smt"}
_DOMAIN_TOKENS = {"www", "com", "net", "org", "in", "biz", "info"}
_LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b"})


def name_key_tokens(name_core: str) -> list:
    toks = name_core.split() if name_core else []
    if len(toks) > 2 and toks[0] == "m" and toks[1] == "s":          # 'M/s' -> 'm s'
        toks = toks[2:]
    if len(toks) > 1 and toks[0] in _HONORIFIC_FIRST:
        toks = toks[1:]
    if len(toks) > 2 and toks[-2] == "id" and toks[-1].isdigit():    # '(ID: 44168)'
        toks = toks[:-2]
    toks = [t.translate(_LEET) if (any(c.isalpha() for c in t) and any(c.isdigit() for c in t)) else t
            for t in toks]
    kept = [t for t in toks if t not in LEGAL_SUFFIX_MAP and t not in _DOMAIN_TOKENS]
    return kept if kept else toks


def name_keys(name_core: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(sorted-token key, de-spaced key). Sorted key: word order / legal-form
    position / honorific noise. De-spaced: 'iconconsulting.com' == 'icon consulting'."""
    sk, dk = [], []
    for s in name_core.fillna(""):
        t = name_key_tokens(s)
        sk.append(" ".join(sorted(t)))
        dk.append("".join(t))
    return pd.Series(sk, index=name_core.index), pd.Series(dk, index=name_core.index)


_DIGRAPHS = (("ph", "f"), ("sh", "s"), ("ch", "k"), ("th", "t"), ("kh", "k"), ("gh", "g"),
             ("bh", "b"), ("dh", "d"), ("jh", "j"), ("ck", "k"))
_CONS_MAP = str.maketrans({"c": "k", "q": "k", "w": "v", "z": "j", "g": "j", "x": "k"})


def skeleton(name: str) -> str:
    """Consonant skeleton per token: vowel-agnostic, merges letters that Indic
    romanization spells inconsistently (c/k/q, v/w, g/j/z, ph/f, ...), keeps
    each token's first letter, collapses repeats. 'dynamic properties' and
    'dayanamik propartij' -> 'dnmk prprtj' / 'dnmk prprts'. A derived field for
    blocking only (never replaces name fields)."""
    out = []
    for t in name_key_tokens(name):
        if not t.isalpha():
            continue
        for a, b in _DIGRAPHS:
            t = t.replace(a, b)
        t = t.translate(_CONS_MAP)
        s = t[0] + "".join(ch for ch in t[1:] if ch not in "aeiouy")
        s = re.sub(r"(.)\1+", r"\1", s)
        if s:
            out.append(s)
    return " ".join(out)
