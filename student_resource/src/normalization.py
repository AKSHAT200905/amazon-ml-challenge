"""Name/address normalization for entity resolution.

Produces exactly the CONTRACTS.md sec.1 `records.parquet` schema: raw fields
are kept alongside normalized ones (CLAUDE.md sec.3 invariant 10 -- no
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

# Legal-suffix noise called out in CLAUDE.md sec.1: Corp/Corporation,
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
}

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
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
    s = s.str.replace("&", " and ", regex=False)
    s = s.str.replace(_PUNCT_RE, " ", regex=True)
    s = s.str.replace(_WS_RE, " ", regex=True).str.strip()
    return s


def _ascii_fold(series: pd.Series) -> pd.Series:
    """Strip accents/diacritics from Latin text via NFKD decomposition (stdlib
    only -- no unidecode/transliteration dependency, which would need CLAUDE.md
    sec.6 confirmation before adding). Non-Latin scripts (e.g. Devanagari) have
    no NFKD decomposition into ASCII and fold to empty; cross-script matching is
    C2/C6's job (STRATEGY.md sec.3 "Cross-script"), not C1's."""
    def fold(x: str) -> str:
        decomposed = unicodedata.normalize("NFKD", x)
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
    """Return (name_core, legal_suffix): name_core has any trailing legal-suffix
    token removed; legal_suffix is the canonical removed token, or None."""
    cores, suffixes = [], []
    for text in name_norm:
        toks = text.split(" ") if text else []
        suf = None
        if toks and toks[-1] in LEGAL_SUFFIX_MAP:
            suf = LEGAL_SUFFIX_MAP[toks[-1]]
            toks = toks[:-1]
        cores.append(" ".join(toks))
        suffixes.append(suf)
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
    from the entity_id prefix (the only source indicator, CLAUDE.md sec.1)."""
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

    name_core, legal_suffix = _strip_legal_suffix(out["name_norm"])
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
