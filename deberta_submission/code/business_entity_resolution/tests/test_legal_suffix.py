import pandas as pd

from src.normalization import _strip_legal_suffix


def test_dotted_french_us_and_indic_legal_forms_are_stripped():
    names = ["jones cafe p l l c", "dans sportive s a r l", "amicale du art sarl", "noel commodities p c",
             "jay phaundeshan pra li", "abc public ltd"]
    core, _ = _strip_legal_suffix(pd.Series(names))
    assert core.tolist() == ["jones cafe", "dans sportive", "amicale du art", "noel commodities",
                             "jay phaundeshan", "abc"]


def test_ambiguous_tokens_and_bare_forms_are_kept():
    core, suf = _strip_legal_suffix(pd.Series(["bruce li", "s a s", "x y"]))
    assert core.tolist() == ["bruce li", "s a s", "x y"]
    assert suf.isna().all()
