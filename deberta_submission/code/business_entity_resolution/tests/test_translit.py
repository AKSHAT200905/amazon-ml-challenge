"""src/translit.py and the normalization fix it feeds (lost E5b diagnosis:
Indic vowel signs were stripped as punctuation, so name_ascii came out empty)."""
import pandas as pd

from src.normalization import annotate_records
from src.translit import has_indic, romanize


def test_latin_and_french_untouched():
    for s in ("ram marketing pvt ltd", "café crème", "12 rue de l'église", ""):
        assert romanize(s) == s


def test_devanagari_romanizes_with_matras_and_schwa_deletion():
    assert romanize("राम मार्केटिंग") == "ram marketing"
    assert romanize("सन इंजीनियरिंग") == "san injiniyaring"
    assert romanize("हॉटल") == "hotal"  # candra-O matra


def test_other_brahmic_scripts_share_the_offset_table():
    assert romanize("ಶ್ರೀ ಲಕ್ಷ್ಮಿ") == "shri lakshmi"  # Kannada
    assert romanize("ராம்") == "ram"  # Tamil
    assert romanize("১২৩") == "123"  # Bengali digits


def test_has_indic():
    assert has_indic("Ace हॉस्पिटैलिटी") and not has_indic("Ace Hospitality")


def test_normalization_keeps_indic_and_cross_script_core_matches():
    df = pd.DataFrame({
        "entity_id": ["S2-1", "S1-2"],
        "business_name": ["राम मार्केटिंग प्राइवेट लिमिटेड", "Ram Marketing Pvt. Ltd."],
        "business_address": ["नेहरू नगर", ""],
        "country": ["India", "India"],
    })
    r = annotate_records(df)
    assert r["name_norm"].iat[0] == "राम मार्केटिंग प्राइवेट लिमिटेड"  # matras survive
    assert r["name_ascii"].iat[0] == "ram marketing praivet limited"
    assert r["name_core"].iat[0] == r["name_core"].iat[1] == "ram marketing"
