import pandas as pd

from src.normalization import name_keys, skeleton


def test_name_keys_cover_gate_a_noise():
    sk, dk = name_keys(pd.Series(["m s 5urya it private", "surya it", "limited classic industries",
                                  "classic industries", "iconconsulting com", "icon consulting",
                                  "ace cognsdltancy private limited id 44168"]))
    assert sk[0] == sk[1] == "it surya"
    assert sk[2] == sk[3]
    assert dk[4] == dk[5] == "iconconsulting"
    assert sk[6] == "ace cognsdltancy"


def test_skeleton_merges_romanization_variants():
    assert skeleton("dynamic properties").split()[0] == skeleton("dayanamik propartij").split()[0] == "dnmk"
    assert skeleton("investment") == skeleton("investament")
    assert skeleton("energy") == skeleton("enarji")
    assert skeleton("") == ""
