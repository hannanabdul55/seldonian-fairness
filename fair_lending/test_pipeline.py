"""Checks on the data step and the test code, on small made-up data.

Usage: python test_pipeline.py (or pytest). The slow error-rate checks are in simulate.py.
"""
import tempfile

import numpy as np
import pandas as pd

import prep
from evaluate import Test, evaluate, main_claims, markdown, require_lenders, se
from simulate import world


def raw(rng, n):
    """Made-up HMDA rows, blanks more common among the denied."""
    pick = lambda v, p=None: rng.choice(v, n, p=p)
    denied = rng.random(n) < 0.3
    d = pd.DataFrame({
        "action_taken": np.where(denied, "3", "1"), "reverse_mortgage": "2",
        "open-end_line_of_credit": "2",
        "business_or_commercial_purpose": pick(["2", "1"], [.9, .1]),
        "derived_dwelling_category": "Single Family (1-4 Units):Site-Built",
        "derived_race": pick(["White", "Black or African American", "Asian", "Race Not Available"]),
        "derived_ethnicity": pick(["Not Hispanic or Latino", "Hispanic or Latino"], [.8, .2]),
        "debt_to_income_ratio": pick(["<20%", "20%-<30%", "36", "44", "50%-60%", ">60%"]),
        "loan_amount": (rng.integers(5, 60, n) * 10000 + 5000).astype(str),
        "loan_term": np.where(denied, "276", "360"),
        "income": rng.integers(20, 300, n).astype(str), "co-applicant_age": pick(["9999", "35-44"]),
        "loan_to_value_ratio": "80", "lei": pick(["A", "B", "C"]), "census_tract": "1",
        "tract_minority_population_percent": "10"})
    equity = 10000 * rng.integers(0, 20, n)
    d["property_value"] = (d["loan_amount"].astype(int) + equity).astype(str)
    for c, codes in prep.CODES.items():
        d[c] = codes.split()[0]
    for c in ("property_value", "income", "debt_to_income_ratio", "loan_term"):
        d.loc[rng.random(n) < np.where(denied, 0.3, 0.02), c] = None
    return d.astype("string")


def test_prep_hides_the_outcome():
    with tempfile.TemporaryDirectory() as tmp:
        d = raw(np.random.default_rng(0), 6000)
        d.to_parquet(f"{tmp}/XX2020.parquet")
        x, n, _ = prep.build(tmp, 2020, ["XX"])
    kept = d[d["business_or_commercial_purpose"] == "2"].reset_index(drop=True)
    assert n == 6000 and len(x) == len(kept)
    assert not x[prep.FEATURES].isna().any().any()
    assert not {"g", "tract", "lei", "state", "tract_minority", "reported_ltv", "loan_term_raw",
                "y"} & set(prep.FEATURES)
    blank = kept["property_value"].isna()
    # a filled value must look like a reported one: HMDA gives the middle of a 10,000 band
    assert (x.loc[blank, "property_value"] % 10000 == 5000).all(), "filled values are recognisable"
    same = kept["property_value"][~blank].astype(float)
    assert np.allclose(x.loc[~blank, "property_value"], same)
    ratio = 100 * x["loan_amount"] / x["property_value"]
    assert np.allclose(x["ltv"], ratio.clip(0, 200), atol=0.01)
    assert np.allclose(x["vti"], x["property_value"] / (1000 * x["income"]), rtol=1e-4)
    # odd terms are kept for the audit only
    assert set(x["loan_term"]) == {300, 360} and set(x["loan_term_raw"]) == {276, 360}


def test_snap_term():
    t = pd.Series([1, 60, 89, 90, 120, 180, 240, 269, 270, 276, 300, 329, 330, 360, 366, 480.0])
    want = [60, 60, 60, 120, 120, 180, 240, 240, 300, 300, 300, 300, 360, 360, 360, 360]
    assert prep.snap_term(t).tolist() == want


def test_groups():
    d = pd.DataFrame(
        [["White", "Not Hispanic or Latino", 0], ["White", "Hispanic or Latino", 2],
         ["Black or African American", "Not Hispanic or Latino", 1],
         ["Black or African American", "Hispanic or Latino", 1], ["Asian", "Joint", 3],
         ["Black or African American", "Joint", 1], ["White", "Joint", 6],
         ["Joint", "Not Hispanic or Latino", 6], ["White", "Ethnicity Not Available", 7],
         ["Free Form Text Only", "Ethnicity Not Available", 7],
         ["Race Not Available", "Ethnicity Not Available", 7]],
        columns=["derived_race", "derived_ethnicity", "want"])
    assert prep.groups(d).tolist() == d["want"].tolist()


def test_error_is_the_ratio_formula():
    """Leaving out lenders agrees with the textbook clustered error of a ratio."""
    y, g, j, s, f = world(np.random.default_rng(1), 400)
    t, q = Test(y, g, j), g == 1
    v = t.mean(t.y, q)
    u = np.bincount(j[q], y[q] - y[q].mean(), t.k) / q.sum()
    assert np.isclose(v[0], y[q].mean())
    assert 0.95 < se(v) / np.sqrt((u ** 2).sum()) < 1.15


def test_equal_counts_and_ties():
    y, g, j, s, f = world(np.random.default_rng(2), 200)
    t = Test(y, g, j)
    for z in (s, f, np.round(s), np.zeros(len(s))):
        assert t.model(z)["a"].sum() == y.sum()
    a = t.model(np.zeros(len(s)))["a"]      # all tied: approvals must not follow the outcome
    assert abs(np.corrcoef(a, y)[0, 1]) < 0.03


def test_claims():
    y, g, j, s, f = world(np.random.default_rng(3), 400)
    t = Test(y, g, j)
    m = t.model(s)
    r = main_claims(t, m, m)                # a model against itself: no cut, no accuracy change
    assert abs(r["cut"]) < 1e-12 and not r["cut_pass"] and r["accuracy_diff"] == 0
    r = main_claims(t, m, t.model(f))
    i = r["if_applicants_independent"]
    assert r["cut_lower95"] < r["cut"] and i["cut_lower95"] < r["cut"]
    assert r["cut_pass"] == (r["cut_lower95"] > 0.25)       # the limit and the test agree


def test_report():
    y, g, j, s, f = world(np.random.default_rng(4), 300)
    g = np.where(np.random.default_rng(5).random(len(g)) < 0.2, 2, g)
    r = evaluate(dict(S=s, F=f, N=(s + f) / 2), y, g, j, np.where(j % 2, "AA", "BB"))
    assert set(r["states"]) == {"AA", "BB"} and set(r["groups"]) == {"White", "Black", "Hispanic"}
    q = r["groups"].values()
    assert sum(k["gained_F"] for k in q) == sum(k["lost_F"] for k in q)     # equal counts
    black, more = r["groups"]["Black"], r["secondary"][2]
    assert "Black applicants" in more["name"]
    assert np.isclose(more["value"], black["gained_F"] - black["lost_F"])
    assert abs(sum(k["calibration_F"] * k["applicants"] for k in q)) < 1e-6
    assert all(k["low"] <= k["value"] <= k["high"] for k in r["secondary"])
    assert "home_type" not in r and "Main claim" in markdown(r, "x")


def test_claim_4():
    y, g, j, s, f = world(np.random.default_rng(7), 300)
    built = np.random.default_rng(8).random(len(y)) < 0.2
    r = evaluate(dict(S=s, F=f), y, g, j, np.full(len(y), "AA"), built)
    h, q = r["home_type"], ~built
    alone = main_claims(*(lambda t: (t, t.model(s[q]), t.model(f[q])))(Test(y[q], g[q], j[q])))
    assert np.isclose(h["claim4"]["cut"], alone["cut"])     # site-built homes scored on their own
    assert h["site_built"]["approved"] == y[q].sum()
    assert h["manufactured"]["approved"] == y[built].sum()
    one = [k["value"] for k in r["secondary"] if "one national cutoff" in k["name"]]
    assert np.isclose(sum(one), next(k["value"] for k in r["secondary"] if k["unit"] == "people"))
    text = markdown(r, "x")
    assert text.index("Main claim") < text.index("secondary, suggested by 2023 data")
    # separate models for site-built homes change claim 4 and nothing in the main claim
    other = evaluate(dict(S=s, F=f), y, g, j, np.full(len(y), "AA"), built, dict(S=s, F=s))
    assert abs(other["home_type"]["claim4"]["cut"]) < 1e-12
    assert other["main"]["cut"] == r["main"]["cut"]
    assert "lender" not in r["main"]["lenders_that_move_it_most"][0]    # types only, no identifier


def test_separate_counts():
    y, g, j, s, f = world(np.random.default_rng(9), 300)
    built = np.random.default_rng(10).random(len(y)) < 0.2
    r = evaluate(dict(S=s, F=f, N=f), y, g, j, np.full(len(y), "AA"), built, dict(S=s, F=f))
    p = r["policies"]
    assert set(p) == {"S", "F", "N", "S1", "F1"} and set(p["S1"]) == {"separate"}
    assert np.isclose(p["F"]["national"]["cut"], r["main"]["cut"])
    assert p["F1"]["separate"]["gap"] == p["F"]["separate"]["gap"]      # the same model given twice
    size = {"White": (g == 0).sum(), "Black": (g == 1).sum()}
    for q in p["F"].values():       # either way, as many approvals as the lenders gave
        assert np.isclose(sum(q["groups"][k] * size[k] for k in size), y.sum())
    assert "F, separate" in markdown(r, "x")


def test_key_lenders_can_only_fail_a_pass():
    lei, built = np.array(list("AABBCD")), np.array([1, 1, 1, 1, 0, 0], bool)
    key = dict(claim1=dict(lenders=["A", "B", "Z"], needed=2), claim4=dict(lenders=["C"], needed=1))

    def check(rows, passed=True):
        r = dict(main={"pass": passed}, home_type=dict(claim4={"pass": passed}))
        require_lenders(r, lei[rows], built[rows], key)
        return r["main"]["pass"], r["home_type"]["claim4"]["pass"]
    assert check([0, 1, 2, 3, 4, 5]) == (True, True)
    assert check([0, 1, 4, 5]) == (False, True)         # one of the three is not enough
    assert check([0, 1, 2, 3, 5]) == (True, False)
    assert check([0, 1, 2, 3, 4, 5], passed=False) == (False, False)
    r = dict(main={"pass": True}, home_type=dict(claim4={"pass": True}))
    require_lenders(r, lei, built, key)
    assert r["main"]["key_lenders"] == dict(present=True, found=2, needed=2, of=3, files=[2, 2, 0])


def test_error_rates_roughly():
    """A small version of simulate.py: the cut claim must not pass when there is no real cut."""
    rng, hits = np.random.default_rng(6), 0
    for _ in range(60):
        y, g, j, s, _ = world(rng, 100)
        f = s + 0.15 * rng.normal(size=len(s))      # noise only: a small loss, no 25% cut
        t = Test(y, g, j)
        hits += main_claims(t, t.model(s), t.model(f), finite=False)["cut_pass"]
    assert hits <= 3


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("ok", name, flush=True)
