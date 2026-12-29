"""Turn raw HMDA parquet into one compact table per year, with leaks removed.

Usage: python prep.py RAW_DIR OUT_DIR YEAR[,YEAR...] [STATE,STATE...]

Only facts known when someone applies are kept. Left out on purpose, because they are filled in
(or left blank) after the decision: reported loan-to-value (blank for 29% of denials and 6% of
approvals), rate and fees, underwriting-system and score names, who the loan is payable to,
preapproval. Loan-to-value is rebuilt as loan amount / property value for everyone, so a blank
cannot give the answer away. Remaining gaps are filled from similar applications without looking
at the outcome and without a "was missing" flag.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

from states import OPEN

DTI = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
CODES = {"loan_type": "1 2 3 4", "lien_status": "1 2", "occupancy_type": "1 2 3",
         "construction_method": "1 2", "manufactured_home_secured_property_type": "3 1 2",
         "manufactured_home_land_property_interest": "5 1 2 3 4", "total_units": "1 2 3 4",
         "submission_of_application": "1 2", "conforming_loan_limit": "C NC U"}
SHORT = {"manufactured_home_secured_property_type": "mh_secured",
         "manufactured_home_land_property_interest": "mh_land", "construction_method": "build",
         "submission_of_application": "channel", "conforming_loan_limit": "conforming",
         "total_units": "units", "occupancy_type": "occupancy", "lien_status": "lien"}
FEATURES = ["dti", "ltv", "loan_amount", "property_value", "income", "loan_term", "lti", "vti",
            "coapp"] + [SHORT.get(k, k) for k in CODES]
GROUPS = ["White", "Black", "Hispanic", "Asian", "Native American", "Pacific Islander",
          "Joint or multiple", "Not given"]


def groups(d):
    r, h = d["derived_race"], d["derived_ethnicity"]
    g = np.full(len(d), 7, np.int8)
    g[r.isin(["Joint", "2 or more minority races"]) | (h == "Joint")] = 6
    g[(r == "White") & (h == "Not Hispanic or Latino")] = 0
    g[r == "Asian"] = 3
    g[r == "American Indian or Alaska Native"] = 4
    g[r == "Native Hawaiian or Other Pacific Islander"] = 5
    g[(h == "Hispanic or Latino")] = 2
    g[r == "Black or African American"] = 1   # Black applicants of any ethnicity count here
    return g


def fill(x, col, rng):
    """Draw missing values from applications of the same type, size and build (no outcome used)."""
    size = pd.qcut(x["loan_amount"], 20, labels=False, duplicates="drop")
    key = (size * 100 + x["loan_type"].fillna(0) * 10 + x["build"].fillna(0)).to_numpy()
    v, bad = x[col].to_numpy(copy=True), x[col].isna().to_numpy()
    good = np.flatnonzero(~bad)
    good = good[np.argsort(key[good], kind="stable")]
    lo, hi = (np.searchsorted(key[good], key[bad], s) for s in ("left", "right"))
    empty = hi <= lo
    lo[empty], hi[empty] = 0, len(good)
    v[bad] = v[good[(lo + rng.random(bad.sum()) * (hi - lo)).astype(np.int64)]]
    x[col] = v


def snap_term(t):
    """Nearest standard term in months: 60, 120, 180, 240, 300 or 360."""
    return pd.Series(np.array([60, 120, 180, 240, 300, 360], "float32")[
        np.digitize(t, [90, 150, 210, 270, 330])], index=t.index)


def one(path):
    d = pd.read_parquet(path)
    ok = ((d["reverse_mortgage"] == "2") & (d["open-end_line_of_credit"] == "2")
          & (d["business_or_commercial_purpose"] == "2")
          & d["derived_dwelling_category"].isin(["Single Family (1-4 Units):Site-Built",
                                                "Single Family (1-4 Units):Manufactured"]))
    raw = len(d)
    d = d[ok].astype("string").reset_index(drop=True)
    x = pd.DataFrame()
    x["dti"] = pd.to_numeric(d["debt_to_income_ratio"].replace({k: str(v) for k, v in DTI.items()}),
                             errors="coerce").astype("float32")
    for c in ("loan_amount", "property_value", "income", "loan_term"):
        x[c] = pd.to_numeric(d[c], errors="coerce").astype("float32")
    for c, codes in CODES.items():
        x[SHORT.get(c, c)] = d[c].map({k: i for i, k in enumerate(codes.split())}).astype("float32")
    x["coapp"] = (d["co-applicant_age"] != "9999").astype("float32")
    x["reported_ltv"] = pd.to_numeric(d["loan_to_value_ratio"], errors="coerce").astype("float32")
    x["y"] = (d["action_taken"] != "3").astype("int8")
    x["g"] = groups(d)
    x["state"] = pd.Categorical([path.name[:2]] * len(d))
    x["lei"] = d["lei"]
    x["tract"] = d["census_tract"].fillna("")
    x["tract_minority"] = pd.to_numeric(d["tract_minority_population_percent"],
                                        errors="coerce").astype("float32")
    return x, raw


def build(raw_dir, year, states):
    parts, raw = zip(*(one(pathlib.Path(raw_dir) / f"{s}{year}.parquet") for s in states))
    x = pd.concat(parts, ignore_index=True)
    x["state"] = pd.Categorical(x["state"])
    miss = {c: [round(float(x.loc[x.y == k, c].isna().mean()), 4) for k in (0, 1)]
            for c in ("dti", "property_value", "income", "loan_term", "reported_ltv")}
    rng = np.random.default_rng(year)
    # non-positive or absurd incomes are entry errors: treat as missing
    x.loc[~x["income"].between(1, 100000), "income"] = np.nan
    x.loc[~x["property_value"].between(5000, 1e8), "property_value"] = np.nan
    x["_r"] = x["loan_amount"] / x["property_value"]
    for c in ("_r", "income", "dti", "loan_term"):
        fill(x, c, rng)
    # HMDA reports home values as the midpoint of a $10,000 band. Filled values must look the same,
    # or their odd digits would mark the blanks, which are mostly denials.
    est = np.floor(x["loan_amount"] / x.pop("_r") / 1e4) * 1e4 + 5e3
    x["property_value"] = x["property_value"].fillna(est).astype("float32")
    x["ltv"] = (100 * x["loan_amount"] / x["property_value"]).clip(0, 200).astype("float32")
    # Exact odd terms (276 months, 91% denied in 2023) may be set by the lender during the decision,
    # so only the standard length is an input. The reported term is kept for the audit.
    x["loan_term_raw"] = x["loan_term"]
    x["loan_term"] = snap_term(x["loan_term"])
    for c in FEATURES:
        if c in x and x[c].isna().any():
            x[c] = x[c].fillna(0)
    x["lti"] = (x["loan_amount"] / (1000 * x["income"])).clip(0, 50).astype("float32")
    x["vti"] = (x["property_value"] / (1000 * x["income"])).clip(0, 100).astype("float32")
    for c in ("lei", "tract"):
        x[c] = x[c].astype("category")
    return x, sum(raw), miss


if __name__ == "__main__":
    raw_dir, out = sys.argv[1], pathlib.Path(sys.argv[2])
    states = sys.argv[4].split(",") if len(sys.argv) > 4 else OPEN
    out.mkdir(parents=True, exist_ok=True)
    for year in map(int, sys.argv[3].split(",")):
        x, raw, miss = build(raw_dir, year, states)
        x.to_parquet(out / f"{year}.parquet", compression="zstd", index=False)
        rate = x.groupby("g")["y"].mean()
        print(year, "raw", raw, "kept", len(x), "approved", round(x.y.mean(), 4), "White",
              round(rate[0], 4), "Black", round(rate[1], 4), "missing [denied, approved]", miss, flush=True)
