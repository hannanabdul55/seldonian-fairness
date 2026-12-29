"""Split the survey file into an open and a sealed part.   python data.py nsmo.csv OUTDIR"""
import hashlib, sys
import numpy as np, pandas as pd

SEED, OPEN = "repay-2026-12-29", .30
FEATURES = ["score_min", "score_max", "ltv", "cltv", "dti", "pti", "loan_amount_cat", "income_cat", "term",
            "borrower_num", "first_mortgage", "jumbo", "fha", "va", "usda", "purchase", "cashout", "manufactured",
            "units_2_4", "condo", "second_home", "rental", "self_employed"]
# +1: a larger value may only raise the predicted chance of default; -1: only lower it.
DIRECTION = dict(score_min=-1, score_max=-1, ltv=1, cltv=1, dti=1, pti=1, income_cat=-1)
GROUPS = ["White", "Black", "Hispanic", "Asian", "Other"]
BAD = set("345689")


def is_open(ids):
    return np.array([int(hashlib.sha256(f"{SEED}:{int(i)}".encode()).hexdigest()[:8], 16) / 2**32 < OPEN for i in ids])


def inputs(d):
    na = lambda c: d[c].where(d[c] >= 0).astype(float)
    s = pd.concat([d[f"score_orig_{k}"].where(d[f"score_orig_{k}"] >= 300) for k in ("r", "s", "o1", "o2", "o3")], axis=1)
    x = pd.DataFrame(index=d.index)
    x["score_min"], x["score_max"] = s.min(axis=1), s.max(axis=1)
    for c in ("ltv", "cltv", "dti", "pti", "loan_amount_cat", "term", "borrower_num"):
        x[c] = na(c)
    x["income_cat"] = na("x83")
    x["first_mortgage"] = (d.first_mort_r == 1) * 1.
    x["jumbo"], x["cashout"], x["purchase"] = (d.jumbo == 1) * 1., (d.cashout == 1) * 1., (d.x33 == 1) * 1.
    x["fha"], x["va"], x["usda"] = [(d.loan_type == k) * 1. for k in (2, 3, 4)]
    x["manufactured"], x["units_2_4"], x["condo"] = (d.x60 == 2) * 1., (d.x60 == 4) * 1., (d.x60 == 5) * 1.
    x["second_home"], x["rental"] = d.x66.isin([3, 4]) * 1., (d.x66 == 5) * 1.
    x["self_employed"] = d.x79ra.isin([1, 2]) * 1.
    return x[FEATURES]


def labels(d):
    perf = d[[c for c in d if c.startswith("perf_status_")]].astype(str).apply(lambda c: c.str.strip().str[:1])
    forb = d[[c for c in d if c.startswith("forb0") or c.startswith("forb1")]]
    y = perf.isin(BAD).any(axis=1).to_numpy()
    r, h = d.x78r.to_numpy(), d.x77r.to_numpy() == 1
    g = np.select([h, r == 1, r == 2, r == 3], [2, 0, 1, 3], 4)
    return pd.DataFrame(dict(y=y * 1, y_forb=(y | (forb == 1).any(axis=1).to_numpy()) * 1, g=g), index=d.index)


def main(src, out):
    d = pd.read_csv(src, low_memory=False)
    d.columns = d.columns.str.lower()
    assert d.nsmoid.is_unique
    x, l = inputs(d), labels(d)
    x["w"], x["id"] = d.analysis_weight / d.analysis_weight.mean(), d.nsmoid
    o = is_open(d.nsmoid)
    x[o].join(l[o]).to_parquet(f"{out}/open.parquet")
    x[~o].to_parquet(f"{out}/sealed_inputs.parquet")
    l[~o].to_parquet(f"{out}/sealed_labels.parquet")
    print(f"open {o.sum():,}, sealed {(~o).sum():,}")


if __name__ == "__main__":
    main(*sys.argv[1:])
