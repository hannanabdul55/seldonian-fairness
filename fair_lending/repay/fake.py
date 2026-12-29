"""Made-up loans in the layout of the real file, only for finding bugs.   python fake.py out.csv [n]"""
import sys
import numpy as np, pandas as pd

def make(n=62359, seed=0, rate=.013):
    r = np.random.default_rng(seed); u = r.random(n)
    race = np.select([u < .839, u < .905, u < .967], [1, 2, 3], 4); b = race == 2
    sc = np.clip(r.normal(750 - 45 * b, 65), 300, 850).round(); two = r.random(n) < .52 - .15 * b
    d = pd.DataFrame(dict(NSMOID=np.arange(n) + 100001, analysis_weight=np.clip(r.lognormal(7.1, .45, n), 395, 7114), score_orig_r=sc))
    d["score_orig_s"] = np.where(two, np.clip(sc + r.normal(0, 40, n), 300, 850).round(), -2)
    for k in ("o1", "o2", "o3"): d["score_orig_" + k] = -2
    d["ltv"] = np.clip(r.normal(76 + 9 * b, 18), 5, 125).round(); d["cltv"] = d.ltv
    d["dti"] = np.clip(r.normal(36 + 3 * b, 11), 1, 100).round(); d["pti"] = np.clip(d.dti * .6, 0, 100)
    d["loan_amount_cat"], d["x83"] = r.integers(1, 10, n), r.integers(1, 7, n)
    d["term"], d["borrower_num"] = r.choice([15, 20, 30], n, p=[.15, .05, .8]), 1 + two
    d["first_mort_r"], d["jumbo"], d["cashout"] = r.integers(1, 3, n), 2, r.choice([1, 2], n, p=[.18, .82])
    d["x33"], d["loan_type"] = r.choice([1, 2], n), np.where(r.random(n) < .12 + .3 * b, 2, 1)
    d["x60"], d["x66"], d["x79ra"], d["x78r"], d["x77r"] = r.choice([1, 2, 3, 4, 5], n), r.choice([1, 3, 5], n, p=[.9, .05, .05]), r.choice([1, 3, 5], n), race, r.choice([1, 2], n, p=[.09, .91])
    eta = -.016 * (sc - 750) + .02 * (d.ltv - 76) + .02 * (d.dti - 36); c = -8.
    for _ in range(60): c += np.log(rate / (1 / (1 + np.exp(-c - eta))).mean()) * .7
    y = r.random(n) < 1 / (1 + np.exp(-c - eta))
    for q in ("0320", "1220", "0925"):
        d["perf_status_" + q] = np.where(y & (r.random(n) < .4), "3", "C"); d["forb" + q] = 2
    d.loc[y, "perf_status_0320"] = "4"
    return d, y

if __name__ == "__main__":
    make(*(int(v) for v in sys.argv[2:]))[0].to_csv(sys.argv[1], index=False)
