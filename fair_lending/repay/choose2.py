"""Setting for the second claim, chosen on the open loans after the first look at them.   python choose2.py DIR"""
import json, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from data import FEATURES
from model import *
from choose import cross

FRACTION = 43953 / 18406


def score_only(x):
    """Lowest credit score on the loan; ties broken by a fixed draw that ignores everything else."""
    return x.score_min.to_numpy() + np.random.default_rng(0).random(len(x)) * .5


def main(d):
    o, cfg = pd.read_parquet(f"{d}/open.parquet"), json.load(open(f"{d}/settings.json"))
    x, y, g, w = o[FEATURES], o.y.to_numpy(), o.g.to_numpy(), o.w.to_numpy()
    c, grid = score_only(x), np.round(np.arange(.026, .0361, .001), 4)
    pr = [cross(x, y, g, w, cfg, folds(y * 10 + g, seed=k)) for k in range(6)]
    def one(m):
        r = [compare(c, -p + m * s, y, g, w, .9, 300, k) for k, (p, s) in enumerate(pr)]
        a = lambda k: float(np.mean([v[k] for v in r]))
        sc, sd = [(a(k2) - a(k)) / 1.645 * z / FRACTION ** .5 for k, k2, z in (("cut", "cut_low", -1), ("defaults", "defaults_high", 1))]
        return dict(m=float(m), cut=a("cut"), defaults=a("defaults"), se_cut=sc, se_defaults=sd,
                    chance=float(norm.cdf((a("cut") - .25) / sc - 1.645) * norm.cdf((1.05 - a("defaults")) / sd - 1.645)))
    t = Parallel(4)(delayed(one)(m) for m in grid)
    for v in t: print("m %(m).5f  cut %(cut).3f (se %(se_cut).3f)  defaults %(defaults).3f (se %(se_defaults).3f)  chance %(chance).2f" % v)
    best = max(t, key=lambda v: v["chance"])
    cfg["m2"] = best["m"]
    json.dump(cfg, open(f"{d}/settings.json", "w"), indent=1)
    print("chosen", best)


if __name__ == "__main__":
    main(sys.argv[1])
