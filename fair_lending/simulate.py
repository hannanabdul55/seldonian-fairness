"""Error rates of evaluate.py: how often a claim passes when the truth sits exactly at its limit.

Slow (tens of minutes); the unit tests are in test_pipeline.py.
Usage: python simulate.py [LENDERS ...]                  made-up test sets, 2,000 for each size
       python simulate.py --resample DATA.parquet S.txt F.txt [--site-built]    real lenders redrawn
A size with the letter i, such as 300i, has independent applicants instead of lender effects.
"""
import sys

import numpy as np
import pandas as pd

import prep
from evaluate import Test, finite_sample, main_claims, predict


def world(rng, lenders, clustered=True, mean_size=100):
    """Applicants of random lenders. F lifts Black scores, by an amount that varies by lender."""
    size = np.maximum(rng.lognormal(0, 1.2, lenders) / np.exp(0.72) * mean_size, 1).astype(int)
    j = np.repeat(np.arange(lenders), size)
    e = rng.normal(size=(4, lenders)) * clustered
    g = (rng.random(len(j)) < 0.15 * np.exp(0.6 * e[0] - 0.18)[j]).astype(int)
    noise = rng.normal(size=(3, len(j)))
    s = 0.5 * e[1][j] - 0.5 * g + noise[0]
    y = s + 0.3 * e[2][j] + 0.7 * noise[1] > -1.4
    f = s + g * (0.25 + 0.3 * e[3][j]) + 0.15 * noise[2]
    return y.astype(int), g, j, s, f


def truth(clustered=True, worlds=25, seed=1):
    """The true cut and accuracy loss, averaged over worlds of 40,000 lenders."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(worlds):
        y, g, j, s, f = world(rng, 40000, clustered)
        t = Test(y, g, j)
        r = main_claims(t, t.model(s), t.model(f), finite=False)
        out.append([r["cut"], -r["accuracy_diff"]])
    return np.mean(out, 0)


def false_passes(cut, acc, reps, lenders, clustered=True, seed=0):
    """How often each claim passes when the truth sits exactly at its limit (should be <= 5%)."""
    rng, hits = np.random.default_rng(seed), np.zeros(6)
    for _ in range(reps):
        y, g, j, s, f = world(rng, lenders, clustered)
        t = Test(y, g, j)
        ms, mf = t.model(s), t.model(f)
        r = main_claims(t, ms, mf, cut, acc, finite=False)
        plain = Test(y, g, np.arange(len(y)) % 1000)    # ignores lenders, for comparison
        q = main_claims(plain, plain.model(s), plain.model(f), cut, acc, finite=False)
        low = finite_sample(t, ms, mf)(cut, acc)
        hits += [r["cut_pass"], r["accuracy_pass"], q["cut_pass"], q["accuracy_pass"],
                 low[0] > 0, low[1] > 0]
    names = ["cut", "accuracy", "cut, lenders ignored", "accuracy, lenders ignored",
             "cut, finite-sample", "accuracy, finite-sample"]
    return dict(true_cut=cut, true_accuracy_loss=acc, **dict(zip(names, hits / reps)))


def resample(data, s_path, f_path, site_built, reps=1000, rows=300000, seed=0):
    """Redraw whole lenders, big ones included, from real data; the full data are the truth."""
    d = pd.read_parquet(data, columns=prep.FEATURES + ["y", "g", "lei"])
    if site_built:      # claim 4
        d = d[d["build"] == 0]
    d = d.sample(min(rows, len(d)), random_state=seed)
    s, f = predict(s_path, d, 2), predict(f_path, d, 2)
    y, g = d["y"].to_numpy(), d["g"].to_numpy()
    lender = np.unique(d["lei"].cat.codes, return_inverse=True)[1]
    t = Test(y, g, lender)
    truth = main_claims(t, t.model(s), t.model(f), finite=False)
    where = np.split(np.argsort(lender, kind="stable"), np.cumsum(np.bincount(lender))[:-1])
    rng, hits, est = np.random.default_rng(seed), np.zeros(2), []
    for _ in range(reps):
        pick = rng.integers(0, t.k, t.k)
        i = np.concatenate([where[k] for k in pick])
        u = Test(y[i], g[i], np.repeat(np.arange(t.k), [len(where[k]) for k in pick]))
        r = main_claims(u, u.model(s[i]), u.model(f[i]), truth["cut"], -truth["accuracy_diff"],
                        finite=False)
        hits += [r["cut_pass"], r["accuracy_pass"]]
        est.append([r["cut"], r["accuracy_diff"], r["cut_se"], r["accuracy_diff_se"]])
    est = np.array(est)
    return dict(truth_cut=truth["cut"], truth_accuracy_diff=truth["accuracy_diff"],
                false_pass_cut=hits[0] / reps, false_pass_accuracy=hits[1] / reps,
                real_spread=est[:, :2].std(0).tolist(), claimed_se=est[:, 2:].mean(0).tolist())


if __name__ == "__main__":
    if "--resample" in sys.argv:
        files = [a for a in sys.argv[1:] if not a.startswith("--")]
        print(resample(*files, "--site-built" in sys.argv))
    else:
        sizes, true = sys.argv[1:] or ["100", "300", "1000", "300i"], {}
        for size in sizes:
            clustered = not size.endswith("i")
            if clustered not in true:
                true[clustered] = truth(clustered)
            r = false_passes(*true[clustered], 2000, int(size.rstrip("i")), clustered)
            print(size, "lenders", {k: round(float(v), 4) for k, v in r.items()}, flush=True)
