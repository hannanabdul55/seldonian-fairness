"""Other ways to cut the gap, on the same split: train on 2022, compare on 2023.

Usage: python rivals.py OPEN_DIR {retrain,drop,linear,fairlearn} [--threads 2] [--site]

--site keeps site-built homes only.

Every method approves the same number of people. Each is compared with a plain model fitted to
the same rows, so a smaller training sample is not blamed on the method.
"""
import argparse
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fairgbm import approve, race_weights, sigmoid, summary
from prep import FEATURES
from recipe import SHARED, load

TREES = dict(SHARED, objective="binary", num_leaves=63, learning_rate=0.1)


def sample(open_dir, year, n, seed, site):
    X, e = load(open_dir, [year], ("y", "g"))
    keep = np.flatnonzero(X[:, FEATURES.index("build")] == 0) if site else np.arange(len(X))
    i = np.random.default_rng(seed).permutation(keep)[:n]
    return X[i], e["y"][i], e["g"][i]


def compare(name, z, y, g, base=None, share=None):
    r = summary(approve(z, int(y.sum() if share is None else share * len(y))), y, g)
    more = ""
    if base:
        more = f"cut {100 * (1 - r['gap'] / base['gap']):6.2f}%  accuracy " \
               f"{100 * (r['acc'] - base['acc']):+.3f} pt"
    print(f"{name:38s} acc {100 * r['acc']:.3f} gap {100 * r['gap']:.3f} pt  {more}", flush=True)
    return r


def retrain(tr, va, threads, tries=10):
    """Best of ten plain retrains: chosen on half of 2023, measured on the other half."""
    (X, y, g), (Xv, yv, gv) = tr, va
    ds = lgb.Dataset(X, y, feature_name=FEATURES, params=TREES, free_raw_data=False).construct()
    a, b = slice(0, len(yv) // 2), slice(len(yv) // 2, None)
    got = []
    for k in range(tries):
        z = lgb.train(dict(TREES, seed=k, num_threads=threads), ds, 200).predict(Xv)
        got.append([summary(approve(z[h], int(yv[h].sum())), yv[h], gv[h]) for h in (a, b)])
    first = got[0]
    fine = [r for r in got if r[0]["acc"] >= first[0]["acc"] - 0.0005]
    best = min(fine, key=lambda r: r[0]["gap"])
    for h, name in enumerate(("half used to choose", "other half")):
        gaps = np.array([r[h]["gap"] for r in got])
        print(f"best of {tries}, {name}: cut {100 * (1 - best[h]['gap'] / first[h]['gap']):.2f}%  "
              f"accuracy {100 * (best[h]['acc'] - first[h]['acc']):+.3f} pt; gaps "
              f"{100 * gaps.min():.3f} to {100 * gaps.max():.3f} pt", flush=True)


def drop(tr, va, threads):
    """Leave out one input at a time, then the usual suspects together."""
    (X, y, g), (Xv, yv, gv) = tr, va
    base = {}

    def go(name, out):
        keep = [i for i, f in enumerate(FEATURES) if f not in out]
        z = lgb.train(dict(TREES, num_threads=threads), lgb.Dataset(X[:, keep], y),
                      150).predict(Xv[:, keep])
        for share in (None, 0.8):
            r = compare(name + (" at 80%" if share else ""), z, yv, gv, base.get(share), share)
            base.setdefault(share, r)
    go("plain", ())
    for f in FEATURES:
        go(f"without {f}", (f,))
    go("without property value, ltv, vti", ("property_value", "ltv", "vti"))
    go("without income, lti, vti", ("income", "lti", "vti"))


def linear(tr, va, threads):
    """Logistic model with the smoothed gap priced into the fit (in the spirit of Gillis et al.)."""
    (X, y, g), (Xv, yv, gv) = tr, va
    def raw(X):
        d = pd.DataFrame(X, columns=FEATURES)
        for c in ("loan_amount", "property_value", "income", "lti", "vti"):
            d[c] = np.log(d[c].clip(1e-3))
        codes = ["loan_type", "occupancy", "mh_secured", "mh_land", "units", "conforming"]
        hot = {f"{c}{v}": (d[c] == v).astype("float32") for c in codes for v in (1, 2, 3)}
        bend = {f"{c}>{k}": (d[c] - k).clip(0) for c, k in (("dti", 43), ("dti", 50), ("ltv", 80),
                                                           ("ltv", 95))}
        return pd.concat([d.drop(columns=codes), pd.DataFrame(hot), pd.DataFrame(bend)], axis=1
                         ).to_numpy(np.float32)
    A, B = raw(X), raw(Xv)
    m, sd = A.mean(0), A.std(0) + 1e-6
    A, B = (np.c_[(M - m) / sd, np.ones(len(M))].astype(np.float32) for M in (A, B))
    s, q, tau, w = race_weights(g), 1 - y.mean(), 0.3, np.zeros(A.shape[1])
    b = b8 = None
    for lam in (0, 0.01, 0.02, 0.04, 0.08):
        def loss(w):
            z = A @ w
            p, u = sigmoid(z), sigmoid((z - np.quantile(z[::10], q)) / tau)
            f = np.mean(np.logaddexp(0, z) - y * z) + lam * np.mean(s * u) + 1e-6 * w @ w
            return f, A.T @ ((p - y + lam * s * u * (1 - u) / tau) / len(y)) + 2e-6 * w
        w = minimize(loss, w, jac=True, method="L-BFGS-B", options=dict(maxiter=150)).x
        r = compare(f"linear, gap price {lam}", B @ w, yv, gv, b)
        r8 = compare(f"linear, gap price {lam} at 80%", B @ w, yv, gv, b8, 0.8)
        b, b8 = b or r, b8 or r8


def fairlearn(tr, va, threads):
    from fairlearn.postprocessing import ThresholdOptimizer
    from fairlearn.reductions import DemographicParity, ExponentiatedGradient
    warnings.filterwarnings("ignore")
    (X, y, g), (Xv, yv, gv) = [(X[k], y[k], g[k]) for X, y, g in (tr, va) for k in [g <= 1]]
    print("White and Black applicants only:", len(y), "train,", len(yv), "test")

    def new():
        return lgb.LGBMClassifier(n_estimators=100, num_leaves=31, learning_rate=0.1,
                                  n_jobs=threads, min_child_samples=100, verbose=-1)
    plain = new().fit(X, y)
    p = plain.predict_proba(Xv)[:, 1]
    b = compare("plain, same rows", p, yv, gv)
    for eps in (0.05, 0.03):
        m = ExponentiatedGradient(new(), DemographicParity(difference_bound=eps), max_iter=10)
        m.fit(X, y, sensitive_features=g)
        own = np.random.default_rng(0).random(len(p)) < m._pmf_predict(Xv)[:, 1]
        r, q = summary(own, yv, gv), summary(approve(p, int(own.sum())), yv, gv)
        print(f"ExponentiatedGradient {eps}, its own decisions: approves {r['share']:.4f}, "
              f"cut {100 * (1 - r['gap'] / q['gap']):.2f}%  "
              f"accuracy {100 * (r['acc'] - q['acc']):+.3f} pt against plain", flush=True)
        z = sum(m.weights_[t] * m.predictors_[t].predict_proba(Xv)[:, 1]
                for t in range(len(m.predictors_)) if m.weights_[t] > 0)
        compare(f"ExponentiatedGradient {eps}, average score", z, yv, gv, b)
    # Needs each applicant's race when deciding, so it is a yardstick and not a usable model here.
    m = ThresholdOptimizer(estimator=plain, constraints="demographic_parity", prefit=True,
                           predict_method="predict_proba").fit(X, y, sensitive_features=g)
    r = summary(m.predict(Xv, sensitive_features=gv, random_state=0) == 1, yv, gv)
    q = summary(approve(p, int(r["share"] * len(p))), yv, gv)
    print(f"ThresholdOptimizer (reads race): cut {100 * (1 - r['gap'] / q['gap']):.2f}%  accuracy "
          f"{100 * (r['acc'] - q['acc']):+.3f} pt against plain at its count; "
          f"approves {r['share']:.4f}, acc {100 * r['acc']:.3f}, gap {100 * r['gap']:.3f} pt")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("open_dir")
    a.add_argument("what", choices=["retrain", "drop", "linear", "fairlearn"])
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--site", action="store_true")
    a = a.parse_args()
    n = dict(retrain=600000, drop=300000, linear=500000, fairlearn=250000)[a.what]
    train = sample(a.open_dir, 2022, n, 0, a.site)
    test = sample(a.open_dir, 2023, 1000000, 1, a.site)
    globals()[a.what](train, test, a.threads)
