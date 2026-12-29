"""The standard model S, the race signal, and the measures. Used unchanged on open and sealed loans."""
import warnings
import numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import SplineTransformer, StandardScaler
from data import FEATURES, DIRECTION

warnings.filterwarnings("ignore", category=FutureWarning)
GRID = np.round(np.r_[0, np.geomspace(1e-4, 1e-1, 61)], 7)
MONO = [DIRECTION.get(f, 0) for f in FEATURES]


def spline(C):
    return make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=5, degree=2, knots="uniform"),
                         StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def boost(leaves, rounds, mono=None, seed=0):
    return lgb.LGBMClassifier(num_leaves=leaves, n_estimators=rounds, learning_rate=.03, min_child_samples=100, subsample=.7,
                              subsample_freq=1, colsample_bytree=.6, reg_lambda=10, monotone_constraints=mono,
                              random_state=seed, n_jobs=1, verbose=-1)


def fit_risk(x, y, w, s):
    a = spline(s["C"]).fit(x, y, logisticregression__sample_weight=w)
    b = boost(s["leaves"], s["rounds"], MONO).fit(x, y, sample_weight=w)
    return lambda z: (a.predict_proba(z)[:, 1] + b.predict_proba(z)[:, 1]) / 2


def fit_signal(x, g, w, s):
    """P(Black | x)/P(Black) - P(White | x)/P(White)"""
    out = []
    for k in (1, 0):
        t = (g == k) * 1
        a = spline(s["C"]).fit(x, t, logisticregression__sample_weight=w)
        b = boost(s["leaves"], s["rounds"]).fit(x, t, sample_weight=w)
        out.append((a, b, np.average(t, weights=w)))
    p = [lambda z, a=a, b=b, q=q: (a.predict_proba(z)[:, 1] + b.predict_proba(z)[:, 1]) / 2 / q for a, b, q in out]
    return lambda z: p[0](z) - p[1](z)


def folds(strata, k=5, seed=0):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(strata)), strata))


def keep(score, w, share):
    o = np.argsort(-score, kind="stable")
    k = np.zeros(len(o), bool)
    k[o[np.cumsum(w[o]) <= share * w.sum()]] = True
    return k


def measure(kS, kF, y, g, w):
    r = lambda k, a: (w * k * (g == a)).sum() / (w * (g == a)).sum()
    gS, gF = r(kS, 0) - r(kS, 1), r(kF, 0) - r(kF, 1)
    return np.array([gS, gF, 1 - gF / gS, (w * kF * y).sum() / (w * kS * y).sum()])


def compare(sS, sF, y, g, w, share, draws=4000, seed=0):
    """Point figures and one-sided 95% limits; cutoffs are reset in every bootstrap draw."""
    pt, rng = measure(keep(sS, w, share), keep(sF, w, share), y, g, w), np.random.default_rng(seed)
    oS, oF, n, B = np.argsort(-sS, kind="stable"), np.argsort(-sF, kind="stable"), len(y), np.empty((draws, 4))
    for i in range(draws):
        v = w * np.bincount(rng.integers(0, n, n), minlength=n)
        k = []
        for o in (oS, oF):
            m = np.empty(n, bool)
            m[o] = np.cumsum(v[o]) <= share * v.sum()
            k.append(m)
        B[i] = measure(*k, y, g, v)
    q = lambda j, p: float(np.quantile(B[:, j], p))
    return dict(gap_S=pt[0], gap_F=pt[1], cut=pt[2], cut_low=q(2, .05), defaults=pt[3], defaults_high=q(3, .95),
                cut_90=[q(2, .05), q(2, .95)], defaults_90=[q(3, .05), q(3, .95)],
                passed=bool(q(2, .05) >= .25 and q(3, .95) < 1.05))
