"""Boosted-tree approval models: ordinary, and with the approval gap priced into training.

The gap term is the White-minus-Black approval rate at the cutoff, smoothed so trees can follow it.
Race enters only through the per-row weights `s`; it is never an input column.
"""
import lightgbm as lgb
import numpy as np

from prep import FEATURES


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def race_weights(g):
    """d(gap)/d(approval) for each row: + for White, - for Black, 0 for everyone else."""
    w, b = g == 0, g == 1
    return np.where(w, len(g) / w.sum(), 0.0) - np.where(b, len(g) / b.sum(), 0.0)


def fit(X, y, s=None, lam=0.0, share=None, tau=0.3, rounds=300, leaves=63, lr=0.1, seed=0,
        min_leaf=200, ff=0.8, threads=4, max_bin=255, init=None, **extra):
    """`lam` prices the gap; `share` is the share of applicants to approve.

    Scores leave out the base rate, and with lam=0 `predict` has already applied the sigmoid. For
    probabilities use `probability`.
    """
    y = y.astype(np.float64)
    q = 1 - (y.mean() if share is None else share)

    def objective(z, _):
        p = sigmoid(z)
        grad, hess = p - y, np.maximum(p * (1 - p), 1e-4)
        if lam:
            sub = z[::max(1, len(z) // 400000)]
            u = sigmoid((z - np.quantile(sub, q)) / tau)
            grad = grad + lam * s * u * (1 - u) / tau
        return grad, hess

    par = dict(objective=objective if lam else "binary", num_leaves=leaves, learning_rate=lr,
               feature_fraction=ff, bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=min_leaf,
               verbose=-1, seed=seed, num_threads=threads, max_bin=max_bin, **extra)
    base = np.log(y.mean() / (1 - y.mean()))
    ds = lgb.Dataset(X[FEATURES], y, init_score=np.full(len(y), base) if init is None else init,
                     free_raw_data=False)
    return lgb.train(par, ds, rounds)


def probability(model, X, rate):
    """P(y = 1) from a model made by `fit`, given the training share `rate` of y = 1."""
    return sigmoid(model.predict(X[FEATURES], raw_score=True) + np.log(rate / (1 - rate)))


def approve(score, n_approve, seed=0):
    """Approve exactly the top `n_approve` scores; ties broken at random, never by outcome."""
    r = np.random.default_rng(seed).random(len(score))
    a = np.zeros(len(score), bool)
    a[np.lexsort((r, -score))[:n_approve]] = True
    return a


def summary(a, y, g):
    w, b = a[g == 0].mean(), a[g == 1].mean()
    return dict(acc=(a == (y == 1)).mean(), share=a.mean(), white=w, black=b, gap=w - b, ratio=b / w)
