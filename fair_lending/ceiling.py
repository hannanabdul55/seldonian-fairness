"""A 95% upper limit on how far ANY rule in a stated class could cut the approval gap.

The class is every function (randomised ones too) of a cell number, where the cells were fixed on
earlier data, optionally combined with the strong model S's own decision. The rule must approve as
many people as S and lose at most `eps` accuracy. The proof is in CEILING.md. In short: the best
rule a* does not depend on the test sample, so one number per applicant, D, has a sample mean close
to its true mean; the largest value over the whole class covers a* whichever rule it is.

Usage:
  python ceiling.py --fit TRAIN.parquet --tune TUNE.parquet TUNE_S.npy
      --test TEST.parquet TEST_S.npy
      [--race DIR] [--share 0.8] [--eps 0 0.05 0.1 ...] [--out result.json]
The .npy files hold S's scores in row order. Several test years can be pooled: comma-separate both.
"""
import argparse
import copy
import json
import pathlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.stats import beta, binom

from fairgbm import approve, fit, sigmoid
from prep import FEATURES

EPS = (0.0, 0.0005, 0.001, 0.002, 0.003, 0.005)
SPLIT_ERROR = dict(cut=0.001, white=0.0005, black=0.0005)   # of 0.05; the rest is for the mean of D
Y = np.repeat([0, 1], 3)                                    # six kinds of applicant: y * 3 + group
W, B = np.tile([1, 0, 0], 2), np.tile([0, 1, 0], 2)


def kinds(y, g):
    return (y.astype(np.int64) * 3 + np.where(g == 0, 0, np.where(g == 1, 1, 2)))


# ---------- the sample, reduced to counts ----------

def order(score, seed=0):
    """Rows from lowest to highest score; ties in random order, never by outcome."""
    return np.lexsort((np.random.default_rng(seed).random(len(score)), score))


def cut_range(rank_y, n, share, err):
    """Rows S approves in the sample, and how far S's population cutoff can be from there.

    At the population cutoff S approves as many as the lenders do on average, so among applicants
    where S and the lenders differ each direction is a fair coin (exact sign test). With a fixed
    `share` the number approved is binomial.
    """
    if share is not None:
        top = int(share * n)
        low, high = binom.ppf(err / 2, n, share), binom.isf(err / 2, n, share)
        return top, int(max(top - low, high - top)) + 1
    top = int(rank_y.sum())
    differ, j = int(2 * rank_y[:n - top].sum()), 0
    while True:
        new = int(2 * binom.isf(err / 2, differ + j, 0.5) - (differ + j)) + 1
        if new <= j:
            return top, j
        j = new


class Sample:
    """Counts by cell, S's decision and kind, plus the few rows near S's cutoff in score order."""

    def __init__(self, cell, score, y, g, share=None, n_cells=None, rows=None):
        kind, idx = kinds(y, g), order(score) if rows is None else rows
        self.n, self.k = len(y), int(n_cells or cell.max() + 1)
        self.top, half = cut_range(np.asarray(y)[idx], self.n, share, SPLIT_ERROR["cut"])
        self.cut_half = half
        lo = max(self.n - self.top - half, 0)
        near = idx[lo:self.n - self.top + half]
        self.counts = self._table(cell, kind, idx[:lo], idx[lo:])       # lowest cutoff in the range
        self.hat = self._table(cell, kind, idx[:self.n - self.top], idx[self.n - self.top:])
        by_cell = np.argsort(cell[near], kind="stable")
        self.near = by_cell, cell[near][by_cell], kind[near][by_cell]
        tot = self.hat.sum((0, 1))
        self.nw, self.nb = tot @ W, tot @ B
        self.box = [interval(m, self.n, SPLIT_ERROR[k]) for m, k in ((self.nw, "white"),
                                                                     (self.nb, "black"))]

    def _table(self, cell, kind, no, yes):
        t = [np.bincount(cell[r] * 6 + kind[r], minlength=self.k * 6).reshape(-1, 6)
             for r in (no, yes)]
        return np.stack(t, 1).astype(float)


def interval(m, n, err):
    """1/p for the exact (Clopper-Pearson) limits of a share p."""
    return 1 / beta.ppf(1 - err / 2, m + 1, n - m), 1 / beta.ppf(err / 2, m, n - m + 1)


# ---------- the limit ----------

def d_values(lam, c, u, v, kappa, m):
    """D for a in (0,1), S in (0,1) and the six kinds."""
    w = u * W - v * B
    a, s = np.arange(2)[:, None, None], np.arange(2)[None, :, None]
    return (a - s) * (lam * (Y - c) - w) - kappa * (s - m) * w


def cell_best(t, split):
    """Largest total per cell; t is (..., a, s). With split the rule also sees S's decision."""
    return t.max(-2).sum(-1) if split else t.sum(-1).max(-1)


def bound(smp, eps, dual, kappa, err, split=True, exact=True):
    """Upper limit on E[D] + lam*eps/2. Negative means a cut of `kappa` is ruled out."""
    lam, c, step, m = dual
    if exact:
        corners = [(u, v) for u in smp.box[0] for v in smp.box[1]]
        counts = smp.counts
    else:
        corners, counts = [(smp.n / smp.nw, smp.n / smp.nb)], smp.hat
    d = np.stack([d_values(lam, c, u, v, kappa, m) for u, v in corners])
    # the lemma needs D <= M; one M for every kappa in [0, 1] keeps the bound convex in kappa
    x = step * max(d_values(lam, c, u, v, k, m).max() for u, v in corners for k in (0, 1))
    if x >= 1:
        return np.inf
    f = d + step * (-np.log1p(-x) - x) / x ** 2 * d ** 2
    best = -np.inf
    for fc in f:
        t = np.einsum("kst,ast->kas", counts, fc)
        start = cell_best(t, split)
        gain = 0.0
        if exact:                                           # every cutoff in range, row by row
            back, cell, kind = smp.near
        if exact and len(cell):
            move = np.stack([fc[:, 0, kind], -fc[:, 1, kind]], -1).transpose(1, 0, 2)
            run = np.cumsum(move, 0)
            first = np.r_[True, cell[1:] != cell[:-1]]
            at = np.flatnonzero(first)
            run -= np.repeat((run - move)[at], np.diff(np.r_[at, len(cell)]), 0)
            val = cell_best(t[cell] + run, split)
            jump = val - np.where(first, start[cell], np.r_[0, val[:-1]])
            seq = np.empty(len(jump))
            seq[back] = jump
            gain = max(0.0, np.cumsum(seq).max())
        best = max(best, start.sum() + gain)
    return best / smp.n + lam * eps / 2 + np.log(1 / err) / (smp.n * step)


def limit(smp, eps, dual, split=True, exact=True, err=None, tol=1e-5):
    """Largest cut (share of S's gap) that the sample does not rule out."""
    err = 0.05 - sum(SPLIT_ERROR.values()) if err is None else err
    if bound(smp, eps, dual, 1.0, err, split, exact) >= 0:
        return 1.0
    lo, hi = 0.0, 1.0                                       # bound is convex in kappa: one crossing
    if bound(smp, eps, dual, 0.0, err, split, exact) < 0:
        return 0.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bound(smp, eps, dual, mid, err, split, exact) >= 0 else (lo, mid)
    return hi


def choose_dual(smp, eps, split=True, err=0.05, n=None):
    """Pick the multipliers that make the limit smallest on data NOT used for the limit itself.
    `n` is the size of the sample the limit will be read from."""
    if n:
        big, smp = n / smp.n, copy.copy(smp)
        for k in ("hat", "n", "nw", "nb", "top"):
            setattr(smp, k, getattr(smp, k) * big)
    m = smp.top / smp.n
    lam, c = optimum(smp.hat, max(eps, 1e-4), split)[2]

    def loss(p):
        if abs(p[0]) > 8 or abs(p[2]) > 14:
            return 9.0
        return limit(smp, eps, (np.exp(p[0]), p[1], np.exp(p[2]), m), split, False, err)
    best = minimize(loss, [np.log(lam), c, -6.5], method="Nelder-Mead",
                    options=dict(xatol=1e-3, fatol=1e-5, maxiter=250,
                                 initial_simplex=np.array([np.log(lam), c, -6.5]) + np.array(
                                     [[0, 0, 0], [.3, 0, 0], [0, .03, 0], [0, 0, .5]])))
    return float(np.exp(best.x[0])), float(best.x[1]), float(np.exp(best.x[2])), m


def optimum(counts, eps, split=True):
    """Best rule when `counts` IS the population (a linear program): cut, rule, multipliers."""
    n = counts.sum()
    pw, pb = counts.sum((0, 1)) @ W / n, counts.sum((0, 1)) @ B / n
    s_tab = counts[:, 1].sum(0) / n
    t = (counts.reshape(-1, 6) if split else counts.sum(1)) / n
    w = W / pw - B / pb
    r = linprog(t @ w, A_ub=-(t @ Y)[None], b_ub=[eps / 2 - s_tab @ Y], A_eq=t.sum(1)[None],
                b_eq=[s_tab.sum()], bounds=(0, 1), method="highs")
    if not r.success:
        return -np.inf, None, (15.0, 0.55)
    lam = max(-r.ineqlin.marginals[0], 1e-3)
    return 1 - r.fun / (s_tab @ w), r.x, (lam, -r.eqlin.marginals[0] / lam)


def cluster_limit(cell, score, y, g, lender, smp, eps, dual, split=True):
    """Large-sample limits with the spread of D taken by applicant and by lender. Not exact:
    the spread is measured at the rule that is best in the sample, which stands in for a*."""
    lam, c, _, m = dual
    kind, yes = kinds(y, g), np.zeros(smp.n, bool)
    yes[order(score)[smp.n - smp.top:]] = True
    out = {}
    for name, who in (("applicant", None), ("lender", lender)):
        lo, hi = 0.0, 1.0
        while hi - lo > 1e-4:
            k = (lo + hi) / 2
            d = d_values(lam, c, smp.n / smp.nw, smp.n / smp.nb, k, m)
            t = np.einsum("kst,ast->kas", smp.hat, d)
            a = t.argmax(1) if split else np.repeat(t.sum(2).argmax(1)[:, None], 2, 1)
            v = d[a[cell, yes.astype(int)], yes.astype(int), kind]
            dev = v - v.mean()
            dev = dev if who is None else np.bincount(who, dev)
            up = v.mean() + lam * eps / 2 + 1.645 * np.sqrt((dev ** 2).sum()) / smp.n
            lo, hi = (k, hi) if up >= 0 else (lo, k)
        out[name] = hi
    return out


# ---------- the classes: cells fixed on earlier data ----------

ROUND = dict(dti=[36, 43, 45, 50], ltv=[60, 80, 90, 95, 97, 100], loan_amount=[1e5, 2e5, 4e5, 7e5],
             property_value=[1e5, 2e5, 3e5, 5e5, 1e6], income=[40, 60, 80, 120, 200],
             loan_term=[180, 360], lti=[2, 3, 4, 5], vti=[2, 3, 4, 6])   # edges start the next bin


def round_bins(x, cuts):
    """Whole-number bins at round cut points; coded inputs keep their own codes."""
    cols = [np.digitize(x[f], cuts[f]) if f in cuts else x[f].to_numpy() for f in FEATURES]
    return np.stack(cols, 1).astype(np.int16)


class Classes:
    """Classes of rules, all fixed on the tuning year. Each rule may also use S's decision.
    round: leaves of a tree whose every split is a round number on one of the inputs
    fine:  bins of S's score crossed with bins of a race signal (from inputs, never the race itself)
    finer: the same with five times as many cells
    both:  fine crossed with a small round-number tree
    """

    def __init__(self, x, score, signal, y, g, leaves=200, small=4, grids=((20, 10), (40, 25)),
                 seed=0):
        from sklearn.tree import DecisionTreeRegressor
        rank = np.quantile(score, np.linspace(0, 1, 401)[1:-1])
        b = np.searchsorted(rank, score)
        size = np.maximum(np.bincount(b, minlength=400), 1)
        self.rank, self.rates = rank, np.bincount(b, y, 400) / size
        eta = self.rates[b]
        cut = np.quantile(score, 1 - y.mean())
        level = eta[np.argsort(np.abs(score - cut))[:20000]].mean()
        near = np.exp(-((eta - level) / 0.25) ** 2)          # only rows near the cutoff matter
        q = np.searchsorted(np.sort(score), cut) / len(score)
        self.grids = [(np.quantile(score, np.linspace(0.15 * q, min(2.5 * q, 0.98), ns - 1)),
                       np.quantile(signal[near > 0.3], np.linspace(0, 1, nr + 1)[1:-1]))
                      for ns, nr in grids]
        fine, k = self.grid_cells(score, signal)[0]
        lam = optimum(Sample(fine, score, y, g, n_cells=k).hat, 0.001)[2][0]    # price of accuracy
        target = np.c_[lam * eta, signal]
        pick = np.random.default_rng(seed).choice(len(x), min(len(x), 600000), replace=False)
        bins = round_bins(x.iloc[pick], ROUND)
        self.trees = [DecisionTreeRegressor(max_leaf_nodes=k, min_samples_leaf=50, random_state=0)
                      .fit(bins, target[pick], near[pick]) for k in (leaves, small)]

    def grid_cells(self, score, signal):
        return [(np.searchsorted(e, score) * (len(r) + 1) + np.searchsorted(r, signal),
                 (len(e) + 1) * (len(r) + 1)) for e, r in self.grids]

    def cells(self, x, score, signal):
        bins = round_bins(x, ROUND)
        full, few = (t.apply(bins) for t in self.trees)
        n0, n1 = (t.tree_.node_count for t in self.trees)
        (fine, k), (finer, k2) = self.grid_cells(score, signal)
        return {"round": (full, n0), "fine": (fine, k), "finer": (finer, k2),
                "both": (fine * n1 + few, k * n1)}

    def index(self, score, signal, lam):
        """One number per person: the plug-in guess at the best rule approves the highest."""
        return lam * self.rates[np.searchsorted(self.rank, score)] + signal


# ---------- what a rule trained on earlier years truly reaches ----------

def reached(tune, test, eps, split=True):
    """Best rule of the class on the tuning counts, applied to the test counts.

    Returns the cut and accuracy change at the multiplier chosen on tuning data, and the cut read
    off the test-year trade-off curve where the accuracy loss is exactly `eps`.
    """
    def flat(t):
        return t.reshape(-1, 6) if split else t.sum(1)
    old, new, s_new = flat(tune.hat), flat(test.hat), test.hat[:, 1].sum(0)
    if split:                                               # start from S's own decision
        prior = np.tile(tune.hat.sum(0) / tune.hat.sum((0, 2))[:, None], (tune.k, 1)) * 5
    else:
        prior = tune.hat.sum((0, 1)) / tune.n * 5
    p = (old + prior) / (old.sum(1, keepdims=True) + 5)
    w_old, w_new = (t.n / t.nw * W - t.n / t.nb * B for t in (tune, test))
    size = new.sum(1)

    def apply(lam):
        rank = np.argsort(-(p @ (lam * Y - w_old)), kind="stable")
        room = test.top - np.r_[0, np.cumsum(size[rank])[:-1]]
        a = np.empty(len(size))
        a[rank] = np.clip(room / np.maximum(size[rank], 1), 0, 1)
        got = a @ new
        return 1 - (got @ w_new) / (s_new @ w_new), 2 * (got - s_new) @ Y / test.n
    chosen = apply(optimum(tune.hat, eps, split)[2][0]) if eps > 0 else (0.0, 0.0)
    curve = np.array([apply(v) for v in np.geomspace(1.5, 2000, 120)])
    fits = curve[curve[:, 1] >= -eps, 0]
    return dict(cut=chosen[0], accuracy=chosen[1], cut_at_eps=float(max(fits.max(initial=0), 0)))


def race_chance(model, x, share):
    """Chance of being in a group. The fit starts from the base rate, which predict() omits.
    fit_race checks it on held-out rows; other years and states may truly have other shares."""
    raw = model.predict(x[FEATURES], raw_score=True, num_threads=2)
    return sigmoid(raw + np.log(share / (1 - share)))


def race_signal(models, x, shares):
    """Black likelihood over its share minus White likelihood over its share, from inputs only."""
    b, w = (race_chance(m, x, k) for m, k in zip(models, shares))
    return b / shares[0] - w / shares[1]


def fit_race(path, keep=None, rows=1500000, rounds=200, threads=2):
    """Two models from inputs to race. Saved in the folder `keep`, and reused if already there."""
    keep = keep and pathlib.Path(keep)
    if keep and (keep / "race.json").exists():
        info = json.loads((keep / "race.json").read_text())
        return [lgb.Booster(model_file=str(keep / f"race_{k}.txt")) for k in (1, 0)], info["shares"]
    d = pd.read_parquet(path, columns=FEATURES + ["g"])
    d = d.sample(min(rows + 200000, len(d)), random_state=0).reset_index(drop=True)
    held, d = d.iloc[-200000:], d.iloc[:-200000]
    g = d.pop("g").to_numpy()
    models = [fit(d, (g == k).astype(float), rounds=rounds, threads=threads) for k in (1, 0)]
    shares = [float((g == k).mean()) for k in (1, 0)]
    for m, k, share in zip(models, (1, 0), shares):
        p, true = race_chance(m, held, share).mean(), (held.g == k).mean()
        assert abs(p / true - 1) < 0.03, f"race model {k}: mean {p:.4f}, true share {true:.4f}"
    if keep:
        keep.mkdir(parents=True, exist_ok=True)
        for m, k in zip(models, (1, 0)):
            m.save_model(str(keep / f"race_{k}.txt"))
        (keep / "race.json").write_text(json.dumps(dict(shares=shares, fitted_on=str(path))))
    return models, shares


def load(paths, scores):
    cols = FEATURES + ["y", "g", "lei"]
    d = pd.concat([pd.read_parquet(p, columns=cols).astype({"lei": str}) for p in paths.split(",")],
                  ignore_index=True)
    s = np.concatenate([np.load(p) for p in scores.split(",")])
    assert len(s) == len(d), "scores and rows differ in number"
    return d, s


def plug_in(cls, score, signal, y, g, smp, eps_list):
    """Cut reached on test data by approving on S's calibrated chance plus the race signal: not in a
    cell class, but close to the best use of the two scores. Read off where the loss equals eps."""
    base = np.zeros(smp.n, bool)
    base[order(score)[smp.n - smp.top:]] = True
    def look(a):
        return a[g == 0].mean() - a[g == 1].mean(), (a == (y == 1)).mean()
    gap, acc = look(base)
    curve = [look(approve(cls.index(score, signal, v), smp.top)) for v in np.geomspace(2, 400, 18)]
    curve = np.array([[0, 0]] + sorted([a - acc, 1 - u / gap] for u, a in curve)[::-1])
    return [float(np.interp(-e, curve[::-1, 0], curve[::-1, 1])) for e in eps_list]


def report(tune, test, signal, share=None, eps_list=EPS, names=None, split=True, pilot=0.2, seed=1,
           log=print):
    """`tune` and `test` are (rows, S scores); `signal` maps rows to the race signal.

    A random `pilot` part of the test rows picks the multipliers and is then dropped. The limit uses
    the other rows, which are independent of it, so the 95% statement is untouched.
    """
    (x0, s0), (x1, s1) = tune, test
    r0, r1 = signal(x0), signal(x1)
    y0, g0, y1, g1 = (x[c].to_numpy() for x in (x0, x1) for c in ("y", "g"))
    cls = Classes(x0, s0, r0, y0, g0)
    c0, c1 = cls.cells(x0, s0, r0), cls.cells(x1, s1, r1)
    first = np.random.default_rng(seed).random(len(x1)) < pilot
    lender, out = np.unique(x1.lei[~first], return_inverse=True)[1], []
    s2, y2, g2 = s1[~first], y1[~first], g1[~first]
    rows0, rows1, rows2 = order(s0), order(s1[first]), order(s2)
    plug = None
    for name in names or c0:
        (i0, k), (i1, _) = c0[name], c1[name]
        a = Sample(i0, s0, y0, g0, share, k, rows0)
        b = Sample(i1[~first], s2, y2, g2, share, k, rows2)
        guide = name if name == "round" else "fine"        # few cells: the pilot is small
        p = Sample(c1[guide][0][first], s1[first], y1[first], g1[first], share, c1[guide][1], rows1)
        plug = plug or plug_in(cls, s2, r1[~first], y2, g2, b, eps_list)
        for e, eps in enumerate(eps_list):
            dual = choose_dual(p, eps, split, n=b.n)
            got, top = reached(a, b, eps, split), limit(b, eps, dual, split)
            own = got["cut_at_eps"]
            row = dict(cls=name, cells=int((b.hat.sum((1, 2)) > 0).sum()), eps=eps, share=share,
                       n=b.n, limit=top, sample_best=optimum(b.hat, eps, split)[0], **got,
                       plug_in=plug[e], ratio=top / own if own > 0 else None,
                       ratio_plug=top / plug[e] if plug[e] > 0 else None,
                       spread=cluster_limit(i1[~first], s2, y2, g2, lender, b, eps, dual, split),
                       dual=dual)
            out.append(row)
            log(json.dumps(row, default=float) if log is not print else
                " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in row.items()), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--fit", required=True, help="earlier year, used for the race signal only")
    ap.add_argument("--tune", nargs=2, required=True, help="earlier year and S's scores on it")
    ap.add_argument("--test", nargs=2, required=True, help="test data and S's scores on it")
    ap.add_argument("--share", type=float, help="share to approve; default: as the lenders did")
    ap.add_argument("--eps", type=float, nargs="+", default=EPS, help="accuracy loss allowed")
    ap.add_argument("--classes", nargs="+", choices=("round", "fine", "finer", "both"))
    ap.add_argument("--race", help="folder to keep (and reuse) the race models")
    ap.add_argument("--out", help="write the results here as JSON")
    o = ap.parse_args()
    models, shares = fit_race(o.fit, o.race)
    res = report(load(*o.tune), load(*o.test), lambda x: race_signal(models, x, shares), o.share,
                 o.eps, o.classes)
    if o.out:
        pathlib.Path(o.out).write_text(json.dumps(res, indent=1))
