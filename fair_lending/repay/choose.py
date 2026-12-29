"""Choose every setting on the open loans.   python choose.py DIR"""
import json, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, roc_auc_score
from data import FEATURES
from model import *

CS, TREES = [.001, .003, .01, .03, .1], [(l, r) for l in (4, 8) for r in (50, 100, 200, 400)]


def oof(make, x, t, w, fo):
    p = np.empty(len(t))
    for a, b in fo:
        m = make()
        kw = {"logisticregression__sample_weight": w[a]} if hasattr(m, "steps") else {"sample_weight": w[a]}
        p[b] = m.fit(x.iloc[a], t[a], **kw).predict_proba(x.iloc[b])[:, 1]
    return p


def tune(x, t, w, fo, mono):
    jobs = [("C", c, lambda c=c: spline(c)) for c in CS] + [("tree", v, lambda v=v: boost(*v, mono)) for v in TREES]
    ps = Parallel(4)(delayed(oof)(f, x, t, w, fo) for _, _, f in jobs)
    s = [log_loss(t, p, sample_weight=w) for p in ps]
    i, j = int(np.argmin(s[:len(CS)])), int(np.argmin(s[len(CS):]))
    return dict(C=CS[i], leaves=TREES[j][0], rounds=TREES[j][1]), dict(spline=s[i], trees=s[len(CS) + j])


def cross(x, y, g, w, cfg, fo):
    def one(a, b):
        X, Z = x.iloc[a], x.iloc[b]
        return fit_risk(X, y[a], w[a], cfg["risk"])(Z), fit_signal(X, g[a], w[a], cfg["signal"])(Z)
    p, r = np.empty(len(y)), np.empty(len(y))
    for (a, b), (u, v) in zip(fo, Parallel(4)(delayed(one)(a, b) for a, b in fo)):
        p[b], r[b] = u, v
    return p, r


def main(d):
    o = pd.read_parquet(f"{d}/open.parquet")
    x, y, g, w = o[FEATURES], o.y.to_numpy(), o.g.to_numpy(), o.w.to_numpy()
    fo = folds(y * 10 + g)
    risk, lr = tune(x, y, w, fo, MONO)
    sig, ls = tune(x, (g == 1) * 1, w, fo, None)
    cfg = dict(risk=risk, signal=sig)
    p, r = cross(x, y, g, w, cfg, fo)
    kS, table = keep(-p, w, .9), []
    for m in GRID:
        kF = keep(-p + m * r, w, .9)
        q = measure(kS, kF, y, g, w)
        table.append([float(m), q[2], q[3], (w * kF * p).sum() / (w * kS * p).sum()])
    cfg["m"] = next((t[0] for t in table if t[1] >= .33), None)
    ok = o.score_min.notna().to_numpy()
    cfg["open"] = dict(loans=len(o), defaults=int(y.sum()), black=int((g == 1).sum()), auc=roc_auc_score(y, p, sample_weight=w),
                       auc_score_only=roc_auc_score(y[ok], -o.score_min[ok], sample_weight=w[ok]), auc_same=roc_auc_score(y[ok], p[ok], sample_weight=w[ok]),
                       log_loss_risk=lr, log_loss_signal=ls)
    json.dump(dict(cfg, curve=table), open(f"{d}/settings.json", "w"), indent=1)
    print(json.dumps(cfg, indent=1))
    print("m, cut, defaults ratio (seen), defaults ratio (expected)")
    for t in table[::4]:
        print("%.5f  %6.1f%%  %.3f  %.3f" % (t[0], 100 * t[1], t[2], t[3]))


if __name__ == "__main__":
    main(sys.argv[1])
