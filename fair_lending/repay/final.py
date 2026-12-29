"""Open the sealed loans once and measure.   python final.py DIR"""
import json, os, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from data import FEATURES, GROUPS, DIRECTION
from model import *
from choose2 import score_only


def score(o, s, cfg):
    """Each sealed loan is scored by models that never saw it. Also how often a worse application scores better."""
    x, y, g, w = s[FEATURES], s.y.to_numpy(), s.g.to_numpy(), s.w.to_numpy()
    def one(a, b):
        t = pd.concat([o, s.iloc[a]])
        X, Z = t[FEATURES], x.iloc[b]
        P = fit_risk(X, t.y.to_numpy(), t.w.to_numpy(), cfg["risk"])
        R = fit_signal(X, t.g.to_numpy(), t.w.to_numpy(), cfg["signal"])
        p, r, bad = P(Z), R(Z), {}
        for f, step in dict(score_min=-20, dti=5, ltv=5).items():
            V = Z.copy(); V[f] += step
            q = P(V)
            bad[f] = [np.sum(q < p - 1e-12), np.sum(-q + cfg["m"] * R(V) > -p + cfg["m"] * r + 1e-12)]
        return p, r, bad
    fo, p, r, bad = folds(y * 10 + g), np.empty(len(y)), np.empty(len(y)), {}
    for (a, b), (u, v, k) in zip(fo, Parallel(4)(delayed(one)(a, b) for a, b in fo)):
        p[b], r[b] = u, v
        for f in k: bad[f] = np.add(bad.get(f, 0), k[f])
    return p, r, {f: (v / len(y)).tolist() for f, v in bad.items()}


def main(d):
    cfg = json.load(open(f"{d}/settings.json"))
    assert not os.path.exists(f"{d}/result.json"), "the sealed part has been opened already"
    open(f"{d}/opened.txt", "a").write(time.strftime("%Y-%m-%d %H:%M:%S UTC\n", time.gmtime()))
    o = pd.read_parquet(f"{d}/open.parquet")
    s = pd.read_parquet(f"{d}/sealed_inputs.parquet").join(pd.read_parquet(f"{d}/sealed_labels.parquet"))
    p, r, bad = score(o, s, cfg)
    s.assign(p=p, r=r)[["id", "p", "r"]].to_parquet(f"{d}/sealed_scores.parquet")
    y, g, w = s.y.to_numpy(), s.g.to_numpy(), s.w.to_numpy()
    S, F, buy, one = -p, -p + cfg["m"] * r, s.purchase.to_numpy() == 1, np.ones(len(s))
    C, F2 = score_only(s), -p + cfg["m2"] * r
    runs = dict(main=(S, F, y, g, w, .9), second=(C, F2, y, g, w, .9), second_80=(C, F2, y, g, w, .8), S_against_score=(C, S, y, g, w, .9), F_against_score=(C, F, y, g, w, .9), keep_80=(S, F, y, g, w, .8), purchases=(S[buy], F[buy], y[buy], g[buy], w[buy], .9),
                unweighted=(S, F, y, g, one, .9), forbearance=(S, F, s.y_forb.to_numpy(), g, w, .9))
    res = dict(zip(runs, Parallel(4)(delayed(compare)(*v) for v in runs.values())))
    kS, kF = keep(S, w, .9), keep(F, w, .9)
    rate = lambda m: dict(loans=int(m.sum()), defaults=int(y[m].sum()), rate=float(np.average(y[m], weights=w[m])) if m.any() else None)
    res["groups"] = {n: dict(all=rate(g == i), kept_S=float(np.average(kS[g == i], weights=w[g == i])), kept_F=float(np.average(kF[g == i], weights=w[g == i])),
                             gained=int((kF & ~kS & (g == i)).sum()), lost=int((kS & ~kF & (g == i)).sum()),
                             default_kept_S=rate(kS & (g == i)), default_kept_F=rate(kF & (g == i))) for i, n in enumerate(GROUPS)}
    kC = keep(C, w, .9)
    res["curve"] = [[float(m)] + [float(v) for b in (kS, kC) for v in measure(b, keep(S + m * r, w, .9), y, g, w)[1:]] for m in np.round(np.arange(0, .0401, .002), 4)]
    res["kept_by_score"] = {n: float(np.average(kC[g == i], weights=w[g == i])) for i, n in enumerate(GROUPS)}
    res["kept_F2"] = {n: float(np.average(keep(F2, w, .9)[g == i], weights=w[g == i])) for i, n in enumerate(GROUPS)}
    res["swapped"] = dict(into=rate(kF & ~kS), out=rate(kS & ~kF))
    res["same_score"] = {n: dict(expected=float((w * p)[g == i].sum() / w[g == i].sum()), seen=float((w * y)[g == i].sum() / w[g == i].sum()),
                                  difference_se=float(np.sqrt((w[g == i] ** 2 * (y - p)[g == i] ** 2).sum()) / w[g == i].sum())) for i, n in enumerate(GROUPS)}
    ok = s.score_min.notna().to_numpy()
    res["auc"] = dict(S=1 - roc_auc_score(y, S, sample_weight=w),
                      S_scored=1 - roc_auc_score(y[ok], S[ok], sample_weight=w[ok]), credit_score_only=1 - roc_auc_score(y[ok], s.score_min[ok], sample_weight=w[ok]))
    res["worse_scores_better"] = bad
    res["count"] = dict(loans=len(s), defaults=int(y.sum()), m=cfg["m"])
    json.dump(res, open(f"{d}/result.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
