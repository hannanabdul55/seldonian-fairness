"""The search behind MODELS.md: train on years up to 2022, choose on 2023, rehearse on 2024.

Usage: python search.py {shape,frontier,sense,rehearse} OPEN_DIR WORK_DIR [--train 2022]
                        [--threads 2] [--rows N] [--site]

--site keeps site-built homes only (build == 0) in every table, for S1, F1 and N1.

shape     tuning for S: log-loss and accuracy on 2023 for several tree shapes
frontier  S, the race-signal variants and N: gap cut against accuracy lost on 2023
sense     how often a worse application gets a better score, and a version where it hardly can
rehearse  S, F and N (from recipe.py's files in WORK_DIR) on 2024, for all eight groups
"""
import argparse
import pathlib

import lightgbm as lgb
import numpy as np

import recipe
from fairgbm import approve, sigmoid, summary
from prep import FEATURES, GROUPS

COL = {f: i for i, f in enumerate(FEATURES)}
KS = np.array([0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.34, 0.40, 0.70, 1.00])


def load(a, years, extra=("y", "g")):
    X, e = recipe.load(a.open_dir, years, extra)
    if a.site:
        k = X[:, COL["build"]] == 0
        X, e = X[k], {c: v[k] for c, v in e.items()}
    return X, e


def show(name, z, y, g, base=None, share=None):
    r = summary(approve(z, int(y.sum() if share is None else share * len(y))), y, g)
    more = ""
    if base:
        r["cut"], r["loss"] = 1 - r["gap"] / base["gap"], 100 * (base["acc"] - r["acc"])
        more = f"cut {100 * r['cut']:.2f}%  accuracy {-r['loss']:+.3f} pt"
    print(f"{name:34s} acc {100 * r['acc']:.3f} White {100 * r['white']:.2f} Black "
          f"{100 * r['black']:.2f} gap {100 * r['gap']:.3f}  {more}", flush=True)
    return r


def shape(a):
    X, e = load(a, a.years, ("y",))
    Xv, v = load(a, [2023])
    rng = np.random.default_rng(0)
    i, j = rng.permutation(len(X))[:a.rows or 1000000], rng.permutation(len(Xv))[:600000]
    X, y, Xv, yv, gv = X[i], e["y"][i], Xv[j], v["y"][j], v["g"][j]
    tries = {"63 leaves": dict(num_leaves=63, learning_rate=0.1),
             "127 leaves": {},
             "255 leaves": dict(num_leaves=255, learning_rate=0.05),
             "127, 50 rows a leaf": dict(min_data_in_leaf=50),
             "127, 1000 rows a leaf": dict(min_data_in_leaf=1000),
             "127, half the inputs, shrunk": dict(feature_fraction=0.5, lambda_l2=20),
             "127, 1023 bins": dict(max_bin=1023),
             "31 leaves": dict(num_leaves=31, learning_rate=0.1),
             "127, half the learning rate": dict(learning_rate=0.04),
             "255, shrunk, 1000 rows, slow": dict(num_leaves=255, learning_rate=0.04, lambda_l2=20,
                                                  feature_fraction=0.5, min_data_in_leaf=1000)}
    for name, k in tries.items():
        par = dict(recipe.SHARED, **recipe.S_PAR, metric="binary_logloss", num_threads=a.threads)
        par.update(dict(min_data_in_leaf=200) | k)
        h = {}
        ds = lgb.Dataset(X, y)
        m = lgb.train(par, ds, 1000, valid_sets=[lgb.Dataset(Xv, yv, reference=ds)],
                      callbacks=[lgb.record_evaluation(h), lgb.early_stopping(40, verbose=False)])
        loss = h["valid_0"]["binary_logloss"]
        print(f"log-loss {min(loss):.5f} at {np.argmin(loss) + 1:4d} trees", end="  ")
        show(name, m.predict(Xv), yv, gv)


def at_loss(points, limits=(0.05, 0.1)):
    """Gap cut at a given accuracy loss, from the measured points (nan: never reached)."""
    c = np.array([(0.0, 0.0)] + points)
    x = np.maximum.accumulate(c[:, 1]) + 1e-9 * np.arange(len(c))
    return [float(np.interp(v, x, c[:, 0], right=np.nan)) for v in limits]


def frontier(a):
    X, e = load(a, a.years, ("y", "g", "tract_minority"))
    Xv, v = load(a, [2023])
    y, g = v["y"], v["g"]
    par = dict(recipe.SHARED, num_threads=a.threads)
    ds = lgb.Dataset(X, e["y"].astype(np.float32), feature_name=FEATURES, params=par,
                     free_raw_data=False).construct()
    s = lgb.train(dict(par, **recipe.S_PAR), ds, recipe.S_ROUNDS)
    z = s.predict(Xv, raw_score=True)
    base = {k: show("S" if k is None else "S at 80%", z, y, g, share=k) for k in (None, 0.8)}
    p = s.predict(X, num_iteration=150)

    def signal(label, near=False):
        ds.set_label(label.astype(np.float32))
        ds.set_weight(0.05 + 4 * p * (1 - p) if near else None)
        return lgb.train(dict(par, **recipe.R_PAR), ds, recipe.R_ROUNDS).predict(Xv)

    race, tract = recipe.race_signal(e["g"]), recipe.tract_signal(e["tract_minority"])
    r = signal(race)
    for name, score in (("exact plug-in rule", lambda k: 2 * sigmoid(z) + k / 2 * r),
                        ("one file: S + k R", lambda k: z + k * r),
                        ("R fitted near the cutoff", None), ("N: tract signal", None)):
        if score is None:
            q = signal(race if name[0] == "R" else tract, near=True)
            score = lambda k, q=q: z + k * q   # noqa: E731
        for share in (None, 0.8):
            pts = [show(f"{name}, k {k:.2f}", score(k), y, g, base[share], share) for k in KS]
            got = at_loss([(r_["cut"], r_["loss"]) for r_ in pts])
            print(f"== {name}, approve {share or 'as lenders'}: cut {100 * got[0]:.1f}% at 0.05 "
                  f"lost, {100 * got[1]:.1f}% at 0.10", flush=True)


def worse(X, what):
    """The same applications made worse in one respect, with the linked inputs moved to match."""
    Z, c = X.copy(), COL
    if what == "debt ratio one step up":
        steps = np.array([15, 25, 33, *range(36, 50), 55, 65], np.float32)
        up = np.searchsorted(steps, X[:, c["dti"]]) + 1
        Z[:, c["dti"]] = steps[np.minimum(up, len(steps) - 1)]
        ok = X[:, c["dti"]] < 65
    elif what == "loan-to-value up 5 points":
        Z[:, c["ltv"]] = X[:, c["ltv"]] + 5
        Z[:, c["property_value"]] = 100 * X[:, c["loan_amount"]] / Z[:, c["ltv"]]
        ok = X[:, c["ltv"]] <= 95
    else:
        Z[:, c["income"]] *= 0.9
        ok = np.ones(len(X), bool)
    Z[:, c["lti"]] = np.clip(Z[:, c["loan_amount"]] / (1000 * Z[:, c["income"]]), 0, 50)
    Z[:, c["vti"]] = np.clip(Z[:, c["property_value"]] / (1000 * Z[:, c["income"]]), 0, 100)
    return Z, ok


def raises(models, X):
    for what in ("debt ratio one step up", "loan-to-value up 5 points", "income down 10%"):
        Z, ok = worse(X, what)
        for name, m in models.items():
            d = m.predict(Z[ok], raw_score=True) - m.predict(X[ok], raw_score=True)
            print(f"{what:26s} {name:10s} raises the score for {100 * (d > 1e-9).mean():5.1f}%, by "
                  f"over 0.1 log-odds for {100 * (d > 0.1).mean():5.2f}%, average {d.mean():+.3f}",
                  flush=True)


def sense(a):
    """Also fits plain and monotone versions on the same rows, to show what the constraints cost."""
    Xv, v = load(a, [2023])
    i = np.random.default_rng(5).permutation(len(Xv))[:1000000]
    Xv, y, g, k = Xv[i], v["y"][i], v["g"][i], recipe.K["F"]
    S, F = (lgb.Booster(model_file=str(a.work_dir / f"{n}_{a.years[-1]}.txt")) for n in "SF")
    raises({"S": S, "F": F}, Xv[:200000])
    X, e = load(a, a.years)
    if a.rows and a.rows < len(X):
        t = np.random.default_rng(1).choice(len(X), a.rows, replace=False)
        X, e = X[t], {c: w[t] for c, w in e.items()}
    pred = {f"{n}, all rows": m.predict(Xv, raw_score=True) for n, m in (("S", S), ("F", F))}
    way = dict(dti=-1, ltv=-1, income=1, lti=-1, property_value=1)
    for name, more in (("plain", {}), ("mono", dict(
            monotone_constraints=[way.get(f, 0) for f in FEATURES],
            monotone_constraints_method="intermediate"))):
        if more:
            X[:, COL["vti"]] = 0   # up when income falls, down when value falls: cannot be signed
        par = dict(recipe.SHARED, num_threads=a.threads, **more)
        ds = lgb.Dataset(X, e["y"].astype(np.float32), feature_name=FEATURES, params=par,
                         free_raw_data=False).construct()
        s = lgb.train(dict(par, **recipe.S_PAR), ds, 300)
        ds.set_label(recipe.race_signal(e["g"]).astype(np.float32))
        r = lgb.train(dict(par, **recipe.R_PAR), ds, recipe.R_ROUNDS)
        zs, zr = s.predict(Xv, raw_score=True), r.predict(Xv)
        pred.update({f"{name}, weight {m * k:.2f}": zs + m * k * zr for m in (0, 1, 2, 3)})
        text = recipe.join(s.model_to_string(), r.model_to_string(), k)
        raises({f"F {name}": lgb.Booster(model_str=text)}, Xv[:200000])
    for share in (None, 0.8):
        base = show(f"S, all rows {share or ''}", pred["S, all rows"], y, g, share=share)
        for n in list(pred)[1:]:
            show(f"{n} {share or ''}", pred[n], y, g, base, share)


def rehearse(a, year=2024):
    Xv, v = load(a, [year])
    y, g = v["y"], v["g"]
    pred = {n: lgb.Booster(model_file=str(a.work_dir / f"{n}{'1' * a.site}_{a.years[-1]}.txt"))
            .predict(Xv) for n in "SFN"}
    for share in (None, 0.8):
        base = show(f"S {year} {share or ''}", pred["S"], y, g, share=share)
        for n in "FN":
            show(f"{n} {year} {share or ''}", pred[n], y, g, base, share)
        n_ok = int(y.sum() if share is None else share * len(y))
        A = {n: approve(p, n_ok) for n, p in pred.items()}
        print("group, people, lenders % | S % | F % gained lost gap to White wider by | N the same")
        w = g == 0
        for k, name in enumerate(GROUPS):
            m = g == k
            row = f"{name:18s} {m.sum():8d} {100 * y[m].mean():6.2f} | " \
                  f"{100 * A['S'][m].mean():6.2f}"
            for n in "FN":
                wide = (A[n][w].mean() - A[n][m].mean()) - (A["S"][w].mean() - A["S"][m].mean())
                row += f" | {100 * A[n][m].mean():6.2f} +{(A[n] & ~A['S'])[m].sum()} " \
                       f"-{(A['S'] & ~A[n])[m].sum()} {100 * wide:+.2f}"
            print(row, flush=True)
    if not a.site:
        kinds(pred, y, g, Xv[:, COL["build"]] == 1)


def kinds(pred, y, g, made):
    """Black applicants for manufactured homes: one national cutoff, or a count for each kind."""
    def split(p, n):
        A = np.zeros(len(p), bool)
        for k, m in zip((made, ~made), n):
            A[k] = approve(p[k], int(m))
        return A
    one, b1 = approve(pred["S"], int(y.sum())), g == 1
    counts = {"one cutoff for all homes": None,
              "a count per kind, as S gave": (one[made].sum(), one[~made].sum()),
              "a count per kind, as lenders gave": (y[made].sum(), y[~made].sum())}
    for name, n in counts.items():
        A = {m: approve(p, int(y.sum())) if n is None else split(p, n) for m, p in pred.items()}
        for m in "FN":
            d = [int(A[m][k].sum()) - int(A["S"][k].sum()) for k in (made & b1, ~made & b1)]
            r, b = summary(A[m], y, g), summary(A["S"], y, g)
            print(f"{name:34s} {m}: Black approvals against S, manufactured {d[0]:+d} of "
                  f"{(made & b1).sum()}, site-built {d[1]:+d}; all homes cut "
                  f"{100 * (1 - r['gap'] / b['gap']):.2f}%, accuracy "
                  f"{100 * (r['acc'] - b['acc']):+.3f}", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["shape", "frontier", "sense", "rehearse"])
    a.add_argument("open_dir")
    a.add_argument("work_dir", type=pathlib.Path)
    a.add_argument("--train", default="2022")
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--rows", type=int)
    a.add_argument("--site", action="store_true")
    a = a.parse_args()
    lo, hi = (int(v) for v in (a.train.split("-") * 2)[:2])
    a.years = list(range(lo, hi + 1))
    globals()[a.what](a)
