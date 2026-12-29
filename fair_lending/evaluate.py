"""Score the frozen models once on one test set and check every claim in REGISTRATION.md.

Usage: python evaluate.py DATA.parquet OUT_STEM --S S.txt --F F.txt --N N.txt [--rehearse]
       [--S1 S1.txt --F1 F1.txt --N1 N1.txt] [--key-lenders KEY.json]
S1, F1 and N1 are the models for site-built homes (claim 4); S, F and N are used if they are absent.
KEY.json names the lenders that must be in the test set for a pass. It holds identifiers, so it
stays outside the repository. It can be left out only with --rehearse.
Several files joined by "+" are one model whose scores are added.
Writes OUT_STEM.json and OUT_STEM.md, and refuses to overwrite them unless --rehearse is given.

Lenders are the unit of sampling: every rate is a ratio of sums over lenders, and its error comes
from leaving out one lender at a time. A figure is stored as a vector whose first entry is the
estimate and whose other entries are the leave-one-lender-out values, so adding figures or scaling
them carries the error along. The cutoff moves with the sample too; `Test.rate` allows for that.
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.stats import t as student

from prep import FEATURES, GROUPS

CUT, ACC_LIMIT, ALPHA = 0.25, 0.001, 0.05
WIDEN = 0.005       # no other group's gap to White applicants should widen by more than this
FIXED_SHARE = 0.8   # the second approval level reported


def order_of(score, seed=0):
    """Row numbers from best score to worst; ties in random order, never by outcome."""
    r = np.random.default_rng(seed).random(len(score))
    return np.lexsort((r, -score))


def se(v):
    d = v[1:] - v[0]
    return float(np.sqrt(len(d) - 1) * np.sqrt((d ** 2).mean()))


class Test:
    """One test population: outcomes, groups, lenders, and the shared approval count."""

    def __init__(self, y, g, lender, n_approve=None):
        self.y, self.g = np.asarray(y).astype(float), np.asarray(g)
        self.n = len(self.y)
        self.lender = np.unique(np.asarray(lender), return_inverse=True)[1]
        self.k = self.lender.max() + 1
        self.fixed = n_approve is not None      # a fixed share, or the lenders' own count
        self.count = int(n_approve if self.fixed else self.y.sum())
        self.white, self.black = self.g == 0, self.g == 1
        # few big lenders carry most rows: count them as the equal-sized number they are worth
        worth = []
        for m in (self.white, self.black):
            c = np.bincount(self.lender[m], minlength=self.k).astype(float)
            worth.append(c.sum() ** 2 / (c ** 2).sum())
        self.df = max(min(worth) - 1, 1)

    def mean(self, v, mask=None):
        i, v = (self.lender, v) if mask is None else (self.lender[mask], v[mask])
        s = np.bincount(i, v, self.k)
        n = np.bincount(i, minlength=self.k).astype(float)
        est, rest = s.sum() / n.sum(), n.sum() - n
        loo = np.where(rest > 0, (s.sum() - s) / np.maximum(rest, 1), est)
        return np.concatenate([[est], loo])

    def model(self, score, seed=0):
        """Approve the top `count`; `near` marks the 2% of rows closest to the cutoff."""
        o = order_of(score, seed)
        a, near = np.zeros(self.n), np.zeros(self.n, bool)
        a[o[:self.count]] = 1
        w = max(self.n // 100, 1)
        near[o[max(self.count - w, 0):self.count + w]] = True
        target = np.full(self.n, self.count / self.n) if self.fixed else self.y
        return dict(order=o, a=a, near=near, drift=self.mean(a - target))

    def rate(self, m, mask):
        """Approval rate of a group, with the error from the cutoff itself being estimated."""
        return self.mean(m["a"], mask) - m["near"][mask].mean() / m["near"].mean() * m["drift"]

    def gap(self, m, mask=None):
        w, b = (self.white, self.black) if mask is None else (self.white & mask, self.black & mask)
        return self.rate(m, w) - self.rate(m, b)

    def accuracy(self, m):
        slope = 2 * self.y[m["near"]].mean() - 1
        return self.mean((m["a"] == self.y).astype(float)) - slope * m["drift"]

    def margin(self, v, alpha, strict=False):
        """Student margin when a few lenders make most of the error.

        The error is worth `worth` lenders. That count runs low by a factor near 3, which the usual
        correction 3 * worth - 2 undoes. The main claims skip the correction, to stay on the safe
        side: with it they passed too often in simulate.py.
        """
        w = (v[1:] - v[1:].mean()) ** 2
        worth = w.sum() ** 2 / max((w ** 2).sum(), 1e-300)
        df = worth - 1 if strict else 3 * worth - 2
        return student.ppf(1 - alpha, max(min(self.df, df), 1)) * se(v)

    def lower(self, v, alpha=ALPHA):
        return float(v[0] - self.margin(v, alpha, strict=True))

    def interval(self, v, alpha):
        h = self.margin(v, alpha / 2)
        return float(v[0] - h), float(v[0] + h)


def largest(ok, lo=-3.0, hi=1.0):
    """The largest cut that still passes `ok`, a test that gets harder as the cut grows."""
    if not ok(lo):
        return lo
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def bernstein(var, n, width, delta):
    """One-sided empirical Bernstein margin for a mean (Maurer and Pontil 2009, theorem 4)."""
    b = np.log(2 / delta)
    return np.sqrt(2 * var * b / n) + 7 * width * b / (3 * (n - 1))


def finite_sample(t, s, f, alpha=ALPHA):
    """Lower limits for (1 - cut)*gap_S - gap_F and for accuracy difference + limit.

    Valid at any sample size if applicants are independent. A fifth of `alpha` pays for not knowing
    the population cutoffs. With that confidence S's true cutoff lies within `r` ranks of the one
    used, and F's within `r2` of S's shift (they share the approval count, so they move together);
    the worst pair in that range is taken. Returns a function of (cut, accuracy limit), so that the
    limits can be searched without reading the rows again.
    """
    n, share = t.n, alpha / 5 / 4
    r = r2 = 0.0
    wrong, differ = (s["a"] != t.y).mean(), (s["a"] != f["a"]).mean()
    for _ in range(100):    # variances at the true cutoffs, allowing for the ranks moved
        r = bernstein(wrong + r, n, 2, share)
        r2 = bernstein(differ + 2 * r + r2, n, 2, share)
    k, k2 = int(np.ceil(r * n)) + 1, int(np.ceil(r2 * n)) + 1

    def shifts(m, k):
        """Change in White rate, Black rate and accuracy at every cutoff up to k ranks away."""
        i = np.arange(t.count - k, t.count + k)
        band = m["order"][np.clip(i, 0, n - 1)]
        real = (i >= 0) & (i < n)
        steps = (real * t.white[band] / t.white.sum(), real * t.black[band] / t.black.sum(),
                 real * (2 * t.y[band] - 1) / n)
        paths = [np.concatenate([[0.0], np.cumsum(x)]) for x in steps]
        return [x - x[k] for x in paths], [steps[0].sum(), steps[1].sum(), real.mean() * 2 * k / n]
    (ws, bs, acc_s), moved_s = shifts(s, k)
    (wf, bf, acc_f), moved_f = shifts(f, k + k2)
    # for each cutoff of S, the worst cutoff of F within k2 ranks of the same shift
    worst_gap = maximum_filter1d(wf - bf, 2 * k2 + 1)[k2:-k2]
    worst_acc = minimum_filter1d(acc_f, 2 * k2 + 1)[k2:-k2]
    parts = [(q.sum(), np.cov(s["a"][q], f["a"][q]), s["a"][q].mean(), f["a"][q].mean())
             for q in (t.white, t.black)]
    e = (f["a"] == t.y).astype(float) - (s["a"] == t.y)
    acc = (e.mean() + (worst_acc - acc_s).min()
           - bernstein(e.var(ddof=1) + 3 * (moved_s[2] + moved_f[2]), n, 2, 0.8 * alpha))

    def limits(cut, acc_limit):
        keep = 1 - cut
        gap = (keep * (ws - bs) - worst_gap).min()
        for i, (size, c, a_s, a_f) in enumerate(parts):
            # moving a cutoff changes this share of rows by at most max(1, |keep|) each
            var = (keep ** 2 * c[0, 0] - 2 * keep * c[0, 1] + c[1, 1]
                   + 3 * max(1, abs(keep)) ** 2 * (moved_s[i] + moved_f[i]))
            gap += (1 - 2 * i) * (keep * a_s - a_f)
            gap -= bernstein(var, size, 1 + abs(keep), 0.4 * alpha)
        return float(gap), float(acc + acc_limit)
    return limits


def main_claims(t, s, f, cut=CUT, acc_limit=ACC_LIMIT, finite=True):
    gs, gf, da = t.gap(s), t.gap(f), t.accuracy(f) - t.accuracy(s)
    low = t.lower((1 - cut) * gs - gf)
    out = dict(gap_S=gs[0], gap_F=gf[0], cut=1 - gf[0] / gs[0],
               cut_se=se((1 - cut) * gs - gf) / gs[0],
               cut_lower95=largest(lambda c: t.lower((1 - c) * gs - gf) > 0),
               cut_test_lower95=low, cut_pass=low > 0,
               accuracy_S=t.accuracy(s)[0], accuracy_F=t.accuracy(f)[0], accuracy_diff=da[0],
               accuracy_diff_se=se(da), accuracy_diff_lower95=t.lower(da),
               accuracy_pass=t.lower(da) + acc_limit > 0)
    out["pass"] = out["cut_pass"] and out["accuracy_pass"]
    v = (1 - cut) * gs - gf
    big = np.argsort(-np.abs(v[1:] - v[0]))[:5]
    out["lenders_that_move_it_most"] = [
        dict(lender=int(i), cut_without=1 - gf[1 + i] / gs[1 + i],
             share_of_error=(v[1 + i] - v[0]) ** 2 / ((v[1:] - v[0]) ** 2).sum()) for i in big]
    if finite:
        limits = finite_sample(t, s, f)
        g, a = limits(cut, acc_limit)
        out["if_applicants_independent"] = dict(
            cut_lower95=largest(lambda c: limits(c, 0)[0] > 0),
            cut_test_lower95=g, accuracy_diff_lower95=a - acc_limit,
            **{"pass": bool(g > 0 and a > 0)})
    return out


def calibration(t, m, bins=50):
    """Lenders' approvals in a group minus what all applicants with the same score got."""
    b = np.empty(t.n, int)
    b[m["order"]] = np.arange(t.n) * bins // t.n
    return t.y - (np.bincount(b, t.y) / np.bincount(b))[b]


def describe(movers, t, manufactured):
    """Lenders by type only: no name or identifier is written anywhere."""
    for m in movers:
        q = t.lender == m.pop("lender")
        m.update(files=int(q.sum()), approves=float(t.y[q].mean()),
                 manufactured_share=float(manufactured[q].mean()))


def separate_counts(t, scores, extra, manufactured, m):
    """Every model with one national cutoff, and with the lenders' own count for each kind of home.

    S1, F1 and N1, if given, decide on site-built homes; S, F and N then decide on the others.
    """
    kinds = [(q, Test(t.y[q], t.g[q], t.lender[q])) for q in (~manufactured, manufactured)]
    plans = {k: (z, z) for k, z in scores.items()}
    plans.update({k + "1": (z, scores[k]) for k, z in extra.items()})
    out = {}
    for name, plan in plans.items():
        a = np.zeros(t.n)
        for (q, u), z in zip(kinds, plan):
            a[q] = u.model(z[q])["a"]
        picks = dict(separate=a)
        if name in m:
            picks["national"] = m[name]["a"]
        for policy, a in picks.items():
            rate = {GROUPS[i]: float(a[t.g == i].mean()) for i in range(len(GROUPS))
                    if (t.g == i).any()}
            out.setdefault(name, {})[policy] = dict(
                gap=rate["White"] - rate["Black"], accuracy=float((a == t.y).mean()), groups=rate,
                black_manufactured=float(a[t.black & manufactured].mean()))
    for name, r in out.items():     # cuts are against S (or S1) under the same policy
        base = out["S1" if name.endswith("1") else "S"]
        for policy in r:
            r[policy]["cut"] = 1 - r[policy]["gap"] / base[policy]["gap"]
            r[policy]["accuracy_diff"] = r[policy]["accuracy"] - base[policy]["accuracy"]
    return out


def require_lenders(r, lei, manufactured, key):
    """A claim passes only if the lenders that carry its error on 2023 data are in the test set.

    `key` maps claim1 and claim4 to dict(lenders=[...], needed=n). Only counts are reported.
    """
    lei, manufactured = np.asarray(lei).astype(str), np.asarray(manufactured, bool)
    claims = dict(claim1=(r["main"], lei))
    if "home_type" in r:
        claims["claim4"] = r["home_type"]["claim4"], lei[~manufactured]
    for name, (claim, rows) in claims.items():
        files = [int((rows == k).sum()) for k in key[name]["lenders"]]
        found = sum(n > 0 for n in files)
        ok = found >= key[name]["needed"]
        claim["key_lenders"] = dict(present=ok, found=found, needed=key[name]["needed"],
                                    of=len(files), files=sorted(files, reverse=True))
        claim["pass"] = bool(claim["pass"] and ok)


def by_home_type(t, m, scores, site, manufactured, g, lender, add):
    """Claim 4 (site-built homes alone), and what each cutoff does to manufactured homes."""
    out, black = {}, {}
    for name, q, z in (("site_built", ~manufactured, site), ("manufactured", manufactured, scores)):
        u = Test(t.y[q], g[q], lender[q])
        k = {a: u.model(b[q]) for a, b in z.items()}
        out[name] = dict(rows=u.n, approved=u.count, black_applicants=int(u.black.sum()),
                         lenders=dict(white=float(u.y[u.white].mean()),
                                      black=float(u.y[u.black].mean())))
        for a in k:
            out[name][a] = dict(
                white_own_count=float(k[a]["a"][u.white].mean()),
                black_own_count=float(k[a]["a"][u.black].mean()),
                white_one_cutoff=float(m[a]["a"][q & t.white].mean()),
                black_one_cutoff=float(m[a]["a"][q & t.black].mean()))
        black[name] = int((k["F"]["a"] - k["S"]["a"])[u.black].sum())
        change = u.rate(k["F"], u.black) - u.rate(k["S"], u.black)
        label = name.replace("_", "-") + " homes"
        one = t.rate(m["F"], q & t.black) - t.rate(m["S"], q & t.black)
        n = float(u.black.sum())
        add(f"F minus S: Black applicants approved, {label}, one national cutoff", one, n, "people")
        add(f"F minus S: Black applicants approved, {label}, own count", change, n, "people", u)
        if name == "site_built":
            out["claim4"] = main_claims(u, k["S"], k["F"])
            describe(out["claim4"]["lenders_that_move_it_most"], u, manufactured[q])
            if "N" in k:
                r = main_claims(u, k["S"], k["N"], finite=False)
                out["claim4"]["N"] = {a: r[a] for a in ("cut", "cut_lower95", "accuracy_diff",
                                                        "accuracy_diff_lower95")}
    out["black_change_own_counts"] = black
    return out


def evaluate(scores, y, g, lender, state, manufactured=None, site=None):
    """`scores` holds S, F and N. Race and outcome are read here only to grade the models.

    `site` holds the scores of S1, F1 and N1 for every row; only site-built rows are used.
    """
    g, lender = np.asarray(g), np.asarray(lender)
    t = Test(y, g, lender)
    m = {k: t.model(v) for k, v in scores.items()}
    names, state = np.unique(np.asarray(state).astype(str), return_inverse=True)
    present = [k for k in range(len(GROUPS)) if (t.g == k).any()]
    lenders_gap = t.mean(t.y, t.white) - t.mean(t.y, t.black)
    out = dict(rows=t.n, approved=t.count, lenders=int(t.k), equal_sized_lenders=t.df + 1,
               lenders_gap=lenders_gap[0], main=main_claims(t, m["S"], m["F"]))
    rows = []       # secondary figures: name, vector, unit, the test it belongs to

    def add(name, v, scale=100, unit="points", test=t):
        rows.append((name, v * scale, unit, test))

    s, f = m["S"], m["F"]
    if "N" in m:
        add("N minus S: gap", t.gap(m["N"]) - t.gap(s))
        add("N minus S: accuracy", t.accuracy(m["N"]) - t.accuracy(s))
    more = t.rate(f, t.black) - t.rate(s, t.black)
    add("F minus S: Black applicants approved", more, float(t.black.sum()), "people")
    t80 = Test(y, g, lender, round(FIXED_SHARE * t.n))
    m80 = {k: t80.model(v) for k, v in scores.items()}
    out["at_80_percent"] = {}
    for k in m80:
        gap, acc = t80.gap(m80[k]), t80.accuracy(m80[k])
        out["at_80_percent"][k] = dict(gap=gap[0], accuracy=acc[0])
        if k != "S":
            out["at_80_percent"][k]["cut"] = 1 - gap[0] / t80.gap(m80["S"])[0]
            add(f"{k} minus S at 80%: gap", gap - t80.gap(m80["S"]))
            add(f"{k} minus S at 80%: accuracy", acc - t80.accuracy(m80["S"]))
    more = t80.rate(m80["F"], t.black) - t80.rate(m80["S"], t.black)
    add("F minus S at 80%: Black applicants approved", more, float(t.black.sum()), "people")

    out["groups"], out["states"] = {}, {}
    resid = {k: calibration(t, m[k]) for k in m}
    white = {k: t.rate(m[k], t.white) for k in m}
    for i in present:
        q, r = t.g == i, dict(applicants=int((t.g == i).sum()), lenders=float(t.y[t.g == i].mean()))
        for k in m:
            r[k] = float(m[k]["a"][q].mean())
            r[f"calibration_{k}"] = float(resid[k][q].mean())
            if k != "S":
                r[f"gained_{k}"] = int(((m[k]["a"] > s["a"]) & q).sum())
                r[f"lost_{k}"] = int(((m[k]["a"] < s["a"]) & q).sum())
                r[f"gap_widened_{k}"] = (r["S"] - r[k]) + float(white[k][0] - white["S"][0])
        r["widened_too_much"] = bool(i > 1 and r["gap_widened_F"] > WIDEN)
        out["groups"][GROUPS[i]] = r
        change = t.rate(f, q) - t.rate(s, q)
        add(f"F minus S: approval rate, {GROUPS[i]}", change)
        if i:
            add(f"F minus S: gap to White, {GROUPS[i]}", white["F"] - white["S"] - change)
        add(f"F: approvals beyond what the score predicts, {GROUPS[i]}", t.mean(resid["F"], q))
    for i, k in enumerate(names):
        q = state == i
        if min((q & t.white).sum(), (q & t.black).sum()) == 0:
            continue
        gs, gf = t.gap(s, q), t.gap(f, q)
        out["states"][k] = dict(black=int((q & t.black).sum()), gap_S=gs[0], gap_F=gf[0],
                                lenders=float(t.y[q & t.white].mean() - t.y[q & t.black].mean()))
        add(f"F minus S: gap in {k}", gf - gs)
    if manufactured is None:
        manufactured = np.zeros(t.n, bool)
    manufactured = np.asarray(manufactured, bool)
    describe(out["main"]["lenders_that_move_it_most"], t, manufactured)
    if (t.white & manufactured).any() and (t.black & manufactured).any():
        out["policies"] = separate_counts(t, scores, site or {}, manufactured, m)
        site = dict(scores, **(site or {}))
        out["home_type"] = by_home_type(t, m, scores, site, manufactured, g, lender, add)
    out["secondary"] = []
    for name, v, unit, test in rows:
        lo, hi = test.interval(v, ALPHA / len(rows))
        out["secondary"].append(dict(name=name, value=float(v[0]), low=lo, high=hi, unit=unit))
    return out


def pct(v, digits=1):
    return f"{100 * v:.{digits}f}"


def claims_table(a):
    i, word = a["if_applicants_independent"], lambda ok: "PASS" if ok else "FAIL"
    return ["| Test | Result | 95% limit by lender | Limit if applicants are independent | |",
            "|---|---|---|---|---|",
            f"| Gap cut at least 25% | {pct(a['cut'])}% ({pct(a['gap_S'], 2)} to "
            f"{pct(a['gap_F'], 2)} points) | at least {pct(a['cut_lower95'])}% | "
            f"at least {pct(i['cut_lower95'])}% | {word(a['cut_pass'])} |",
            f"| Accuracy loss under 0.1 points | {pct(a['accuracy_diff'], 3)} | at least "
            f"{pct(a['accuracy_diff_lower95'], 3)} | at least "
            f"{pct(i['accuracy_diff_lower95'], 3)} | {word(a['accuracy_pass'])} |", "",
            key_line(a.get("key_lenders")), ""]


def key_line(k):
    if k is None:
        return "Key lenders present: not checked."
    return (f"Key lenders present: {'yes' if k['present'] else 'no, so this cannot pass'} "
            f"({k['found']} of {k['of']} found, {k['needed']} needed; {sum(k['files']):,} files).")


def policy_table(policies):
    groups = list(policies["S"]["separate"]["groups"])
    out = ["Approving the lenders' own number for each kind of home separately, next to one "
           "national cutoff. Cuts are against S under the same policy. Values in %, no intervals.",
           "",
           "| Model, policy | Gap | Cut | Accuracy | Black, manufactured | " + " | ".join(groups)
           + " |",
           "|---" * (5 + len(groups)) + "|"]
    for name, r in policies.items():
        for policy in ("national", "separate"):
            if policy in r:
                q = r[policy]
                cells = [pct(q["gap"], 2), pct(q["cut"]), pct(q["accuracy"], 2),
                         pct(q["black_manufactured"])] + [pct(v) for v in q["groups"].values()]
                out.append(f"| {name}, {policy} | " + " | ".join(cells) + " |")
    return out + [""]


def markdown(r, title):
    verdict = "PASS" if r["main"]["pass"] else "FAIL"
    out = [f"# {title}", "",
           f"{r['rows']:,} applications, {r['lenders']:,} lenders (worth "
           f"{r['equal_sized_lenders']:.0f} of equal size), "
           f"{r['approved']:,} approved by every model.", "",
           f"**Main claim, both tests together: {verdict}**", "", *claims_table(r["main"]),
           f"The lenders' own gap was {pct(r['lenders_gap'], 2)} points.", ""]
    if "home_type" in r:
        h = r["home_type"]
        c, v = h["claim4"], "PASS" if h["claim4"]["pass"] else "FAIL"
        out += [f"**Claim 4, site-built homes only (secondary, suggested by 2023 data): {v}**", "",
                f"{h['site_built']['rows']:,} applications, "
                f"{h['site_built']['approved']:,} approved, as many as the lenders "
                "approved there.", "", *claims_table(c),
                "Approval by type of home, in %. \"One cutoff\" is the national one of the main "
                "claim; \"own count\" approves as many as the lenders did for that type.", "",
                "| Homes | Applicants | Lenders | S, one cutoff | F, one cutoff | S, own count | "
                "F, own count |", "|---|---|---|---|---|---|---|"]
        for name in ("site_built", "manufactured"):
            q = h[name]
            for k in ("white", "black"):
                cells = [q["lenders"][k]]
                cells += [q[a][f"{k}_{b}"] for b in ("one_cutoff", "own_count") for a in "SF"]
                out.append(f"| {name.replace('_', '-')} | {k.title()} | "
                           + " | ".join(map(pct, cells)) + " |")
        out += ["", *policy_table(r["policies"])]
    out += ["| Group | Applicants | Lenders % | S % | F % | Gained | Lost |",
            "|---|---|---|---|---|---|---|"]
    for k, q in r["groups"].items():
        out.append(f"| {k} | {q['applicants']:,} | {pct(q['lenders'])} | {pct(q['S'])} | "
                   f"{pct(q['F'])} | {q['gained_F']:,} | {q['lost_F']:,} |")
    out += ["", f"Secondary figures; intervals hold together at 95% over all "
            f"{len(r['secondary'])} rows (approximately, by lender).", "",
            "| Figure | Value | Low | High | Unit |", "|---|---|---|---|---|"]
    for q in r["secondary"]:
        d = 0 if q["unit"] == "people" else 2
        out.append(f"| {q['name']} | {q['value']:,.{d}f} | {q['low']:,.{d}f} | "
                   f"{q['high']:,.{d}f} | {q['unit']} |")
    return "\n".join(out) + "\n"


def predict(paths, data, threads):
    import lightgbm as lgb
    total = np.zeros(len(data))
    for p in paths.split("+"):
        b = lgb.Booster(model_file=p)
        names = b.feature_name()
        if not set(names) <= set(FEATURES):     # race, tract and lender must never be inputs
            raise SystemExit(f"{p} uses inputs that are not allowed: {set(names) - set(FEATURES)}")
        total += b.predict(data[names], raw_score=True, num_threads=threads)
    return total


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    for k in "SFN":
        p.add_argument(f"--{k}", required=k != "N")
        p.add_argument(f"--{k}1")
    p.add_argument("--key-lenders", help="JSON, kept outside the repository")
    p.add_argument("--rehearse", action="store_true", help="allow overwriting: open data only")
    p.add_argument("--threads", type=int, default=4)
    p = p.parse_args()
    stem = pathlib.Path(p.out)
    if stem.with_suffix(".json").exists() and not p.rehearse:
        raise SystemExit("already scored: a sealed test set is scored once")
    if not p.key_lenders and not p.rehearse:
        raise SystemExit("--key-lenders is required: without it a pass cannot be declared")
    key = json.loads(pathlib.Path(p.key_lenders).read_text()) if p.key_lenders else None
    d = pd.read_parquet(p.data, columns=FEATURES + ["y", "g", "lei", "state"])
    models = {k: getattr(p, k) for k in "SFN" if getattr(p, k)}
    extra = {k: getattr(p, k + "1") for k in "SFN" if getattr(p, k + "1")}
    if set(extra) - set(models) or ("S" in extra) != ("F" in extra):
        raise SystemExit("give S1 and F1 together, and N1 only with N")
    built = d["build"].to_numpy() == 1
    scores = {k: predict(v, d, p.threads) for k, v in models.items()}
    site = {}
    for k, v in extra.items():
        site[k] = np.zeros(len(d))
        site[k][~built] = predict(v, d[~built], p.threads)
    r = evaluate(scores, d["y"], d["g"], d["lei"].cat.codes, d["state"], built, site)
    if key:
        require_lenders(r, d["lei"], built, key)
    used = "+".join([*models.values(), *extra.values()]).split("+")
    r["files"] = {pathlib.Path(q).name: sha(q) for q in [p.data] + used
                  + ([p.key_lenders] if key else [])}
    r["rehearsal"] = p.rehearse
    stem.with_suffix(".json").write_text(json.dumps(r, indent=1, default=float))
    md = markdown(r, f"{'Rehearsal' if p.rehearse else 'Test'}: {stem.name}")
    stem.with_suffix(".md").write_text(md)
    print(md[:md.index("Secondary figures")])
