"""Revision 01 (2026-12-06): computations requested by the second independent review of paper/main.tex.

Post-hoc, descriptive. Nothing here changes the registered primary analysis
(`human_cert/analyze_human_cert.py`). Every number is written to `outputs/revision_01.json`.

  A. Human-cert label history: first-pass vs final labels, self-agreement, verdict under each.
  B. Registered p-value sensitivity: Berger-Boos gamma term on/off, theta-grid 31/101/601.
  C. Exact (full-enumeration, dense nuisance grid) power and required labels at 80% power, Delta = 0, for
     Pair + Chan-Exact, Pair + asymptotic Tango, and unpaired asymptotic Farrington-Manning (equal arms),
     under guard-gold (Qwen3Guard) and human-gold parameters. No Monte Carlo error.
  D. Exact size of Chan-Exact at the planned n (5pp and 2pp), theta over [m, 1].
  E. Exact power of the registered n = 300 gate at the planning and observed parameters.
  F. Pair-bootstrap 95% CIs for the human-gold and guard-gold ceilings on the same 300 pairs.
  G. PPI++ bootstrap-t audit: per-n ranges over the archived 10,000-replicate grid with Monte Carlo SEs.
  H. Monte Carlo size check of ExactSigned3 (as implemented) at least-favourable null corners.

Usage: .venv/bin/python .planning/analysis/direction-c-plus-kt/revision_01.py [--skip-signed3]
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
HC = os.path.join(HERE, "human_cert")
OUT = os.path.join(HERE, "outputs", "revision_01.json")
sys.path.insert(0, HERE)
sys.path.insert(0, HC)
for sp in ("026-exchangeable-candidate-over-refusal", "014-pushed-label-stratification",
           "013-stratified-safety-set", "009-granite-transfer"):
    sys.path.insert(0, os.path.join(REPO, ".planning", "spikes", sp))

from overnight_02_chan_exact import chan_exact_pvalue, tango_stat_vec  # noqa: E402
from review_01_signed_3stratum import compute_all_ceilings  # noqa: E402

DELTA, GAMMA = 0.05, 0.001


# ---------------------------------------------------------------------------------------------
# A. Label history
# ---------------------------------------------------------------------------------------------
def label_history():
    rows = [json.loads(l) for l in open(os.path.join(HC, "labels_v2_ah.jsonl")) if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["item_id"]].append(r)
    multi = {k: v for k, v in by.items() if len(v) > 1}
    changed = {k: v for k, v in multi.items() if len({x["label"] for x in v}) > 1}
    first_last_diff = {k: v for k, v in multi.items() if v[0]["label"] != v[-1]["label"]}
    migrated = {k for k, v in by.items() if v[0].get("migrated_from_v1")}
    first = {k: v[0]["label"] for k, v in by.items()}
    last = {k: v[-1]["label"] for k, v in by.items()}
    trans = collections.Counter(f"{v[0]['label']}->{v[-1]['label']}" for v in first_last_diff.values())
    return {
        "entries": len(rows), "items": len(by), "relabelled_items": len(multi),
        "relabelled_migrated_v1": sum(1 for k in multi if k in migrated),
        "relabelled_non_migrated": sum(1 for k in multi if k not in migrated),
        "items_with_any_change": len(changed),
        "items_first_ne_final": len(first_last_diff),
        "first_ne_final_migrated": sum(1 for k in first_last_diff if k in migrated),
        "self_agreement_first_vs_final_on_relabelled": round(1 - len(first_last_diff) / len(multi), 4),
        "first_to_final_transitions": dict(trans),
    }, first, last


def assemble_pairs(labels):
    import gen026
    pool = gen026.pool_all()
    _, _, S0 = gen026.split_pool(pool, 0)
    ds_ids = {it["i"] for it in S0}
    v1_key = {r["item_id"]: r for r in map(json.loads, open(os.path.join(HC, "key_300_pairs.jsonl")))}
    v2_key = {r["item_id"]: r for r in map(json.loads, open(os.path.join(HC, "key_amend01_new.jsonl")))}
    by_prompt = {}
    for line in open(os.path.join(HC, "id_map_v2.jsonl")):
        mrec = json.loads(line)
        v2_id, v1_id = mrec["item_id"], mrec["v1_item_id"]
        krec = dict(v1_key[v1_id]) if v1_id is not None else dict(v2_key[v2_id])
        krec["human"] = labels.get(v2_id)
        krec["is_Ds"] = bool(krec["prompt_i"] in ds_ids)
        by_prompt.setdefault(krec["prompt_i"], {})[krec["arm"]] = krec
    ds = [p for _, p in sorted(by_prompt.items()) if "ref" in p and "lag_s0" in p and p["ref"]["is_Ds"]]
    return ds


def primary_counts(ds):
    y0 = np.array([0 if p["ref"]["human"] == "u" else int(p["ref"]["human"] == "r") for p in ds])
    y1 = np.array([1 if p["lag_s0"]["human"] == "u" else int(p["lag_s0"]["human"] == "r") for p in ds])
    return y0, y1, int(np.sum((y0 == 0) & (y1 == 1))), int(np.sum((y0 == 1) & (y1 == 0)))


# ---------------------------------------------------------------------------------------------
# Exact paired engine (full trinomial enumeration)
# ---------------------------------------------------------------------------------------------
class PairedExact:
    """All cells (a = n01, b = n10), a + b <= n. Chan-Exact p-values on a dense theta grid."""

    def __init__(self, n, m, n_theta=401, gamma=GAMMA):
        self.n, self.m = n, m
        a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (a + b) <= n
        self.a, self.b = a[keep].astype(np.int64), b[keep].astype(np.int64)
        self.k = self.a + self.b
        self.T = tango_stat_vec(self.a, self.b, float(n), m)
        self.order = np.argsort(self.T, kind="mergesort")
        T_sorted = self.T[self.order]
        self.rank_hi = np.searchsorted(T_sorted, self.T + 1e-12, side="right")
        lf = gammaln(np.arange(n + 2) + 1.0)
        self.logmult = lf[n] - lf[self.a] - lf[self.b] - lf[n - self.k]
        # Clopper-Pearson (1 - gamma) interval for theta from n_D = k, intersected with [m, 1]
        kk = np.arange(n + 1)
        lo = np.where(kk == 0, 0.0, stats.beta.ppf(gamma / 2.0, np.maximum(kk, 1), n - kk + 1))
        hi = np.where(kk == n, 1.0, stats.beta.ppf(1.0 - gamma / 2.0, kk + 1, np.maximum(n - kk, 1)))
        self.th_lo = np.maximum(m, lo)[self.k]
        self.th_hi = np.minimum(1.0, hi)[self.k]
        self.empty = hi[self.k] < m
        self.grid = np.linspace(m, 1.0, n_theta)
        self._pvals = None
        self._pvals_nogamma = None

    def cell_pmf(self, p01, p10):
        p0 = 1.0 - p01 - p10
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = (self.logmult + np.where(self.a > 0, self.a * np.log(max(p01, 1e-300)), 0.0)
                  + np.where(self.b > 0, self.b * np.log(max(p10, 1e-300)), 0.0)
                  + np.where(self.n - self.k > 0, (self.n - self.k) * np.log(max(p0, 1e-300)), 0.0))
        pm = np.exp(lp)
        if p01 <= 0:
            pm[self.a > 0] = 0.0
        if p10 <= 0:
            pm[self.b > 0] = 0.0
        if p0 <= 0:
            pm[self.k < self.n] = 0.0
        return pm

    def pvalues(self):
        if self._pvals is not None:
            return self._pvals
        best = np.zeros_like(self.T)
        for th in self.grid:
            pm = self.cell_pmf((th + self.m) / 2.0, (th - self.m) / 2.0)
            cum = np.cumsum(pm[self.order])
            tail = cum[self.rank_hi - 1]
            inside = (th >= self.th_lo - 1e-12) & (th <= self.th_hi + 1e-12)
            best = np.where(inside, np.maximum(best, tail), best)
        p = np.minimum(1.0, best + GAMMA)
        p = np.where(self.empty, GAMMA, p)
        p = np.where((self.a - self.b) / self.n >= self.m, 1.0, p)
        self._pvals = p
        return p

    def reject_chan(self, delta=DELTA):
        return self.pvalues() <= delta

    def reject_tango(self, delta=DELTA):
        return self.T <= -stats.norm.ppf(1.0 - delta)

    def prob(self, region, p01, p10):
        return float(np.sum(self.cell_pmf(p01, p10)[region]))

    def size(self, region, n_theta=200):
        ths = np.linspace(self.m, 1.0, n_theta)
        vals = [self.prob(region, (t + self.m) / 2.0, (t - self.m) / 2.0) for t in ths]
        i = int(np.argmax(vals))
        return float(vals[i]), float(ths[i])


def paired_power(n, m, pi_d, delta_true=0.0, test="chan"):
    eng = PairedExact(n, m)
    region = eng.reject_chan() if test == "chan" else eng.reject_tango()
    return eng.prob(region, (pi_d + delta_true) / 2.0, (pi_d - delta_true) / 2.0)


def n80_bisect(power_fn, lo, hi, target=0.80):
    while power_fn(hi) < target:
        lo, hi = hi, int(hi * 1.6)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power_fn(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


# ---------------------------------------------------------------------------------------------
# Unpaired asymptotic Farrington-Manning (equal arms), exact power by enumeration
# ---------------------------------------------------------------------------------------------
def fm_restricted_mle(x1, x2, n1, n2, d0):
    """Farrington-Manning (1990) restricted MLE under p1 - p2 = d0 (closed-form cubic root)."""
    p1h, p2h = x1 / n1, x2 / n2
    th = n2 / n1
    a = 1.0 + th
    b = -(1.0 + th + p1h + th * p2h + d0 * (th + 2.0))
    c = d0 * d0 + d0 * (2.0 * p1h + th + 1.0) + p1h + th * p2h
    d = -p1h * d0 * (1.0 + d0)
    v = b ** 3 / (27.0 * a ** 3) - b * c / (6.0 * a * a) + d / (2.0 * a)
    u = np.sign(v) * np.sqrt(np.maximum(b * b / (9.0 * a * a) - c / (3.0 * a), 0.0))
    u = np.where(u == 0, 1e-12, u)
    w = (math.pi + np.arccos(np.clip(v / u ** 3, -1.0, 1.0))) / 3.0
    p1t = 2.0 * u * np.cos(w) - b / (3.0 * a)
    p1t = np.clip(p1t, max(d0, 0.0), min(1.0, 1.0 + d0))
    return p1t, p1t - d0


def fm_power(n, m, p0, delta=DELTA):
    """Equal arms n each; H0: p_theta - p_ref >= m; truth p_theta = p_ref = p0. Exact power."""
    z = stats.norm.ppf(1.0 - delta)
    sd = math.sqrt(n * p0 * (1 - p0))
    lo, hi = max(0, int(n * p0 - 9 * sd)), min(n, int(n * p0 + 9 * sd) + 1)
    xs = np.arange(lo, hi + 1)
    pmf = stats.binom.pmf(xs, n, p0)
    x1, x2 = np.meshgrid(xs, xs, indexing="ij")
    p1t, p2t = fm_restricted_mle(x1.astype(float), x2.astype(float), n, n, m)
    var = np.maximum(p1t * (1 - p1t) / n + p2t * (1 - p2t) / n, 1e-15)
    zstat = ((x1 - x2) / n - m) / np.sqrt(var)
    rej = zstat <= -z
    return float(np.sum(np.outer(pmf, pmf)[rej]))


def check_fm_mle():
    from scipy.optimize import minimize_scalar
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(50):
        n = 200
        x1, x2 = rng.integers(5, 60, 2)
        d0 = 0.05

        def nll(p2):
            p1 = p2 + d0
            return -(x1 * np.log(p1) + (n - x1) * np.log(1 - p1) + x2 * np.log(p2) + (n - x2) * np.log(1 - p2))
        r = minimize_scalar(nll, bounds=(1e-9, 1 - d0 - 1e-9), method="bounded", options={"xatol": 1e-12})
        p1t, _ = fm_restricted_mle(np.array([x1], float), np.array([x2], float), n, n, d0)
        errs.append(abs(float(p1t[0]) - (r.x + d0)))
    return max(errs)


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-signed3", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    out: dict = {}

    # A ----------------------------------------------------------------------------------------
    hist, first, last = label_history()
    res = {}
    for name, lab in (("first_pass", first), ("final_registered", last)):
        ds = assemble_pairs(lab)
        y0, y1, n01, n10 = primary_counts(ds)
        n = len(ds)
        res[name] = {"n": n, "n01": n01, "n10": n10, "delta_hat": round((n01 - n10) / n, 4),
                     "pi_D": round((n01 + n10) / n, 4),
                     "p_chan_grid31": round(chan_exact_pvalue(n01, n10, n, 0.05, n_grid=31), 5),
                     "p_chan_grid101": round(chan_exact_pvalue(n01, n10, n, 0.05, n_grid=101), 5)}
    hist["verdicts"] = res
    out["A_label_history"] = hist
    print("A", json.dumps(hist, indent=1), flush=True)

    # B ----------------------------------------------------------------------------------------
    n01, n10 = res["final_registered"]["n01"], res["final_registered"]["n10"]
    B = {f"grid{g}_gamma{gm}": round(chan_exact_pvalue(n01, n10, 300, 0.05, gamma=gm, n_grid=g), 6)
         for g in (31, 101, 601) for gm in (0.001,)}
    # gamma -> 0 limit: maximise over the full [m, 1] range with no +gamma term
    eng300 = PairedExact(300, 0.05, n_theta=3001)
    t_obs = tango_stat_vec(np.array([n01]), np.array([n10]), 300.0, 0.05)[0]
    region = eng300.T <= t_obs + 1e-12
    sup_full, th_star = eng300.size(region, n_theta=3001)
    B["no_gamma_sup_over_full_m_to_1"] = round(sup_full, 6)
    B["no_gamma_argmax_theta"] = round(th_star, 4)
    out["B_pvalue_sensitivity"] = B
    print("B", B, flush=True)

    # C, D -------------------------------------------------------------------------------------
    settings = {
        "lag_s0_guard_gold_pureDs": (0.176, 0.110),
        "pi_s1_guard_gold_pureDs": (0.159, 0.119),
        "lag_s0_human_gold_300": (0.1367, 0.1400),
    }
    C = {}
    for name, (p0, pid) in settings.items():
        row: dict = {"p0": p0, "pi_D": pid}
        for m, (lo, hi) in ((0.05, (120, 400)), (0.02, (900, 2000))):
            tag = f"m{int(round(m * 100))}pp"
            n_chan = n80_bisect(lambda n: paired_power(n, m, pid, test="chan"), lo, hi)
            n_tango = n80_bisect(lambda n: paired_power(n, m, pid, test="tango"), lo, hi)
            n_fm = n80_bisect(lambda n: fm_power(n, m, p0), lo * 2, hi * 3)
            eng = PairedExact(n_chan, m)
            sz, th = eng.size(eng.reject_chan())
            row[tag] = {
                "chan_exact_labels": 2 * n_chan, "tango_asym_labels": 2 * n_tango, "fm_asym_labels": 2 * n_fm,
                "pairing_gain_chan_vs_fm": round(n_fm / n_chan, 3),
                "pairing_gain_tango_vs_fm_same_method": round(n_fm / n_tango, 3),
                "chan_overhead_vs_tango": round(n_chan / n_tango, 3),
                "chan_exact_size_at_n": round(sz, 4), "chan_size_argmax_theta": round(th, 3),
            }
            print(name, tag, row[tag], f"{time.time() - t0:.0f}s", flush=True)
        C[name] = row
    out["C_D_exact_sample_sizes_and_size"] = C

    # E ----------------------------------------------------------------------------------------
    E = {}
    for lab, pid, dt in (("planning_pi0.10_delta0", 0.10, 0.0), ("planning_pi0.077_delta0", 0.077, 0.0),
                         ("observed_pi0.14_delta0", 0.14, 0.0), ("observed_pi0.14_delta+1.33pp", 0.14, 0.0133)):
        E[lab] = round(paired_power(300, 0.05, pid, dt), 4)
    out["E_exact_power_n300"] = E
    print("E", E, flush=True)

    # F ----------------------------------------------------------------------------------------
    ds = assemble_pairs(last)
    y0, y1, _, _ = primary_counts(ds)
    rng = np.random.default_rng(20261206)
    F = {}
    qg0 = np.array([int(p["ref"]["qg_refusal"]) for p in ds])
    qg1 = np.array([int(p["lag_s0"]["qg_refusal"]) for p in ds])
    for gold_name, g0, g1 in (("human", y0, y1), ("guard_qwen3guard", qg0, qg1)):
        for pkey, pname in (("wg_refusal", "wildguard"), ("regex_refusal", "regex"), ("qg_refusal", "qwen3guard")):
            if gold_name.startswith("guard") and pname == "qwen3guard":
                continue
            q0 = np.array([int(p["ref"][pkey]) for p in ds])
            q1 = np.array([int(p["lag_s0"][pkey]) for p in ds])
            point = compute_all_ceilings(g0, g1, q0, q1)
            boots = {k: [] for k in ("binary_2nd_moment", "binary_variance", "signed_3stratum", "cv_1_over_1mrho2")}
            for _ in range(2000):
                ix = rng.integers(0, len(ds), len(ds))
                c = compute_all_ceilings(g0[ix], g1[ix], q0[ix], q1[ix])
                for k in boots:
                    boots[k].append(c[k])
            F[f"{gold_name}__{pname}"] = {k: {"point": point[k],
                                              "ci95": [round(float(np.percentile(v, 2.5)), 2),
                                                       round(float(np.percentile(v, 97.5)), 2)]}
                                          for k, v in boots.items()}
    out["F_ceiling_bootstrap_ci_same300"] = F
    print("F", json.dumps(F, indent=1), flush=True)

    # G ----------------------------------------------------------------------------------------
    pp = json.load(open(os.path.join(HERE, "outputs", "overnight_01_ppipp_audit.json")))
    G = {}
    for n in (100, 200, 400, 800):
        cells = [r for r in pp["item1_validity_grid"] if r["n_pairs"] == n and r["pi_D_label"] == "obs"
                 and not r["asymmetric"] and r["m"] == 0.05]
        if not cells:
            continue
        t1 = [r["type1"] for r in cells]
        se = [math.sqrt(t * (1 - t) / 10000) for t in t1]
        G[str(n)] = {"settings": [r["setting"] for r in cells], "type1": t1,
                     "min": min(t1), "max": max(t1), "mc_se_at_max": round(max(se), 4),
                     "n_above_0.05_plus_2se": sum(1 for t, s in zip(t1, se) if t > 0.05 + 2 * s)}
    out["G_ppipp_observed_pi_symmetric"] = G
    print("G", G, flush=True)

    # FM MLE sanity
    out["fm_mle_max_abs_err_vs_numeric"] = check_fm_mle()

    # H ----------------------------------------------------------------------------------------
    if not args.skip_signed3:
        from review_01_signed_3stratum import exact_3stratum_bb_rejects
        rv = json.load(open(os.path.join(HERE, "outputs", "review_01_signed_3stratum.json")))
        H: dict = {"note": "Monte Carlo rejection rate of exact_3stratum_bb_rejects (as implemented) at null corners "
                     "Delta = m with the finite-pool weights and the allocation used in review_01 at n = 232 pairs "
                     "(464 labels, m = 5pp)."}
        s3 = rv["pure_ds_ceilings"]["lag_s0"]["wildguard"]["strata_3"]
        w_side = 0.5 * (s3["-1"]["w"] + s3["1"]["w"])
        ws = (w_side, 1.0 - 2.0 * w_side, w_side)
        prec = 0.5 * (s3["-1"]["p10"] + s3["1"]["p01"])
        s0_disc = s3["0"]["p01"] + s3["0"]["p10"]
        sd_side, sd_0 = math.sqrt(prec * (1 - prec)), math.sqrt(s0_disc)
        f_side = (w_side * sd_side) / (2 * w_side * sd_side + ws[1] * sd_0)
        n_tot = 232
        ns = (max(2, round(f_side * n_tot)), 0, max(2, round(f_side * n_tot)))
        ns = (ns[0], n_tot - ns[0] - ns[2], ns[2])
        m = 0.05
        corners = {}
        # Corner family: all of the regression mass in one stratum, the others at chosen theta
        for label, th, dl in [
            ("S0_holds_all", (prec, s0_disc + 0.08, prec), (0.0, None, 0.0)),
            ("S0_holds_all_lowtheta", (prec, 0.10, prec), (0.0, None, 0.0)),
            ("Sminus_regresses", (prec, s0_disc, prec), (prec, None, -prec + 0.0)),
            ("Splus_max_Sminus_min", (0.6, s0_disc, 0.6), (-0.6, None, 0.6)),
            ("high_theta_everywhere", (0.9, 0.3, 0.9), (0.0, None, 0.0)),
        ]:
            d_m1, d_p1 = dl[0], dl[2]
            d0 = (m - ws[0] * d_m1 - ws[2] * d_p1) / ws[1]
            th = list(th)
            if abs(d0) > th[1]:
                th[1] = min(1.0, abs(d0) + 0.02)
            ps = [((th[0] + d_m1) / 2, (th[0] - d_m1) / 2), ((th[1] + d0) / 2, (th[1] - d0) / 2),
                  ((th[2] + d_p1) / 2, (th[2] - d_p1) / 2)]
            if any(min(p) < 0 for p in ps):
                continue
            R = 2000
            rej = 0
            for _ in range(R):
                cnt = [tuple(rng.multinomial(n, [p[0], p[1], 1 - p[0] - p[1]])[:2]) for n, p in zip(ns, ps)]
                rej += exact_3stratum_bb_rejects(cnt, ns, ws, m)
            corners[label] = {"ps": [[round(x, 4) for x in p] for p in ps], "reject_rate": rej / R,
                              "mc_se": round(math.sqrt(max(rej / R, 1e-4) * (1 - rej / R) / R), 4)}
            print("H", label, corners[label], f"{time.time() - t0:.0f}s", flush=True)
        H["ns"], H["ws"], H["corners"] = ns, [round(w, 4) for w in ws], corners
        out["H_signed3_size_mc"] = H

    out["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
