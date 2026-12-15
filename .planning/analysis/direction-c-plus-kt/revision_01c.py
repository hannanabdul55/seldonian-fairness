"""Revision 01c: proxy-free asymptotic baselines for the validity audit (third independent review).

Adds section J to outputs/revision_01.json (run after revision_01.py / revision_01b.py).
At m = 5pp, delta = 0.05, boundary Delta = m, realistic discordance pi_D in {0.08, ..., 0.16}:
  - paired Wald test (sample-variance studentized difference), exact size by full enumeration;
  - asymptotic Tango score test, exact size, plus supremum over theta in [m, 1];
  - (section K) exact size of Chan-Exact at the registered n = 300 on the boundary, and its maximum
    rejection probability at interior null points Delta in {0.06, 0.08, 0.10, 0.15};
  - paired bootstrap-t without any proxy (the PPI++ bootstrap-t recipe with lambda = 0): the
    bootstrap is run per outcome cell (B = 999) and the cells are then summed exactly, so only
    bootstrap resampling error remains.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from revision_01 import OUT, PairedExact  # noqa: E402

M, DELTA, B_BOOT = 0.05, 0.05, 999
PI_D = (0.08, 0.10, 0.12, 0.14, 0.16)
NS = (100, 200, 300, 400, 800)
Z = stats.norm.ppf(1 - DELTA)


def wald_reject(eng):
    n = eng.n
    d = (eng.a - eng.b) / n
    v = eng.k / n - d ** 2  # sample variance of D in {-1, 0, 1} (ddof = 0)
    se = np.sqrt(np.maximum(v, 0.0) * n / max(n - 1, 1) / n)
    return np.where(se > 0, (d - M) / np.maximum(se, 1e-300) <= -Z, d < M)


def boot_t_reject_cell(a, b, n, rng):
    """Bootstrap-t upper bound for E[D] from counts (a = #(+1), b = #(-1)); reject if ub < m."""
    d = (a - b) / n
    if d >= M:
        return False
    se = np.sqrt(max(a / n + b / n - d ** 2, 0.0) / (n - 1))
    if se == 0:
        return True  # no discordance observed (a = b = 0): every bootstrap draw is identical
    cnt = rng.multinomial(n, [a / n, b / n, 1 - (a + b) / n], size=B_BOOT)
    db = (cnt[:, 0] - cnt[:, 1]) / n
    seb = np.sqrt(np.maximum((cnt[:, 0] + cnt[:, 1]) / n - db ** 2, 0.0) / (n - 1))
    tb = np.where(seb > 0, (db - d) / np.maximum(seb, 1e-300), np.where(db < d, -1e6, 0.0))
    q = np.quantile(tb, DELTA)
    return d - q * se < M


def section_k(out):
    eng = PairedExact(300, M)
    reg = eng.reject_chan()
    size, th = eng.size(reg, n_theta=400)
    interior = 0.0
    for d in (0.06, 0.08, 0.10, 0.15):
        for t in np.linspace(d, 1.0, 120):
            interior = max(interior, eng.prob(reg, (t + d) / 2, (t - d) / 2))
    out["K_chan_exact_n300"] = {"boundary_size": round(size, 5), "argmax_theta": round(th, 3),
                                "interior_max_reject_prob": round(interior, 5)}
    print(out["K_chan_exact_n300"], flush=True)


def main():
    out = json.load(open(OUT))
    if "--k-only" in sys.argv:
        section_k(out)
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=1)
        return
    section_k(out)
    rng = np.random.default_rng(20261206)
    res = {}
    for n in NS:
        eng = PairedExact(n, M, n_theta=3)
        rw, rt = wald_reject(eng), eng.reject_tango()
        row = {"wald": {}, "tango": {}, "boot_t_noproxy": {}}
        # Cells needed for the bootstrap: union of cells with non-negligible mass at the pi_D grid
        pms = {pd: eng.cell_pmf((pd + M) / 2, (pd - M) / 2) for pd in PI_D}
        need = np.zeros_like(eng.T, dtype=bool)
        for pm in pms.values():
            need |= pm > 1e-9
        rb = np.zeros_like(need)
        for i in np.flatnonzero(need):
            rb[i] = boot_t_reject_cell(int(eng.a[i]), int(eng.b[i]), n, rng)
        for pd, pm in pms.items():
            row["wald"][f"{pd:.2f}"] = round(float(pm[rw].sum()), 4)
            row["tango"][f"{pd:.2f}"] = round(float(pm[rt].sum()), 4)
            row["boot_t_noproxy"][f"{pd:.2f}"] = round(float(pm[rb].sum()), 4)
        row["wald_sup"] = round(eng.size(rw, n_theta=200)[0], 4)
        row["tango_sup"] = round(eng.size(rt, n_theta=200)[0], 4)
        res[str(n)] = row
        print(n, json.dumps(row), flush=True)
    out["J_proxy_free_baselines_m5pp"] = {
        "note": "Exact size at Delta = m = 0.05 by pi_D; bootstrap-t per cell with B = 999 then summed exactly.",
        "by_n": res,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
