"""C+ bench v1 (2026-12-10): one fixed setup for comparing paired-regression release gates.

Role: the baseline harness Kanji asked for after the PoD comparison (thread "Scout NeurIPS 2026 papers
for safe RL"). Replaces the per-script setups of direction-c-plus-kt/ (guard-as-gold, symmetrised
Delta = 0 worlds, oracle Neyman allocation, mixed finite-pool / superpopulation models, 100-400 rep
bisections) with:

  * WORLDS: joint tables of (proxy stratum h in {-1, 0, +1}) x (gold paired difference d) taken from
    aggregate outputs only (never key_300_pairs.jsonl). Primary worlds use the 300 human-labelled D_s(s0)
    pairs (human_cert_results.json, event r, worst-case u) with three proxies. Guard-gold lag_s0 worlds
    (review_01) are kept as the old, optimistic reference.
  * TRUTHS: each world is evaluated as observed (human Delta = +1.33pp) and tilted. Tilts move only
    S_0's p01 (the one-sided proxy-miss direction the human certificate found: 12 vs 0 for WildGuard),
    which is least favourable for proxy designs. size@m tilts S_0 until Delta = m.
  * ONE SAMPLING MODEL: superpopulation, pairs i.i.d. from the world; proxy strata weights w_h known
    (proxy runs on the whole pool). Labels = 2 per labelled pair (C+ convention).
  * ANCHOR: paired Chan (1998) exact unconditional test with Berger-Boos (overnight_02), power computed
    EXACTLY from a cached rejection region (no Monte Carlo).
  * METRIC: human labels for 80% power (smallest n on a grid), and size at Delta = m.

Notation (Thomas et al. 2019 base): g(theta) = Delta(theta) - m <= 0, safety test rejects
H_0: Delta >= m at level delta on D_s. d_i, Delta, pi_D, S_h, w_h as in FINAL-REPORT.md (Direction C+).

Add a method: write power(world, n_pairs, m, delta, rng) -> P(reject) and register it in METHODS.
"""
import functools
import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
CPLUS = os.path.join(HERE, "..", "direction-c-plus-kt")
sys.path.insert(0, CPLUS)

from overnight_02_chan_exact import chan_exact_rejects  # noqa: E402
from review_01_signed_3stratum import exact_3stratum_bb_rejects  # noqa: E402

DELTA = 0.05
STRATA = (-1, 0, 1)


# ----------------------------------------------------------------------------- worlds
def _world_from_strata(name, s3, note):
    w = np.array([s3[k]["w"] for k in ("-1", "0", "1")], dtype=float)
    w = w / w.sum()
    cells = np.array([[s3[k]["p01"], s3[k]["p10"]] for k in ("-1", "0", "1")], dtype=float)
    return {"name": name, "w": w, "cells": cells, "note": note}


def load_worlds():
    hc = json.load(open(os.path.join(CPLUS, "human_cert", "human_cert_results.json")))
    sec = hc["3_secondaries_on_primary_Ds"]
    r1 = json.load(open(os.path.join(CPLUS, "outputs", "review_01_signed_3stratum.json")))
    g = r1["pure_ds_ceilings"]["lag_s0"]
    return [
        _world_from_strata("human/wildguard", sec["wildguard"]["strata_3"], "PRIMARY. 300 D_s pairs, human gold"),
        _world_from_strata("human/qwen3guard", sec["qwen3guard"]["strata_3"], "300 D_s pairs, human gold"),
        _world_from_strata("human/regex", sec["regex"]["strata_3"], "300 D_s pairs, human gold"),
        _world_from_strata("guardgold/wildguard", g["wildguard"]["strata_3"], "OLD setup: Qwen3Guard as gold"),
        _world_from_strata("guardgold/regex", g["regex"]["strata_3"], "OLD setup: Qwen3Guard as gold"),
    ]


def delta_of(world):
    return float(np.sum(world["w"] * (world["cells"][:, 0] - world["cells"][:, 1])))


def pooled(world):
    p01 = float(np.sum(world["w"] * world["cells"][:, 0]))
    p10 = float(np.sum(world["w"] * world["cells"][:, 1]))
    return p01, p10


def tilt_s0(world, target):
    """Move S_0's p01 (then p10 if p01 hits 0) so that Delta = target. One-sided proxy misses."""
    w0 = world["w"][1]
    cells = world["cells"].copy()
    need = (target - delta_of(world)) / w0
    p01, p10 = cells[1]
    p01 += need
    if p01 < 0:
        p10 -= p01
        p01 = 0.0
    if p01 + p10 > 1 or p10 < 0:
        raise ValueError("tilt infeasible")
    cells[1] = (p01, p10)
    out = dict(world, cells=cells)
    assert abs(delta_of(out) - target) < 1e-9
    return out


# ----------------------------------------------------------------------------- anchor: Chan exact
CACHE_DIR = os.path.join(HERE, "chan_regions")


@functools.lru_cache(maxsize=None)
def chan_region(n, m, delta=DELTA):
    """Disk-cached: the region depends only on (n, m, delta), never on the world."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"n{n}_m{m:.4f}_d{delta:.4f}.npy")
    if os.path.exists(path):
        return np.load(path)
    a = _chan_region(n, m, delta)
    np.save(path, a)
    return a


def _chan_region(n, m, delta):
    """a_star[k] = largest n01 that rejects H_0: Delta >= m given n_D = k discordant pairs (-1 if none).
    Rejection is monotone decreasing in n01 at fixed k (REVIEW_2026-12-02 checked this)."""
    a_star = np.full(n + 1, -1, dtype=int)
    k_cap = int(0.45 * n)  # bench worlds have pi_D <= 0.2; mass above 0.45n is < 1e-12 and counted as accept
    for k in range(k_cap + 1):
        if not chan_exact_rejects(0, k, n, m, delta=delta):
            continue
        lo, hi = 0, k
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if chan_exact_rejects(mid, k - mid, n, m, delta=delta):
                lo = mid
            else:
                hi = mid - 1
        a_star[k] = lo
    return a_star


def power_chan(world, n, m, delta=DELTA, rng=None):
    p01, p10 = pooled(world)
    th = p01 + p10
    a_star = chan_region(n, m, delta)
    ks = np.arange(n + 1)
    pk = stats.binom.pmf(ks, n, th)
    r = p01 / th if th > 0 else 0.0
    cdf = np.where(a_star < 0, 0.0, stats.binom.cdf(np.maximum(a_star, 0), ks, r))
    return float(np.dot(pk, cdf))


# ----------------------------------------------------------------------------- ExactSigned3
ALLOC_SIGNED3 = (0.15, 0.70, 0.15)  # declared before labelling (review_01's guard-gold Neyman was ~0.14/0.72/0.14)


def power_signed3(world, n, m, delta=DELTA, rng=None, reps=300, alloc=ALLOC_SIGNED3):
    ns = [max(10, int(round(a * n))) for a in alloc]
    ws = tuple(world["w"])
    rng = rng or np.random.default_rng(0)
    draws = [rng.multinomial(ns[h], [world["cells"][h, 0], world["cells"][h, 1],
                                     1 - world["cells"][h].sum()], size=reps) for h in range(3)]
    ok = 0
    for i in range(reps):
        counts = [(int(draws[h][i, 0]), int(draws[h][i, 1])) for h in range(3)]
        ok += exact_3stratum_bb_rejects(counts, tuple(ns), ws, m, delta=delta)
    return ok / reps


# ----------------------------------------------------------------------------- PoD Tier 1 (arXiv 2609.17560)
def _eb_first_reject(Z, c, m, delta, lam_max=0.75):
    W = (Z + c) / (2 * c)
    mu0 = (m + c) / (2 * c)
    reps, T = W.shape
    t = np.arange(1, T + 1)
    mu_hat = (0.5 + np.cumsum(W, axis=1)) / (t + 1)
    mu_prev = np.concatenate([np.full((reps, 1), 0.5), mu_hat[:, :-1]], axis=1)
    sig2 = (0.25 + np.cumsum((W - mu_hat) ** 2, axis=1)) / (t + 1)
    sig2_prev = np.concatenate([np.full((reps, 1), 0.25), sig2[:, :-1]], axis=1)
    L = math.log(1 / delta)
    lam = np.minimum(np.sqrt(2 * L / (sig2_prev * t * np.log(t + 1))), lam_max)
    logw = np.cumsum(lam * (mu0 - W) - (W - mu_prev) ** 2 * (-np.log1p(-lam) - lam), axis=1)
    hit = logw >= L
    return np.where(hit.any(axis=1), hit.argmax(axis=1), -1)


def power_pod(world, n, m, delta=DELTA, rng=None, reps=300, pmin=0.2):
    """Label budget n pairs; stream of proxy-scored pairs; label all of S_{+-1}, S_0 at rate pmin."""
    rng = rng or np.random.default_rng(0)
    exp_rate = world["w"][1] * pmin + (1 - world["w"][1])
    T = int(1.3 * n / exp_rate) + 50
    strat = rng.choice(3, p=world["w"], size=(reps, T))
    u = rng.random((reps, T))
    p01 = world["cells"][strat, 0]
    p10 = world["cells"][strat, 1]
    d = np.where(u < p01, 1.0, np.where(u < p01 + p10, -1.0, 0.0))
    pi = np.where(strat == 1, pmin, 1.0)
    lab = rng.random((reps, T)) < pi
    Z = lab / pi * d
    first = _eb_first_reject(Z, 1.0 / pmin, m, delta)
    labcum = np.cumsum(lab, axis=1)
    used = np.array([labcum[i, f] if f >= 0 else 10**9 for i, f in enumerate(first)])
    return float(np.mean(used <= n))


METHODS = {
    "chan_exact (anchor)": power_chan,
    "exact_signed3": power_signed3,
    "pod_tier1": power_pod,
}

N_GRID = [100, 150, 200, 250, 300, 350, 400, 500, 600, 700, 800, 1000, 1200, 1500, 2000, 2500, 3000, 4000]


def n80(method, world, m, power=0.80, seed=20261210, rel_tol=0.03):
    """Smallest n with power >= 0.8: scan N_GRID, then bisect between the last failing and first passing
    grid points down to rel_tol (same seed at every n: common random numbers)."""
    pw = lambda n: method(world, n, m, rng=np.random.default_rng(seed))
    lo = 0
    for n in N_GRID:
        if pw(n) >= power:
            hi = n
            break
        lo = n
    else:
        return None
    while hi - lo > max(5, rel_tol * hi):
        mid = (lo + hi) // 2
        if pw(mid) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def run(quick=False):
    t0 = time.time()
    worlds = load_worlds()
    cases = [("observed", None, 0.05), ("zero", 0.0, 0.05), ("zero", 0.0, 0.02)]
    if quick:  # primary world, m = 5pp only: about a minute once Chan regions are cached
        worlds, cases = worlds[:1], cases[:2]
    rows = []
    for wd in worlds:
        for truth, target, m in cases:
            world = wd if target is None else tilt_s0(wd, target)
            for mname, fn in METHODS.items():
                n = n80(fn, world, m)
                size = None
                if n is not None:
                    size = fn(tilt_s0(wd, m), n, m, rng=np.random.default_rng(7))
                rows.append({"world": wd["name"], "truth": truth, "Delta": round(delta_of(world), 4),
                             "pi_D": round(sum(pooled(world)), 4), "m": m, "method": mname,
                             "labels_80": None if n is None else 2 * n, "size_at_m": size})
                print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    return rows


def to_markdown(rows):
    out = ["| world | truth | Delta | pi_D | m | method | labels @80% | vs anchor | size at Delta=m |",
           "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    anchor = {(r["world"], r["truth"], r["m"]): r["labels_80"] for r in rows if r["method"].startswith("chan")}
    for r in rows:
        a = anchor.get((r["world"], r["truth"], r["m"]))
        ratio = "" if (a is None or r["labels_80"] is None) else f"{a / r['labels_80']:.2f}x"
        lab = "> 8000" if r["labels_80"] is None else r["labels_80"]
        size = "" if r["size_at_m"] is None else f"{r['size_at_m']:.3f}"
        out.append(f"| {r['world']} | {r['truth']} | {r['Delta']:+.4f} | {r['pi_D']:.3f} | {r['m']:.2f} | "
                   f"{r['method']} | {lab} | {ratio} | {size} |")
    return "\n".join(out)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    rows = run(quick=quick)
    tag = "quick" if quick else "full"
    json.dump(rows, open(os.path.join(HERE, f"results_{tag}.json"), "w"), indent=1)
    open(os.path.join(HERE, f"results_{tag}.md"), "w").write(to_markdown(rows) + "\n")
    print(to_markdown(rows))
