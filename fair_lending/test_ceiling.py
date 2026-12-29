"""Checks of the ceiling against populations whose best rule is known exactly."""
import numpy as np
import pandas as pd
import pytest

import ceiling as C
from prep import FEATURES


def world(n, seed, zs=8, rs=4):
    """Applicants with a credit level, a race-linked input, and outcomes that depend on both."""
    r = np.random.default_rng(seed)
    z, q = r.integers(0, zs, n), r.integers(0, rs, n)
    u, pb = r.random(n), 0.03 + 0.09 * q + 0.03 * (z < 3)
    g = np.where(u < pb, 1, np.where(u < pb + 0.6, 0, 2))
    y = (r.random(n) < 1 / (1 + np.exp(-(z - 1.0 - 0.15 * q)))).astype(int)
    return z * rs + q, z + r.random(n), y, g


@pytest.fixture(scope="module")
def setup():
    pop = world(400000, 0)
    early = C.Sample(*world(400000, 1), n_cells=32)
    return pop, C.Sample(*pop), early


def draw(pop, n, rng):
    i = rng.integers(0, len(pop[0]), n)
    return [v[i] for v in pop]


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("eps", [0.001, 0.005])
def test_limit_covers_and_a_wrong_one_does_not(setup, eps, split):
    pop, truth, early = setup
    best = C.optimum(truth.hat, eps, split)[0]
    dual, rng = C.choose_dual(early, eps, split), np.random.default_rng(5)
    good, wrong = [], []
    for _ in range(120):
        s = C.Sample(*draw(pop, 200000, rng), n_cells=32)
        good.append(C.limit(s, eps, dual, split) >= best)
        wrong.append(C.reached(early, s, eps, split)["cut_at_eps"] >= best)   # no margin
    assert np.mean(good) >= 0.95
    assert np.mean(wrong) < 0.9


def test_deviation_alone_is_calibrated():
    """One fixed rule: with the search over rules removed, the limit still covers, and dropping
    the deviation term covers only about half the time."""
    rng = np.random.default_rng(0)
    d = rng.choice([-7.0, 0.0, 5.0], 1000000, p=[0.01, 0.975, 0.015])
    n, step, err = 20000, 0.02, 0.05
    x = step * d.max()
    f = d + step * (-np.log1p(-x) - x) / x ** 2 * d ** 2
    ups = np.array([f[rng.integers(0, len(d), n)].mean() for _ in range(2000)])
    assert np.mean(ups + np.log(1 / err) / (n * step) >= d.mean()) >= 0.95
    raw = np.array([d[rng.integers(0, len(d), n)].mean() for _ in range(2000)])
    assert np.mean(raw >= d.mean()) < 0.6


def test_scan_over_cutoffs_matches_brute_force():
    cell, score, y, g = world(3000, 2)
    s = C.Sample(cell, score, y, g, n_cells=32)
    dual, half = (12.0, 0.5, 0.01, 0.75), s.cut_half
    rows, kind = C.order(score), C.kinds(y, g)
    for split in (True, False):
        best = -np.inf
        for top in range(s.top - half, s.top + half + 1):
            t = C.Sample(cell, score, y, g, n_cells=32)
            t.counts = t._table(cell, kind, rows[:3000 - top], rows[3000 - top:])
            t.near = tuple(np.zeros(0, int) for _ in range(3))
            best = max(best, C.bound(t, 0.001, dual, 0.1, 0.05, split))
        assert C.bound(s, 0.001, dual, 0.1, 0.05, split) == pytest.approx(best, abs=1e-12)


def test_optimum_is_at_least_any_feasible_rule(setup):
    pop, truth, early = setup
    got = C.reached(early, truth, 0.002)
    assert C.optimum(truth.hat, 0.002)[0] >= got["cut_at_eps"] - 1e-9


def test_race_signal_uses_real_chances():
    """predict() on a model fitted from a base rate leaves the base rate out; squashing its output
    a second time once flattened every chance towards the group's share."""
    r = np.random.default_rng(0)
    x = pd.DataFrame(r.random((40000, len(FEATURES))), columns=FEATURES)
    true = 0.02 + 0.3 * (x["dti"] > 0.7)
    g = np.where(r.random(len(x)) < true, 1, 0)
    share = float((g == 1).mean())
    p = C.race_chance(C.fit(x, (g == 1).astype(float), rounds=60, leaves=7, threads=1), x, share)
    assert p.mean() == pytest.approx(share, rel=0.03)
    for high in (True, False):
        m = ((x["dti"] > 0.7) == high).to_numpy()
        assert p[m].mean() == pytest.approx(g[m].mean(), rel=0.1)
