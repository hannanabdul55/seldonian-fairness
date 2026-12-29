"""How often would the test pass, or a limit miss, when the truth sits exactly at the mark? Made-up loans.   python coverage.py [reps]"""
import sys
import numpy as np
from joblib import Parallel, delayed
from model import compare, keep, measure

def world(n, r, rate=.013):
    g = np.where(r.random(n) < .066, 1, 0); z = r.normal(size=n) - .7 * g; q = r.normal(size=n) + .9 * g
    e = -.95 * z; y = (r.random(n) < 1 / (1 + np.exp(-e + 5.02))) * 1
    return -1 / (1 + np.exp(-e + 5.02)), q, y, g, np.clip(r.lognormal(0, .45, n), .28, 5.2)

def one(seed, m, truth):
    r = np.random.default_rng(seed); s, q, y, g, w = world(20000, r)
    c = compare(s, s + m * q, y, g, w, .9, 250, seed)
    return c["cut_low"] > truth[0], c["defaults_high"] < truth[1], c["passed"], c["cut_low"], c["defaults_high"]

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for m in (.0022, .0032):
        s, q, y, g, w = world(4_000_000, np.random.default_rng(99))
        t = measure(keep(s, w, .9), keep(s + m * q, w, .9), y, g, w)[2:]
        a = np.array(Parallel(4)(delayed(one)(i, m, t) for i in range(reps)), float)
        print(f"true cut {t[0]:.1%}, true defaults ratio {t[1]:.3f}: limit misses the truth {a[:,0].mean():.1%} (cut), {a[:,1].mean():.1%} (defaults); passes {a[:,2].mean():.1%}; "
              f"typical limits {a[:,3].mean():.1%}, {a[:,4].mean():.3f}")
