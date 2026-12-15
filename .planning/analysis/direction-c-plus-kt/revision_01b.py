"""Revision 01b: exact size of Chan-Exact at m = 5pp for n = 100, 200, 400, 800 pairs (Figure 3a).

Adds section I to outputs/revision_01.json (run after revision_01.py).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from revision_01 import OUT, PairedExact  # noqa: E402


def main():
    out = json.load(open(OUT))
    sizes = {}
    for n in (100, 200, 400, 800):
        eng = PairedExact(n, 0.05)
        sz, th = eng.size(eng.reject_chan(), n_theta=400)
        sizes[str(n)] = {"size": round(sz, 4), "argmax_theta": round(th, 3)}
        print(n, sizes[str(n)], flush=True)
    out["I_chan_exact_size_by_n_m5pp"] = sizes
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
