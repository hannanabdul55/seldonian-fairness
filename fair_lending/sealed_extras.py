"""Around the sealed test: save S's scores for ceiling.py, and describe the trade-off curve.

Usage: python sealed_extras.py MODEL_DIR YEAR TEST.parquet TUNE.parquet OUT_DIR NAME
Writes OUT_DIR/NAME.{all,site}.{test,tune}.{parquet,npy} and OUT_DIR/NAME_curve.json. The curve shows
the gap cut and accuracy change for a range of weights. It is a description, not a claim.
"""
import json
import pathlib
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from fairgbm import approve, summary
from prep import FEATURES

WEIGHTS = {"F": (0.05, 0.1, 0.18, 0.2, 0.24, 0.3, 0.4, 0.6), "N": (0.2, 0.4, 0.55, 0.8, 1.2)}


def main(models, year, test, tune, out, name):
    models, out = pathlib.Path(models), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = {k: lgb.Booster(model_file=str(models / f"{k}_{year}.txt")) for k in ("S", "RF", "RN")}
    curve = {}
    for part, path in (("test", test), ("tune", tune)):
        d = pd.read_parquet(path)
        s = m["S"].predict(d[FEATURES], raw_score=True)
        for kind, q in (("all", np.ones(len(d), bool)), ("site", (d["build"] == 0).to_numpy())):
            np.save(out / f"{name}.{kind}.{part}.npy", s[q])
            d[q].reset_index(drop=True).to_parquet(out / f"{name}.{kind}.{part}.parquet")
            if part == "tune":
                continue
            y, g = d["y"].to_numpy()[q], d["g"].to_numpy()[q]
            for share in (None, 0.8):
                count = int(y.sum() if share is None else share * len(y))
                base = summary(approve(s[q], count), y, g)
                rows = [dict(model="S", weight=0, **base)]
                for k, weights in WEIGHTS.items():
                    r = m["R" + k].predict(d[FEATURES])[q]
                    for w in weights:
                        a = summary(approve(s[q] + w * r, count), y, g)
                        rows.append(dict(model=k, weight=w, cut=1 - a["gap"] / base["gap"],
                                         accuracy_change=a["acc"] - base["acc"], **a))
                curve[f"{kind}, {'as lenders' if share is None else share}"] = rows
    (out / f"{name}_curve.json").write_text(json.dumps(curve, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
