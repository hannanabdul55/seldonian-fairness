"""The paper's stricter split, run after the seal was opened: one model trained on the open loans only,
tested on the sealed loans. Settings are unchanged.   python split.py DIR"""
import json, sys
import pandas as pd
from data import FEATURES
from model import *
from choose2 import score_only


def main(d):
    cfg = json.load(open(f"{d}/settings.json"))
    o = pd.read_parquet(f"{d}/open.parquet")
    s = pd.read_parquet(f"{d}/sealed_inputs.parquet").join(pd.read_parquet(f"{d}/sealed_labels.parquet"))
    assert not set(o.id) & set(s.id), "a loan is in both parts"
    y, g, w = s.y.to_numpy(), s.g.to_numpy(), s.w.to_numpy()
    p = fit_risk(o[FEATURES], o.y.to_numpy(), o.w.to_numpy(), cfg["risk"])(s[FEATURES])
    r = fit_signal(o[FEATURES], o.g.to_numpy(), o.w.to_numpy(), cfg["signal"])(s[FEATURES])
    res = dict(trained=len(o), tested=len(s), main=compare(-p, -p + cfg["m"] * r, y, g, w, .9),
               second=compare(score_only(s), -p + cfg["m2"] * r, y, g, w, .9))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
