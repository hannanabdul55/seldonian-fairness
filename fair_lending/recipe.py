"""The frozen recipe: fit the ordinary, fair and no-race models and save them as text files.

Usage: python recipe.py OPEN_DIR OUT_DIR --train 2024 [--threads 4]    (also --train 2023-2024)

The window is the latest single year: on 2023, S trained on 2022 alone beat 2021-2022 and 2018-2022.

S  ordinary model: P(approve | application), boosted trees.
R  race signal: what each application says about its share of the approval gap. It is a regression
   of +n/n_Black for Black, -n/n_White for White and 0 for other applicants on the same inputs.
F  S's trees plus K["F"] times R's trees, in one file. For a price `lam` on the gap, the most
   accurate rule approves when 2 P(approve | x) + lam R(x) is above a cutoff. Near the cutoff that
   is the same as log-odds of S plus a constant times R, which is what F scores.
N  the same, but the signal comes from the share of minority residents in the census tract, so no
   applicant's race is read. The tract is used in training only and is not an input.
S1, F1, N1  the same three for site-built homes only (build == 0). Training on site-built homes
   alone was no better on 2023, so they are fitted to all homes. S1 is S, and only the
   weights can differ.

Every saved file takes the 18 columns in prep.FEATURES and returns one score between 0 and 1.
Only S's score is a probability of approval.
"""
import argparse
import json
import pathlib
import re
import time

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

from prep import FEATURES

S_ROUNDS, S_PAR = 500, dict(objective="binary", num_leaves=127, learning_rate=0.08,
                            min_data_in_leaf=50)
R_ROUNDS, R_PAR = 200, dict(objective="regression", num_leaves=63, learning_rate=0.1)
SHARED = dict(feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=200,
              max_bin=255, feature_pre_filter=False, verbose=-1, seed=0)
K = dict(F=0.20, N=0.55, F1=0.18, N1=0.55)   # weight on the signal, chosen on 2023, see MODELS.md


def load(open_dir, years, extra=("y", "g", "tract_minority")):
    """Inputs as one float32 matrix, filled year by year to save memory, and the extra columns."""
    files = [pq.ParquetFile(pathlib.Path(open_dir) / f"{y}.parquet") for y in years]
    n = [f.metadata.num_rows for f in files]
    X, ex, at = np.empty((sum(n), len(FEATURES)), np.float32), {c: [] for c in extra}, 0
    for f, m in zip(files, n):
        t = f.read(columns=FEATURES + list(extra))
        for j, c in enumerate(FEATURES):
            X[at:at + m, j] = t[c].to_numpy()
        for c in extra:
            ex[c].append(t[c].to_numpy())
        at += m
    return X, {c: np.concatenate(v) for c, v in ex.items()}


def race_signal(g):
    """Raising this row's approval chance closes the White-Black gap by this much, times 1/n."""
    b, w = g == 1, g == 0
    return b / b.mean() - w / w.mean()


def tract_signal(minority_percent):
    """The same for neighbourhoods: minority residents' approvals against other residents'."""
    m = np.nan_to_num(minority_percent, nan=np.nanmean(minority_percent)) / 100
    return m / m.mean() - (1 - m) / (1 - m.mean())


def join(s_text, r_text, k):
    """One LightGBM file holding S's trees and R's trees with their leaves multiplied by k."""
    cut = "\n\nend of trees"
    head, s_trees = s_text.split("\n\nTree=0\n", 1)
    s_trees, tail = s_trees.split(cut, 1)
    r_trees = r_text.split("\n\nTree=0\n", 1)[1].split(cut, 1)[0]
    r_trees = re.sub(r"(?m)^leaf_value=(.*)$", lambda m: "leaf_value=" + " ".join(
        repr(float(v) * k) for v in m[1].split()), r_trees)
    first = len(re.findall(r"(?m)^Tree=", s_trees)) + 1
    r_trees = re.sub(r"(?m)^Tree=(\d+)$", lambda m: f"Tree={first + int(m[1])}", r_trees)
    head = "\n".join(x for x in head.split("\n") if not x.startswith("tree_sizes="))
    return f"{head}\n\nTree=0\n{s_trees}\n\nTree={first}\n{r_trees}{cut}{tail}"


def fit(open_dir, years, threads=4):
    X, e = load(open_dir, years)
    par = dict(SHARED, num_threads=threads)
    ds = lgb.Dataset(X, e["y"].astype(np.float32), feature_name=FEATURES, params=par).construct()
    del X
    s = lgb.train(dict(par, **S_PAR), ds, S_ROUNDS).model_to_string()
    out = {"S": s, "S1": s}
    for name, signal in (("F", race_signal(e["g"])), ("N", tract_signal(e["tract_minority"]))):
        ds.set_label(signal.astype(np.float32))
        r = out["R" + name] = lgb.train(dict(par, **R_PAR), ds, R_ROUNDS).model_to_string()
        out[name], out[name + "1"] = join(s, r, K[name]), join(s, r, K[name + "1"])
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("open_dir")
    a.add_argument("out_dir")
    a.add_argument("--train", required=True, help="one year, or first-last such as 2023-2024")
    a.add_argument("--threads", type=int, default=4)
    a = a.parse_args()
    lo, hi = (int(v) for v in (a.train.split("-") * 2)[:2])
    t, out = time.time(), pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in fit(a.open_dir, range(lo, hi + 1), a.threads).items():
        (out / f"{name}_{hi}.txt").write_text(text)
    info = dict(train=[lo, hi], S=[S_ROUNDS, S_PAR], R=[R_ROUNDS, R_PAR], shared=SHARED, K=K,
                minutes=round((time.time() - t) / 60, 1), lightgbm=lgb.__version__)
    (out / f"recipe_{hi}.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))
