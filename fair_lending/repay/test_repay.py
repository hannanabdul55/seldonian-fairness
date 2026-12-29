import numpy as np, pandas as pd, pytest
import data, fake, model

@pytest.fixture(scope="module")
def raw(): return fake.make(8000, 3)

def test_split_and_labels(raw, tmp_path):
    d, y = raw
    d.to_csv(tmp_path / "f.csv", index=False); data.main(tmp_path / "f.csv", tmp_path)
    o, i, l = [pd.read_parquet(tmp_path / f"{k}.parquet") for k in ("open", "sealed_inputs", "sealed_labels")]
    assert len(o) + len(i) == len(d) and not set(o.id) & set(i.id) and .27 < len(o) / len(d) < .33
    assert not {"y", "g", "y_forb"} & set(i) and o.y.sum() + l.y.sum() == y.sum()
    assert not {"w", "id", "y", "g"} & set(data.FEATURES)

def test_codes():
    d, _ = fake.make(5, 1); d.columns = d.columns.str.lower()
    d["perf_status_0320"], d["perf_status_1220"], d["perf_status_0925"] = ["2", "3", "A", "9", "7"], "C", "C"
    d["x78r"], d["x77r"] = [1, 2, 2, 3, 4], [2, 2, 1, 2, 2]
    d["score_orig_r"], d["score_orig_s"] = [700, -2, -4, 650, 600], [650, 640, -2, -2, 700]
    l, x = data.labels(d), data.inputs(d)
    assert l.y.tolist() == [0, 1, 0, 1, 0] and l.g.tolist() == [0, 1, 2, 3, 4]
    assert x.score_min.fillna(0).tolist() == [650, 640, 0, 650, 600]

def test_keep_and_measure():
    s, w = np.arange(10.), np.ones(10)
    k = model.keep(s, w, .8); assert k.sum() == 8 and not k[:2].any()
    g, y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]), np.eye(10)[2]
    m = model.measure(k, model.keep(-s, w, .8), y, g, w)
    assert np.allclose(m, [.4, -.4, 2, 1])

def test_same_model_no_change():
    r = np.random.default_rng(0); n = 4000; s = r.normal(size=n); g = (r.random(n) < .1) * 1; s = s - g * .5
    c = model.compare(s, s, (r.random(n) < .05) * 1, g, np.ones(n), .9, 200)
    assert abs(c["cut"]) < 1e-12 and abs(c["defaults"] - 1) < 1e-12 and not c["passed"]

def test_worse_applications_do_not_score_better(raw):
    d, y = raw; d = d.copy(); d.columns = d.columns.str.lower(); x = data.inputs(d)
    b = model.boost(8, 50, model.MONO).fit(x, y * 1)
    v = x.copy(); v["score_min"] -= 30
    assert (b.predict_proba(v)[:, 1] >= b.predict_proba(x)[:, 1] - 1e-12).all()
