import sys, numpy as np; sys.path.insert(0, "src")
from sklearn.metrics import f1_score
from sklearn.isotonic import IsotonicRegression
from stats import *
g = np.random.default_rng(0)
def test_macro_f1_matches_sklearn():
    y, p = g.integers(0, 5, 300), g.integers(0, 5, (3, 300)); W = weights(300, 20)
    R = f1w(y, p, 5, W)
    for b in (0, 3, 9):
        i = np.repeat(np.arange(300), W[b].astype(int))
        for s in range(3): assert abs(R[b, s]-f1_score(y[i], p[s][i], average="macro")) < 1e-5
def test_isotonic_matches_sklearn():
    C = g.normal(size=(50, 9)).cumsum(1)
    for r, m in zip(C, mono(C)): assert np.allclose(m, IsotonicRegression().fit_transform(np.arange(9), r))
def test_crossing():
    ns = [16, 32, 64]; C = np.array([[.2, .4, .6]])
    assert abs(crossing(ns, C, .5)[0]-2**5.5) < 1e-6 and crossing(ns, C, .9)[0] == np.inf and crossing(ns, C, .1)[0] == 16
def test_holm(): assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
def test_no_overlap():
    from prepare_data import key
    for c in CELLS:
        f = DATA/f"splits/{c}.pool.csv.gz"
        if f.exists(): assert not set(pd.read_csv(f).text.map(key)) & set(pd.read_csv(DATA/f"splits/{c}.test.csv").text.map(key)), c
