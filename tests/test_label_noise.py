"""Equation (9) and the scoring of the blind AI review."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src")); import numpy as np, pandas as pd, pytest; from stats import *
@pytest.mark.parametrize("K,A,eta", [(2, .9, .1), (4, .6, .2), (10, .5, .3)])
def test_equation_9(K, A, eta):
    g = np.random.default_rng(1); n = 400_000; t = g.integers(0, K, n); wrong = lambda x: (x+g.integers(1, K, n)) % K
    pred = np.where(g.random(n) < A, t, wrong(t)); gold = np.where(g.random(n) < eta, wrong(t), t)
    assert abs((pred == gold).mean()-(A*(1-eta*K/(K-1))+eta/(K-1))) < .004
def test_noise_moves_crossing_little():
    d = pd.read_csv(RESULTS/"tables/label_noise.csv"); m = d.groupby(["llm", "method", "kind", "rate"]).nstar.median()
    for k in ("gemma", "qwen"): assert abs(np.log2(m[k, "ft", "random", .2]/m[k, "ft", "none", 0])) < .15 and m[k, "ft", "towards", .5] > m[k, "ft", "none", 0]
def test_unchanged_labels_reproduce_main_table():
    d = pd.read_csv(RESULTS/"tables/label_noise.csv").query("kind=='none'").set_index(["cell", "method", "llm"]).nstar; n = pd.read_csv(RESULTS/"tables/nstar.csv").set_index(["cell", "method", "llm"]).nstar.reindex(d.index)
    assert np.allclose(np.where(np.isfinite(d), d, 1e9), np.where(np.isfinite(n), n, 1e9), rtol=1e-3)
def test_review_shares():
    i = pd.read_csv(RESULTS/"tables/label_review_items.csv"); s = pd.read_csv(RESULTS/"tables/label_review.csv").query("group=='all'").set_index("verdict").share
    assert len(i) == 320 and (i.groupby("cell").size() == 20).all() and np.allclose(i.verdict.value_counts(normalize=True).reindex(s.index), s) and abs(s.sum()-1) < 1e-9
