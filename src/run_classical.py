"""Arm A1/A2: TF-IDF (character 2-5 grams inside words + word 1-2 grams) with logistic regression (primary)
or complement naive Bayes (secondary). The vectoriser sees only the n labelled items."""
import sys, time, warnings, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from config import *
warnings.filterwarnings("ignore")
TOK = r"(?u)[^\s!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~।‘’“”]+"
def feats(): return make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), sublinear_tf=True, max_features=200000),
                               TfidfVectorizer(analyzer="word", ngram_range=(1,2), token_pattern=TOK, sublinear_tf=True, max_features=100000))
def seeds_for(n): return 20 if n <= 512 else 10 if n <= 2048 else 5
def one(cell, seed, n):
    pool = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz"); test = pd.read_csv(DATA/f"splits/{cell}.test.csv"); K = len(CELLS[cell]["labels"])
    order = np.random.default_rng(SEED + seed).permutation(len(pool)); tr = pool.iloc[order[:n]]
    t = time.time(); v = feats(); X = v.fit_transform(tr.text); T = v.transform(test.text); out = {}
    for name, m in [("lr", LogisticRegression(C=10, max_iter=300)), ("cnb", ComplementNB(alpha=0.3))]:
        P = np.zeros((len(test), K), np.float32)
        if tr.y.nunique() > 1: m.fit(X, tr.y); P[:, m.classes_] = m.predict_proba(T)
        else: P[:, tr.y.iloc[0]] = 1
        out[name] = P
    return (cell, seed, n, out, time.time() - t)
if __name__ == "__main__":
    for cell in CELLS:
        f = RESULTS/f"raw/classical_{cell}.npz"
        if f.exists(): continue
        N = len(pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz")); B = [b for b in BUDGETS if b <= N]
        jobs = [(cell, s, n) for n in B for s in range(seeds_for(n))] + [(cell, 0, N)]
        R = Parallel(n_jobs=2)(delayed(one)(*j) for j in jobs[::-1])
        np.savez_compressed(f, **{f"{m}|{s}|{n}": P.astype(np.float16) for c, s, n, o, _ in R for m, P in o.items()}, fulln=N)
        print(cell, N, "done", round(sum(r[-1] for r in R)), "cpu-s", flush=True)
