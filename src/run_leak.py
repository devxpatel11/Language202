"""How much do duplicates between the published train and test files inflate scores?
(1) Train TF-IDF + LR on each published training file; score the published test file as a whole, its items that also occur
in training (same letters and digits), and its remaining items. (2) On our cleaned splits, count test items that still have a close
neighbour in the pool (character 3-5-gram cosine >= 0.8), i.e. near duplicates that exact matching misses.
Usage: run_leak.py <ext-dir>"""
import time, warnings, numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import prepare_data as P; from run_classical import feats; from config import *
warnings.filterwarnings("ignore"); f = RESULTS/"leak.csv"; R = pd.read_csv(f).to_dict("records") if f.exists() else []
for cell, c in CELLS.items():
    if any(r["cell"] == cell for r in R): continue
    t = time.time(); S = P.load(cell); r = dict(cell=cell)
    if "test" in S and cell.endswith("news"):
        tr, te = [S[k][S[k].label.isin(c["labels"])].copy() for k in ("train", "test")]
        for d in (tr, te): d["key"] = d.text.map(P.key)
        seen = te.key.isin(set(tr.key)).values; v = feats(); X = v.fit_transform(tr.text)
        p = LogisticRegression(C=10, max_iter=300).fit(X, tr.label).predict(v.transform(te.text)); y = te.label.values; F = lambda m: f1_score(y[m], p[m], average="macro", labels=sorted(set(y))) if m.sum() else np.nan; A = lambda m: accuracy_score(y[m], p[m]) if m.sum() else np.nan
        al = np.ones(len(y), bool); r |= dict(n_test=len(y), n_seen=int(seen.sum()), acc_all=A(al), acc_seen=A(seen), acc_unseen=A(~seen), f1_all=F(al), f1_unseen=F(~seen))
    pool, test = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz"), pd.read_csv(DATA/f"splits/{cell}.test.csv")
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), min_df=2, max_features=200000); D = v.fit_transform(pool.text); Q = v.transform(test.text)
    M = (Q @ D.T); mx = M.max(1).toarray().ravel(); j = np.asarray(M.argmax(1)).ravel(); r |= dict(near_dup=int((mx >= .8).sum()), near_dup_same_label=float((pool.y.values[j] == test.y.values)[mx >= .8].mean()) if (mx >= .8).any() else np.nan)
    R.append(r); pd.DataFrame(R).to_csv(f, index=False); print(r, round(time.time()-t), "s", flush=True)
