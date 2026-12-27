"""Arm A3: logistic regression on frozen e5-small sentence embeddings (standardised on the labelled subset)."""
import sys, warnings, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
from config import *; from run_classical import seeds_for
import os; EMB = Path(os.environ.get("MODELS_DIR", os.path.expanduser("~/work/models"))).parent/"emb"
warnings.filterwarnings("ignore"); C = 0.1  # chosen on development items, see --tune
def fit(X, y, T, K, C=C):
    P = np.zeros((len(T), K), np.float32)
    if len(set(y)) < 2: P[:, y[0]] = 1; return P
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=400)).fit(X, y); P[:, m[-1].classes_] = m.predict_proba(T); return P
if __name__ == "__main__":
    if "--tune" in sys.argv:      # uses only the last 400 pool items as development data
        for cell in ["hi-news", "ta-news", "mr-hate", "bn-sent"]:
            Z = np.load(EMB/f"{cell}.npz")["pool"].astype(np.float32); y = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz").y.values; K = len(CELLS[cell]["labels"])
            for n in [64, 512]:
                print(cell, n, {c: round(np.mean([f1_score(y[-400:], fit(Z[s], y[s], Z[-400:], K, c).argmax(1), average="macro") for s in [np.random.default_rng(k).permutation(len(y)-400)[:n] for k in range(4)]]), 3) for c in [.001, .003, .01, .03, .1, 1]})
        sys.exit()
    for cell in CELLS:
        f = RESULTS/f"raw/probe_{cell}.npz"
        if f.exists(): continue
        E = np.load(EMB/f"{cell}.npz"); X, T = E["pool"].astype(np.float32), E["test"].astype(np.float32); y = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz").y.values; K = len(CELLS[cell]["labels"])
        def one(s, n): i = np.random.default_rng(SEED+s).permutation(len(y))[:n]; return f"e5|{s}|{n}", fit(X[i], y[i], T, K).astype(np.float16)
        R = Parallel(n_jobs=2)(delayed(one)(s, n) for n in BUDGETS if n <= len(y) for s in range(seeds_for(n)))
        np.savez_compressed(f, **dict(R)); print(cell, "done", flush=True)
